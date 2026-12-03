import math
import tensorly as tl
import torch
from torch import nn
from torch.nn import functional as F

tl.set_backend('pytorch')


def color_correct(img: torch.Tensor, ref: torch.Tensor, num_iters: int = 5, eps: float = .5 / 255) -> torch.Tensor:
    channels = img.shape[-1]
    if channels != ref.shape[-1]:
        raise ValueError(f"img's {channels} and ref's {ref.shape[-1]} channels must match")
    values, target = img.reshape(-1, channels), ref.reshape(-1, channels)
    def unclipped(x):
        return (x >= eps) & (x <= 1 - eps)
    initial_mask = unclipped(values)
    for _ in range(num_iters):
        quadratic = [values[:, i:i+1] * values[:, i:] for i in range(channels)]
        design = torch.cat((*quadratic, values, torch.ones_like(values[:, :1])), -1)
        coefficients = []
        for channel in range(channels):
            mask = initial_mask[:, channel] & unclipped(values[:, channel]) & unclipped(target[:, channel])
            fitted = torch.linalg.lstsq(design.masked_fill(~mask[:, None], 0), target[:, channel].masked_fill(~mask, 0), rcond=-1).solution
            assert fitted.isfinite().all()
            coefficients.append(fitted)
        values = (design @ torch.stack(coefficients, -1)).clamp(0, 1)
    return values.reshape(img.shape)


def bilateral_grid_tv_loss(model, config):
    return sum(config.bilgrid_tv_loss_mult * total_variation_loss(grid.grids) for grid in model.bil_grids)


def color_affine_transform(affine_mats, rgb):
    return (affine_mats[..., :3] @ rgb.unsqueeze(-1)).squeeze(-1) + affine_mats[..., 3]


def _num_tensor_elems(t):
    return max(float(math.prod(t.shape[1:])), 1.)


def total_variation_loss(x):
    value = 0
    for axis in range(2, x.ndim):
        differences = x.diff(dim=axis)
        value = value + differences.square().sum() / _num_tensor_elems(differences)
    return value / x.shape[0]


def slice(bil_grids, xy, rgb, grid_idx):
    original = rgb.shape
    unique = grid_idx.unique()
    if unique.numel() == 1:
        grid_idx, xy, rgb = unique, xy[None], rgb[None]
    elif grid_idx.ndim in (2, 3, 4):
        grid_idx = grid_idx[(slice_builtin(None),) + (0,) * (grid_idx.ndim - 1)]
    else:
        raise ValueError('The input to bilateral grid slicing is not supported yet.')
    matrices = bil_grids(xy, rgb, grid_idx)
    return {'rgb': color_affine_transform(matrices, rgb).reshape(original),
            'rgb_affine_mats': matrices.reshape(*original[:-1], *matrices.shape[-2:])}


from builtins import slice as slice_builtin


def _identity_volume(shape):
    cells = torch.eye(3, 4).flatten().reshape(*([1] * len(shape)), 12)
    return cells.expand(*shape, 12).clone().movedim(-1, 0)


class BilateralGrid(nn.Module):
    def __init__(self, num, grid_X=16, grid_Y=16, grid_W=8):
        super().__init__()
        self.grid_width, self.grid_height, self.grid_guidance = grid_X, grid_Y, grid_W
        self.grids = nn.Parameter(self._init_identity_grid().repeat(num, 1, 1, 1, 1))
        self.register_buffer('rgb2gray_weight', torch.tensor([[.299, .587, .114]]))
        self.rgb2gray = lambda rgb: 2 * (rgb @ self.rgb2gray_weight.T) - 1

    def _init_identity_grid(self):
        return _identity_volume((self.grid_guidance, self.grid_height, self.grid_width))[None]

    def tv_loss(self):
        return total_variation_loss(self.grids)

    def forward(self, grid_xy, rgb, idx=None):
        dimensions = grid_xy.ndim
        assert rgb.ndim == dimensions
        if dimensions not in (2, 3, 4, 5):
            raise ValueError('Bilateral grid slicing only takes either 2D, 3D, 4D and 5D inputs')
        if dimensions < 5:
            assert idx is not None
        shape = grid_xy.shape[:-1]
        xy = grid_xy.reshape(shape[0], *((1,) * (5 - dimensions)), *shape[1:], 2)
        color = rgb.reshape(shape[0], *((1,) * (5 - dimensions)), *shape[1:], 3)
        grids = self.grids if idx is None else self.grids[idx]
        assert grids.shape[0] == xy.shape[0]
        coords = torch.cat(((xy - .5) * 2, self.rgb2gray(color)), -1)
        sampled = F.grid_sample(grids, coords, align_corners=True, padding_mode='border', mode='bilinear')
        return sampled.movedim(1, -1).reshape(*shape, 3, 4)


def slice4d(bil_grid4d, xyz, rgb):
    matrices = bil_grid4d(xyz, rgb)
    return {'rgb': color_affine_transform(matrices, rgb), 'rgb_affine_mats': matrices}


class _ScaledTanh(nn.Module):
    def __init__(self, s=2.):
        super().__init__()
        self.scaler = s

    def forward(self, x):
        return x.mul(self.scaler).tanh()


class BilateralGridCP4D(nn.Module):
    def __init__(self, grid_X=16, grid_Y=16, grid_Z=16, grid_W=8, rank=5, learn_gray=True,
                 gray_mlp_width=8, gray_mlp_depth=2, init_noise_scale=1e-6, bound=2.):
        super().__init__()
        self.grid_X, self.grid_Y, self.grid_Z, self.grid_W = grid_X, grid_Y, grid_Z, grid_W
        self.rank, self.learn_gray, self.bound = rank, learn_gray, bound
        self.gray_mlp_width, self.gray_mlp_depth, self.init_noise_scale = gray_mlp_width, gray_mlp_depth, init_noise_scale
        self._init_cp_factors_parafac()
        if learn_gray:
            layers = [nn.Linear(3, gray_mlp_width)]
            for index in range(1, gray_mlp_depth):
                layers.extend((nn.ReLU(inplace=True), nn.Linear(gray_mlp_width, 1 if index == gray_mlp_depth - 1 else gray_mlp_width)))
            self.rgb2gray = nn.Sequential(*layers, _ScaledTanh(2.))
        else:
            self.register_buffer('rgb2gray_weight', torch.tensor([[.299, .587, .114]]))
            self.rgb2gray = lambda rgb: 2 * (rgb @ self.rgb2gray_weight.T) - 1

    def _init_identity_grid(self):
        return _identity_volume((self.grid_W, self.grid_Z, self.grid_Y, self.grid_X))

    def _init_cp_factors_parafac(self):
        from tensorly.decomposition import parafac
        initial = self._init_identity_grid()
        initial = initial + torch.randn_like(initial) * self.init_noise_scale
        _, factors = parafac(initial.detach().clone(), rank=self.rank)
        self.num_facs = len(factors)
        self.fac_0 = nn.Linear(*factors[0].shape, bias=False)
        self.fac_0.weight = nn.Parameter(factors[0])
        for index, factor in enumerate(factors[1:], 1):
            value = factor.T[None, ..., None]
            self.register_buffer(f'fac_{index}_init', value)
            self.register_parameter(f'fac_{index}', nn.Parameter(torch.zeros_like(value)))

    def tv_loss(self):
        return sum(total_variation_loss(self.get_parameter(f'fac_{i}')) for i in range(1, self.num_facs))

    def forward(self, xyz, rgb):
        shape = xyz.shape[:-1]
        coordinates = torch.cat((xyz.reshape(-1, 3) / self.bound, self.rgb2gray(rgb.reshape(-1, 3))), -1).T
        grid = torch.stack((torch.zeros_like(coordinates), coordinates), -1).unsqueeze(1)
        product = 1.
        for i in range(1, self.num_facs):
            factor = self.get_parameter(f'fac_{i}') + self.get_buffer(f'fac_{i}_init')
            product = product * F.grid_sample(factor, grid[i-1:i], align_corners=True, padding_mode='border')
        return self.fac_0(product.squeeze(0).squeeze(1).T).reshape(*shape, 3, 4)
