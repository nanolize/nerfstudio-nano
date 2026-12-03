from dataclasses import dataclass
from typing import Literal, Optional
import matplotlib
import torch
from torch import Tensor
from jaxtyping import Bool, Float
from nerfstudio.utils import colors

Colormaps = Literal['default', 'turbo', 'viridis', 'magma', 'inferno', 'cividis', 'gray', 'pca']


@dataclass(frozen=True)
class ColormapOptions:
    colormap: Colormaps = 'default'
    normalize: bool = False
    colormap_min: float = 0
    colormap_max: float = 1
    invert: bool = False


def apply_colormap(image: Float[Tensor, '*bs channels'], colormap_options: ColormapOptions=ColormapOptions(), eps: float=1e-09) -> Float[Tensor, '*bs rgb=3']:
    channels = image.shape[-1]
    if channels == 3:
        return image
    if channels == 1 and image.is_floating_point():
        opts = colormap_options
        if opts.normalize:
            image = image - image.min()
            image = image / (eps + image.max())
        image = (image * (opts.colormap_max - opts.colormap_min) + opts.colormap_min).clamp(0, 1)
        return apply_float_colormap(1-image if opts.invert else image, opts.colormap)
    if image.dtype == torch.bool:
        return apply_boolean_colormap(image)
    if channels > 3:
        return apply_pca_colormap(image)
    raise NotImplementedError


def _indices(image):
    indices = (255 * image).long()
    low, high = indices.min(), indices.max()
    assert low >= 0, f'the min value is {low}'
    assert high <= 255, f'the max value is {high}'
    return indices


def apply_float_colormap(image: Float[Tensor, '*bs 1'], colormap: Colormaps='viridis') -> Float[Tensor, '*bs rgb=3']:
    clean = torch.nan_to_num(image, nan=0)
    if colormap == 'gray':
        return clean.repeat(1, 1, 3)
    palette = matplotlib.colormaps['turbo' if colormap == 'default' else colormap].colors
    return torch.tensor(palette, device=image.device)[_indices(clean)[..., 0]]


def apply_depth_colormap(depth: Float[Tensor, '*bs 1'], accumulation: Optional[Float[Tensor, '*bs 1']]=None, near_plane: Optional[float]=None, far_plane: Optional[float]=None, colormap_options: ColormapOptions=ColormapOptions()) -> Float[Tensor, '*bs rgb=3']:
    lo = float(depth.min()) if near_plane is None else near_plane
    hi = float(depth.max()) if far_plane is None else far_plane
    rgb = apply_colormap(((depth-lo)/(hi-lo+1e-10)).clamp(0, 1), colormap_options)
    return rgb if accumulation is None else 1 + accumulation * (rgb - 1)


def apply_boolean_colormap(image: Bool[Tensor, '*bs 1'], true_color: Float[Tensor, '*bs rgb=3']=colors.WHITE, false_color: Float[Tensor, '*bs rgb=3']=colors.BLACK) -> Float[Tensor, '*bs rgb=3']:
    result = torch.empty((*image.shape[:-1], 3))
    mask = image[..., 0]
    result[mask], result[~mask] = true_color, false_color
    return result


def apply_pca_colormap(image: Float[Tensor, '*bs dim'], pca_mat: Optional[Float[Tensor, 'dim rgb=3']]=None, ignore_zeros=True) -> Float[Tensor, '*bs rgb=3']:
    shape = image.shape
    flat = image.view(-1, shape[-1])
    valid = flat.abs().amax(-1) > 0 if ignore_zeros else torch.ones(flat.shape[0], dtype=torch.bool)
    if pca_mat is None:
        pca_mat = torch.pca_lowrank(flat[valid], q=3, niter=20)[2]
    projected = flat @ pca_mat[..., :3]
    selected = projected[valid]
    deviation = (selected - selected.median(0).values).abs()
    inliers = deviation / deviation.median(0).values < 2
    for channel in range(3):
        values = selected[inliers[:, channel], channel]
        projected[valid, channel] = (selected[:, channel] - values.min()) / (values.max()-values.min())
    projected = projected.clamp(0, 1)
    _indices(projected)
    return projected.view(*shape[:-1], 3)
