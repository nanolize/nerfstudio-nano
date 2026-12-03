import itertools
import math
from typing import Literal, Optional, Sequence
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from jaxtyping import Float, Int, Shaped
from nerfstudio.field_components.base_field_component import FieldComponent
from nerfstudio.utils.external import TCNN_EXISTS, tcnn
from nerfstudio.utils.math import expected_sin, generate_polyhedron_basis
from nerfstudio.utils.printing import print_tcnn_speed_warning
from nerfstudio.utils.spherical_harmonics import MAX_SH_DEGREE, components_from_spherical_harmonics


class Encoding(FieldComponent):
    def __init__(self, in_dim: int) -> None:
        super().__init__()
        self.set_in_dim(in_dim)


class Identity(Encoding):
    def get_out_dim(self) -> int:
        if self.in_dim is not None:
            return self.in_dim
        raise ValueError('Input dimension has not been set')

    def forward(self, in_tensor: Shaped[Tensor, '*bs input_dim']) -> Shaped[Tensor, '*bs output_dim']:
        return in_tensor


class ScalingAndOffset(Encoding):
    def __init__(self, in_dim: int, scaling: float = 1.0, offset: float = 0.0) -> None:
        super().__init__(in_dim)
        self.scaling, self.offset = scaling, offset

    def get_out_dim(self) -> int:
        return Identity.get_out_dim(self)

    def forward(self, in_tensor: Float[Tensor, '*bs input_dim']) -> Float[Tensor, '*bs output_dim']:
        return in_tensor.mul(self.scaling).add(self.offset)


def _fourier(values, variance, lo, hi, count):
    freq = torch.linspace(lo, hi, count, device=values.device).exp2()
    phase = (values.unsqueeze(-1) * (2 * torch.pi) * freq).flatten(-2)
    phase = torch.cat((phase, phase + torch.pi / 2), -1)
    if variance is None:
        return phase.sin()
    variance = (variance.unsqueeze(-1) * freq.square()).flatten(-2)
    return expected_sin(phase, torch.cat((variance, variance), -1))


class NeRFEncoding(Encoding):
    def __init__(self, in_dim: int, num_frequencies: int, min_freq_exp: float, max_freq_exp: float,
                 include_input: bool = False, implementation: Literal['tcnn', 'torch'] = 'torch') -> None:
        super().__init__(in_dim)
        self.num_frequencies, self.min_freq, self.max_freq = num_frequencies, min_freq_exp, max_freq_exp
        self.include_input, self.tcnn_encoding = include_input, None
        if implementation == 'tcnn':
            if TCNN_EXISTS:
                assert min_freq_exp == 0, 'tcnn only supports min_freq_exp = 0'
                assert max_freq_exp == num_frequencies - 1, 'tcnn only supports max_freq_exp = num_frequencies - 1'
                self.tcnn_encoding = tcnn.Encoding(n_input_dims=in_dim, encoding_config=self.get_tcnn_encoding_config(num_frequencies))
            else:
                print_tcnn_speed_warning('NeRFEncoding')

    @classmethod
    def get_tcnn_encoding_config(cls, num_frequencies) -> dict:
        return dict(otype='Frequency', n_frequencies=num_frequencies)

    def get_out_dim(self) -> int:
        if self.in_dim is None:
            raise ValueError('Input dimension has not been set')
        return self.in_dim * (2 * self.num_frequencies + int(self.include_input))

    def pytorch_fwd(self, in_tensor: Float[Tensor, '*bs input_dim'], covs: Optional[Float[Tensor, '*bs input_dim input_dim']] = None) -> Float[Tensor, '*bs output_dim']:
        var = None if covs is None else covs.diagonal(dim1=-2, dim2=-1)
        return _fourier(in_tensor, var, self.min_freq, self.max_freq, self.num_frequencies)

    def forward(self, in_tensor: Float[Tensor, '*bs input_dim'], covs: Optional[Float[Tensor, '*bs input_dim input_dim']] = None) -> Float[Tensor, '*bs output_dim']:
        result = self.pytorch_fwd(in_tensor, covs) if self.tcnn_encoding is None else self.tcnn_encoding(in_tensor)
        return torch.cat((result, in_tensor), -1) if self.include_input else result


class FFEncoding(Encoding):
    def __init__(self, in_dim: int, basis: Float[Tensor, 'M N'], num_frequencies: int,
                 min_freq_exp: float, max_freq_exp: float, include_input: bool = False) -> None:
        super().__init__(in_dim)
        self.register_buffer('b_matrix', basis)
        self.num_frequencies, self.min_freq, self.max_freq = num_frequencies, min_freq_exp, max_freq_exp
        self.include_input = include_input

    def get_out_dim(self) -> int:
        if self.in_dim is None:
            raise ValueError('Input dimension has not been set')
        return 2 * self.b_matrix.shape[1] * self.num_frequencies + self.in_dim * self.include_input

    def forward(self, in_tensor: Float[Tensor, '*bs input_dim'], covs: Optional[Float[Tensor, '*bs input_dim input_dim']] = None) -> Float[Tensor, '*bs output_dim']:
        var = None if covs is None else ((covs @ self.b_matrix) * self.b_matrix).sum(-2)
        result = _fourier(in_tensor @ self.b_matrix, var, self.min_freq, self.max_freq, self.num_frequencies)
        return torch.cat((result, in_tensor), -1) if self.include_input else result


class RFFEncoding(FFEncoding):
    def __init__(self, in_dim: int, num_frequencies: int, scale: float, include_input: bool = False) -> None:
        if not scale > 0:
            raise ValueError('RFF encoding scale should be greater than zero')
        basis = torch.normal(0., scale, (in_dim, num_frequencies))
        super().__init__(in_dim, basis, 1, 0., 0., include_input)


class PolyhedronFFEncoding(FFEncoding):
    def __init__(self, num_frequencies: int, min_freq_exp: float, max_freq_exp: float,
                 basis_shape: Literal['octahedron', 'icosahedron'] = 'octahedron', basis_subdivisions: int = 1,
                 include_input: bool = False) -> None:
        super().__init__(3, generate_polyhedron_basis(basis_shape, basis_subdivisions).T,
                         num_frequencies, min_freq_exp, max_freq_exp, include_input)


class HashEncoding(Encoding):
    def __init__(self, num_levels: int = 16, min_res: int = 16, max_res: int = 1024,
                 log2_hashmap_size: int = 19, features_per_level: int = 2, hash_init_scale: float = .001,
                 implementation: Literal['tcnn', 'torch'] = 'tcnn',
                 interpolation: Optional[Literal['Nearest', 'Linear', 'Smoothstep']] = None) -> None:
        super().__init__(3)
        self.num_levels, self.min_res = num_levels, min_res
        self.features_per_level, self.hash_init_scale = features_per_level, hash_init_scale
        self.log2_hashmap_size, self.hash_table_size = log2_hashmap_size, 1 << log2_hashmap_size
        self.growth_factor = math.exp((math.log(max_res) - math.log(min_res)) / (num_levels - 1)) if num_levels > 1 else 1
        levels = torch.arange(num_levels)
        self.scalings = (min_res * self.growth_factor ** levels).floor()
        self.hash_offset = levels.mul(self.hash_table_size)
        self.tcnn_encoding, self.hash_table = None, torch.empty(0)
        if implementation == 'tcnn' and TCNN_EXISTS:
            self.tcnn_encoding = tcnn.Encoding(n_input_dims=3, encoding_config=self.get_tcnn_encoding_config(
                num_levels, features_per_level, log2_hashmap_size, min_res, self.growth_factor, interpolation))
        elif implementation in ('torch', 'tcnn'):
            if implementation == 'tcnn':
                print_tcnn_speed_warning('HashEncoding')
            self.build_nn_modules()
        if self.tcnn_encoding is None:
            assert interpolation in (None, 'Linear'), f"interpolation '{interpolation}' is not supported for torch encoding backend"

    def build_nn_modules(self) -> None:
        initial = torch.rand(self.hash_table_size * self.num_levels, self.features_per_level)
        self.hash_table = nn.Parameter((initial * 2 - 1) * self.hash_init_scale)

    @classmethod
    def get_tcnn_encoding_config(cls, num_levels, features_per_level, log2_hashmap_size, min_res, growth_factor, interpolation=None) -> dict:
        result = dict(otype='HashGrid', n_levels=num_levels, n_features_per_level=features_per_level,
                      log2_hashmap_size=log2_hashmap_size, base_resolution=min_res, per_level_scale=growth_factor)
        if interpolation is not None:
            result.update(interpolation=interpolation)
        return result

    def get_out_dim(self) -> int:
        return self.features_per_level * self.num_levels

    def hash_fn(self, in_tensor: Int[Tensor, '*bs num_levels 3']) -> Shaped[Tensor, '*bs num_levels']:
        mixed = in_tensor.long() * in_tensor.new_tensor([1, 2654435761, 805459861], dtype=torch.int64)
        hashed = mixed[..., 0] ^ mixed[..., 1] ^ mixed[..., 2]
        return hashed.remainder(self.hash_table_size) + self.hash_offset.to(in_tensor.device)

    def pytorch_fwd(self, in_tensor: Float[Tensor, '*bs input_dim']) -> Float[Tensor, '*bs output_dim']:
        assert in_tensor.shape[-1] == 3
        points = in_tensor.unsqueeze(-2) * self.scalings.to(in_tensor.device).unsqueeze(-1)
        lower, upper = points.floor(), points.ceil()
        fraction = points - lower
        # Eight corners are evaluated together; the level dimension stays next to xyz for hashing.
        corners = torch.tensor(list(itertools.product((0, 1), repeat=3)), device=points.device, dtype=torch.bool)
        corners = corners.reshape((8,) + (1,) * (points.ndim - 1) + (3,))
        coords = torch.where(corners, upper, lower).long()
        coeff = torch.where(corners, fraction, 1 - fraction).prod(-1)
        values = self.hash_table[self.hash_fn(coords)]
        return (values * coeff.unsqueeze(-1)).sum(0).flatten(-2)

    def forward(self, in_tensor: Float[Tensor, '*bs input_dim']) -> Float[Tensor, '*bs output_dim']:
        return self.pytorch_fwd(in_tensor) if self.tcnn_encoding is None else self.tcnn_encoding(in_tensor)


def _sample_planes(coef, positions):
    coordinates = torch.stack([positions[..., list(pair)] for pair in ((0, 1), (0, 2), (1, 2))])
    return F.grid_sample(coef, coordinates.detach().reshape(3, -1, 1, 2), align_corners=True)


def _sample_lines(coef, positions):
    values = positions.flip(-1).movedim(-1, 0)
    coordinates = torch.stack((torch.zeros_like(values), values), -1).reshape(3, -1, 1, 2).detach()
    return F.grid_sample(coef, coordinates, align_corners=True)


def _resize_parameter(value, size):
    return nn.Parameter(F.interpolate(value.detach(), size=size, mode='bilinear', align_corners=True))


class TensorCPEncoding(Encoding):
    def __init__(self, resolution: int = 256, num_components: int = 24, init_scale: float = .1) -> None:
        super().__init__(3)
        self.resolution, self.num_components = resolution, num_components
        self.line_coef = nn.Parameter(torch.randn(3, num_components, resolution, 1) * init_scale)

    def get_out_dim(self) -> int:
        return self.num_components

    def forward(self, in_tensor: Float[Tensor, '*bs input_dim']) -> Float[Tensor, '*bs output_dim']:
        result = _sample_lines(self.line_coef, in_tensor).prod(0)
        return result.reshape(self.num_components, *in_tensor.shape[:-1]).movedim(0, -1)

    @torch.no_grad()
    def upsample_grid(self, resolution: int) -> None:
        self.line_coef = _resize_parameter(self.line_coef, (resolution, 1))
        self.resolution = resolution


class TensorVMEncoding(Encoding):
    def __init__(self, resolution: int = 128, num_components: int = 24, init_scale: float = .1) -> None:
        super().__init__(3)
        self.resolution, self.num_components = resolution, num_components
        self.plane_coef = nn.Parameter(torch.randn(3, num_components, resolution, resolution) * init_scale)
        self.line_coef = nn.Parameter(torch.randn(3, num_components, resolution, 1) * init_scale)

    def get_out_dim(self) -> int:
        return 3 * self.num_components

    def forward(self, in_tensor: Float[Tensor, '*bs input_dim']) -> Float[Tensor, '*bs output_dim']:
        result = _sample_planes(self.plane_coef, in_tensor) * _sample_lines(self.line_coef, in_tensor)
        return result.reshape(self.get_out_dim(), *in_tensor.shape[:-1]).movedim(0, -1)

    @torch.no_grad()
    def upsample_grid(self, resolution: int) -> None:
        self.plane_coef = _resize_parameter(self.plane_coef, (resolution, resolution))
        self.line_coef = _resize_parameter(self.line_coef, (resolution, 1))
        self.resolution = resolution


class TriplaneEncoding(Encoding):
    def __init__(self, resolution: int = 32, num_components: int = 64, init_scale: float = .1,
                 reduce: Literal['sum', 'product'] = 'sum') -> None:
        super().__init__(3)
        self.resolution, self.num_components, self.init_scale, self.reduce = resolution, num_components, init_scale, reduce
        self.plane_coef = nn.Parameter(torch.randn(3, num_components, resolution, resolution) * init_scale)

    def get_out_dim(self) -> int:
        return self.num_components

    def forward(self, in_tensor: Float[Tensor, '*bs 3']) -> Float[Tensor, '*bs num_components featuresize']:
        sampled = _sample_planes(self.plane_coef, in_tensor)
        combined = sampled.prod(0) if self.reduce == 'product' else sampled.sum(0)
        return combined.squeeze(-1).T.reshape(*in_tensor.shape[:-1], self.num_components)

    @torch.no_grad()
    def upsample_grid(self, resolution: int) -> None:
        self.plane_coef = _resize_parameter(self.plane_coef, (resolution, resolution))
        self.resolution = resolution


class KPlanesEncoding(Encoding):
    def __init__(self, resolution: Sequence[int] = (128, 128, 128), num_components: int = 64,
                 init_a: float = .1, init_b: float = .5, reduce: Literal['sum', 'product'] = 'product') -> None:
        super().__init__(len(resolution))
        self.resolution, self.num_components, self.reduce = resolution, num_components, reduce
        if self.in_dim not in (3, 4):
            raise ValueError(f'The dimension of coordinates must be either 3 (static scenes) or 4 (dynamic scenes). Found resolution with {self.in_dim} dimensions.')
        self.coo_combs = list(itertools.combinations(range(self.in_dim), 2))
        self.plane_coefs = nn.ParameterList()
        for a, b in self.coo_combs:
            value = torch.empty(num_components, resolution[b], resolution[a])
            value.fill_(1) if b == 3 else value.uniform_(init_a, init_b)
            self.plane_coefs.append(nn.Parameter(value))

    def get_out_dim(self) -> int:
        return self.num_components

    def forward(self, in_tensor: Float[Tensor, '*bs input_dim']) -> Float[Tensor, '*bs output_dim']:
        assert any(self.coo_combs)
        result = None
        for pair, plane in zip(self.coo_combs, self.plane_coefs):
            uv = in_tensor[..., pair].reshape(1, 1, -1, 2)
            sampled = F.grid_sample(plane[None], uv, align_corners=True, padding_mode='border').reshape(self.num_components, -1).T
            result = sampled if result is None else (result * sampled if self.reduce == 'product' else result + sampled)
        return result.reshape(*in_tensor.shape[:-1], self.num_components)


class SHEncoding(Encoding):
    def __init__(self, levels: int = 4, implementation: Literal['tcnn', 'torch'] = 'torch') -> None:
        super().__init__(3)
        if not 0 < levels <= MAX_SH_DEGREE + 1:
            raise ValueError(f'Spherical harmonic encoding only supports 1 to {MAX_SH_DEGREE + 1} levels, requested {levels}')
        self.levels, self.tcnn_encoding = levels, None
        if implementation == 'tcnn':
            if TCNN_EXISTS:
                self.tcnn_encoding = tcnn.Encoding(n_input_dims=3, encoding_config=self.get_tcnn_encoding_config(levels))
            else:
                print_tcnn_speed_warning('SHEncoding')

    @classmethod
    def get_tcnn_encoding_config(cls, levels: int) -> dict:
        return dict(otype='SphericalHarmonics', degree=levels)

    def get_out_dim(self) -> int:
        return self.levels * self.levels

    @torch.no_grad()
    def pytorch_fwd(self, in_tensor: Float[Tensor, '*bs input_dim']) -> Float[Tensor, '*bs output_dim']:
        return components_from_spherical_harmonics(self.levels - 1, in_tensor)

    def forward(self, in_tensor: Float[Tensor, '*bs input_dim']) -> Float[Tensor, '*bs output_dim']:
        return self.pytorch_fwd(in_tensor) if self.tcnn_encoding is None else self.tcnn_encoding(in_tensor)
