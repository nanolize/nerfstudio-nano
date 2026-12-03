from typing import Literal, Optional, Tuple
import torch
from torch import Tensor, nn
from nerfstudio.cameras.rays import RaySamples
from nerfstudio.field_components.activations import trunc_exp
from nerfstudio.field_components.encodings import HashEncoding
from nerfstudio.field_components.mlp import MLP
from nerfstudio.field_components.spatial_distortions import SpatialDistortion
from nerfstudio.fields.base_field import Field, normalized_field_positions


class HashMLPDensityField(Field):
    aabb: Tensor

    def __init__(self, aabb: Tensor, num_layers: int = 2, hidden_dim: int = 64,
                 spatial_distortion: Optional[SpatialDistortion] = None, use_linear: bool = False,
                 num_levels: int = 8, max_res: int = 1024, base_res: int = 16, log2_hashmap_size: int = 18,
                 features_per_level: int = 2, average_init_density: float = 1., implementation: Literal['tcnn', 'torch'] = 'tcnn') -> None:
        super().__init__()
        self.register_buffer('aabb', aabb)
        for name, value in (('max_res', max_res), ('num_levels', num_levels), ('log2_hashmap_size', log2_hashmap_size)):
            self.register_buffer(name, torch.tensor(value))
        self.spatial_distortion, self.use_linear, self.average_init_density = spatial_distortion, use_linear, average_init_density
        self.encoding = HashEncoding(num_levels, base_res, max_res, log2_hashmap_size, features_per_level, implementation=implementation)
        if use_linear:
            self.linear = nn.Linear(self.encoding.get_out_dim(), 1)
        else:
            self.mlp_base = nn.Sequential(self.encoding, MLP(self.encoding.get_out_dim(), num_layers, hidden_dim, 1, implementation=implementation))

    def get_density(self, ray_samples: RaySamples) -> Tuple[Tensor, None]:
        points, inside = normalized_field_positions(self, ray_samples)
        flat = points.reshape(-1, 3)
        raw = self.linear(self.encoding(flat).to(points)) if self.use_linear else self.mlp_base(flat).to(points)
        density = trunc_exp(raw.reshape(*ray_samples.frustums.shape, -1)) * self.average_init_density
        return density * inside, None

    def get_outputs(self, ray_samples: RaySamples, density_embedding: Optional[Tensor] = None) -> dict:
        return {}
