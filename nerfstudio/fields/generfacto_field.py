from typing import Dict, Literal, Optional, Tuple
import torch
from torch import Tensor, nn
from nerfstudio.cameras.rays import RayBundle, RaySamples
from nerfstudio.data.scene_box import SceneBox
from nerfstudio.field_components.activations import trunc_exp
from nerfstudio.field_components.encodings import HashEncoding, SHEncoding
from nerfstudio.field_components.field_heads import FieldHeadNames
from nerfstudio.field_components.mlp import MLP
from nerfstudio.fields.base_field import Field, get_normalized_directions


class GenerfactoField(Field):
    def __init__(self, aabb: Tensor, num_layers: int = 2, hidden_dim: int = 64, geo_feat_dim: int = 15,
                 num_levels: int = 16, max_res: int = 256, log2_hashmap_size: int = 19,
                 num_layers_color: int = 3, hidden_dim_color: int = 64, implementation: Literal['tcnn', 'torch'] = 'tcnn') -> None:
        super().__init__()
        self.aabb, self.geo_feat_dim = nn.Parameter(aabb, requires_grad=False), geo_feat_dim
        self.direction_encoding = SHEncoding(4, implementation)
        encoding = HashEncoding(num_levels, 16, max_res, log2_hashmap_size, 2, implementation=implementation)
        self.mlp_base = nn.Sequential(encoding, MLP(encoding.get_out_dim(), num_layers, hidden_dim, geo_feat_dim + 1, implementation=implementation))
        self.mlp_background_color = MLP(self.direction_encoding.get_out_dim(), 2, 32, 3,
                                        out_activation=nn.Sigmoid(), implementation=implementation)
        self.mlp_head = MLP(geo_feat_dim, num_layers_color, hidden_dim_color, 3, out_activation=nn.Sigmoid(), implementation=implementation)

    def get_density(self, ray_samples: RaySamples) -> Tuple[Tensor, Tensor]:
        points = SceneBox.get_normalized_positions(ray_samples.frustums.get_positions(), self.aabb).requires_grad_(True)
        self._sample_locations = points
        hidden = self.mlp_base(points.reshape(-1, 3)).reshape(*ray_samples.frustums.shape, -1)
        raw, features = hidden.split((1, self.geo_feat_dim), -1)
        self._density_before_activation = raw
        return trunc_exp(raw.to(points)), features

    def get_background_rgb(self, ray_bundle: RayBundle) -> Tensor:
        direction = get_normalized_directions(ray_bundle.directions)
        encoded = self.direction_encoding(direction.reshape(-1, 3))
        return self.mlp_background_color(encoded).reshape(*direction.shape[:-1], -1).to(direction)

    def get_outputs(self, ray_samples: RaySamples, density_embedding: Optional[Tensor] = None) -> Dict[FieldHeadNames, Tensor]:
        assert density_embedding is not None
        direction = get_normalized_directions(ray_samples.frustums.directions)
        value = self.mlp_head(density_embedding.reshape(-1, self.geo_feat_dim)).reshape(*direction.shape[:-1], -1)
        return {FieldHeadNames.RGB: value.to(direction)}
