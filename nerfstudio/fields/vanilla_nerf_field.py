from typing import Dict, Optional, Tuple, Type
import torch
from torch import Tensor, nn
from nerfstudio.cameras.rays import RaySamples
from nerfstudio.field_components.encodings import Encoding, Identity
from nerfstudio.field_components.field_heads import DensityFieldHead, FieldHead, FieldHeadNames, RGBFieldHead
from nerfstudio.field_components.mlp import MLP
from nerfstudio.field_components.spatial_distortions import SpatialDistortion
from nerfstudio.fields.base_field import Field


class NeRFField(Field):
    def __init__(self, position_encoding: Encoding = Identity(3), direction_encoding: Encoding = Identity(3),
                 base_mlp_num_layers: int = 8, base_mlp_layer_width: int = 256, head_mlp_num_layers: int = 2,
                 head_mlp_layer_width: int = 128, skip_connections: Tuple[int] = (4,),
                 field_heads: Optional[Tuple[Type[FieldHead]]] = (RGBFieldHead,), use_integrated_encoding: bool = False,
                 spatial_distortion: Optional[SpatialDistortion] = None) -> None:
        super().__init__()
        self.position_encoding, self.direction_encoding = position_encoding, direction_encoding
        self.use_integrated_encoding, self.spatial_distortion = use_integrated_encoding, spatial_distortion
        self.mlp_base = MLP(position_encoding.get_out_dim(), base_mlp_num_layers, base_mlp_layer_width,
                            skip_connections=skip_connections, out_activation=nn.ReLU())
        self.field_output_density = DensityFieldHead(self.mlp_base.get_out_dim())
        if field_heads:
            self.mlp_head = MLP(self.mlp_base.get_out_dim() + direction_encoding.get_out_dim(),
                                head_mlp_num_layers, head_mlp_layer_width, out_activation=nn.ReLU())
        self.field_heads = nn.ModuleList(head() for head in (field_heads or ()))
        for head in self.field_heads:
            head.set_in_dim(self.mlp_head.get_out_dim())

    def get_density(self, ray_samples: RaySamples) -> Tuple[Tensor, Tensor]:
        frustums = ray_samples.frustums
        points = frustums.get_gaussian_blob() if self.use_integrated_encoding else frustums.get_positions()
        if self.spatial_distortion is not None:
            points = self.spatial_distortion(points)
        encoded = self.position_encoding(points.mean, covs=points.cov) if self.use_integrated_encoding else self.position_encoding(points)
        features = self.mlp_base(encoded)
        return self.field_output_density(features), features

    def get_outputs(self, ray_samples: RaySamples, density_embedding: Optional[Tensor] = None) -> Dict[FieldHeadNames, Tensor]:
        result = {}
        for head in self.field_heads:
            direction = self.direction_encoding(ray_samples.frustums.directions)
            hidden = self.mlp_head(torch.cat((direction, density_embedding), -1))
            result[head.field_head_name] = head(hidden)
        return result
