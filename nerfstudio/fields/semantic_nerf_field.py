from typing import Dict, Optional, Tuple
import torch
from torch import Tensor, nn
from nerfstudio.cameras.rays import RaySamples
from nerfstudio.field_components.encodings import Encoding, Identity
from nerfstudio.field_components.field_heads import DensityFieldHead, FieldHeadNames, RGBFieldHead, SemanticFieldHead
from nerfstudio.field_components.mlp import MLP
from nerfstudio.fields.base_field import Field


class SemanticNerfField(Field):
    def __init__(self, num_semantic_classes: int, position_encoding: Encoding = Identity(3), direction_encoding: Encoding = Identity(3),
                 base_mlp_num_layers: int = 8, base_mlp_layer_width: int = 256, head_mlp_num_layers: int = 2,
                 head_mlp_layer_width: int = 128, skip_connections: Tuple[int] = (4,)) -> None:
        super().__init__()
        self.num_semantic_classes = num_semantic_classes
        self.position_encoding, self.direction_encoding = position_encoding, direction_encoding
        self.mlp_base = MLP(position_encoding.get_out_dim(), base_mlp_num_layers, base_mlp_layer_width,
                            skip_connections=skip_connections, out_activation=nn.ReLU())
        self.mlp_head = MLP(self.mlp_base.get_out_dim() + direction_encoding.get_out_dim(), head_mlp_num_layers,
                            head_mlp_layer_width, out_activation=nn.ReLU())
        self.mlp_semantic = MLP(self.mlp_head.get_out_dim(), 1, head_mlp_layer_width // 2, out_activation=nn.ReLU())
        self.field_head_density = DensityFieldHead(self.mlp_base.get_out_dim())
        self.field_head_rgb = RGBFieldHead(self.mlp_head.get_out_dim())
        self.field_head_semantic = SemanticFieldHead(num_semantic_classes, self.mlp_semantic.get_out_dim())

    def get_density(self, ray_samples: RaySamples) -> Tuple[Tensor, Tensor]:
        features = self.mlp_base(self.position_encoding(ray_samples.frustums.get_positions()))
        return self.field_head_density(features), features

    def get_outputs(self, ray_samples: RaySamples, density_embedding: Optional[Tensor] = None) -> Dict[FieldHeadNames, Tensor]:
        features = self.mlp_head(torch.cat((self.direction_encoding(ray_samples.frustums.directions), density_embedding), -1))
        return {FieldHeadNames.RGB: self.field_head_rgb(features),
                FieldHeadNames.SEMANTICS: self.field_head_semantic(self.mlp_semantic(features))}
