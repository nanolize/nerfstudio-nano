from typing import Dict, Optional
import torch
from torch import Tensor, nn
from nerfstudio.cameras.rays import RaySamples
from nerfstudio.data.scene_box import SceneBox
from nerfstudio.field_components.encodings import Encoding, Identity, SHEncoding
from nerfstudio.field_components.field_heads import FieldHeadNames, RGBFieldHead
from nerfstudio.field_components.mlp import MLP
from nerfstudio.fields.base_field import Field


class TensoRFField(Field):
    def __init__(self, aabb: Tensor, feature_encoding: Encoding = Identity(3), direction_encoding: Encoding = Identity(3),
                 density_encoding: Encoding = Identity(3), color_encoding: Encoding = Identity(3), appearance_dim: int = 27,
                 head_mlp_num_layers: int = 2, head_mlp_layer_width: int = 128, use_sh: bool = False, sh_levels: int = 2) -> None:
        super().__init__()
        self.aabb = nn.Parameter(aabb, requires_grad=False)
        self.feature_encoding, self.direction_encoding = feature_encoding, direction_encoding
        self.density_encoding, self.color_encoding, self.use_sh = density_encoding, color_encoding, use_sh
        self.mlp_head = MLP(appearance_dim + 3 + direction_encoding.get_out_dim() + feature_encoding.get_out_dim(),
                            head_mlp_num_layers, head_mlp_layer_width, out_activation=nn.ReLU())
        if use_sh:
            self.sh = SHEncoding(sh_levels)
        self.B = nn.Linear(color_encoding.get_out_dim(), 3 * self.sh.get_out_dim() if use_sh else appearance_dim, bias=False)
        self.field_output_rgb = RGBFieldHead(self.mlp_head.get_out_dim())

    def _positions(self, ray_samples):
        return SceneBox.get_normalized_positions(ray_samples.frustums.get_positions(), self.aabb).mul(2).sub(1)

    def get_density(self, ray_samples: RaySamples) -> Tensor:
        return self.density_encoding(self._positions(ray_samples)).sum(-1)[:, :, None].relu()

    def get_outputs(self, ray_samples: RaySamples, density_embedding: Optional[Tensor] = None) -> Tensor:
        direction = ray_samples.frustums.directions
        features = self.B(self.color_encoding(self._positions(ray_samples)))
        if self.use_sh:
            basis = self.sh(direction)[:, :, None]
            return ((features.reshape(basis.shape[0], basis.shape[1], 3, basis.shape[-1]) * basis).sum(-1) + .5).relu()
        inputs = torch.cat((features, direction, self.feature_encoding(features), self.direction_encoding(direction)), -1)
        return self.field_output_rgb(self.mlp_head(inputs))

    def forward(self, ray_samples: RaySamples, compute_normals: bool = False, mask: Optional[Tensor] = None,
                bg_color: Optional[Tensor] = None) -> Dict[FieldHeadNames, Tensor]:
        if compute_normals is True:
            raise ValueError('Surface normals are not currently supported with TensoRF')
        if mask is None or bg_color is None:
            density, rgb = self.get_density(ray_samples), self.get_outputs(ray_samples)
        else:
            density = torch.zeros(ray_samples.shape)[:, :, None].to(mask.device)
            rgb = bg_color.repeat(ray_samples[:, :, None].shape)
            if mask.any():
                selected = ray_samples[mask, :]
                density[mask], rgb[mask] = self.get_density(selected), self.get_outputs(selected)
                density.requires_grad_()
                rgb.requires_grad_()
        return {FieldHeadNames.DENSITY: density, FieldHeadNames.RGB: rgb}
