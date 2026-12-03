from typing import Dict, Optional, Tuple
import torch
from torch import Tensor, nn
from jaxtyping import Float
from nerfstudio.cameras.rays import RaySamples
from nerfstudio.field_components.embedding import Embedding
from nerfstudio.field_components.encodings import Encoding, Identity
from nerfstudio.field_components.field_heads import DensityFieldHead, FieldHeadNames, RGBFieldHead, TransientDensityFieldHead, TransientRGBFieldHead, UncertaintyFieldHead
from nerfstudio.field_components.mlp import MLP
from nerfstudio.fields.base_field import Field


class VanillaNerfWField(Field):
    def __init__(self, num_images: int, position_encoding: Encoding = Identity(3), direction_encoding: Encoding = Identity(3),
                 base_mlp_num_layers: int = 8, base_mlp_layer_width: int = 256, head_mlp_num_layers: int = 2,
                 head_mlp_layer_width: int = 128, appearance_embedding_dim: int = 48, transient_embedding_dim: int = 16,
                 skip_connections: Tuple[int] = (4,)) -> None:
        super().__init__()
        self.num_images, self.position_encoding, self.direction_encoding = num_images, position_encoding, direction_encoding
        self.base_mlp_num_layers, self.base_mlp_layer_width = base_mlp_num_layers, base_mlp_layer_width
        self.head_mlp_num_layers, self.head_mlp_layer_width = head_mlp_num_layers, head_mlp_layer_width
        self.appearance_embedding_dim, self.transient_embedding_dim = appearance_embedding_dim, transient_embedding_dim
        self.embedding_appearance = Embedding(num_images, appearance_embedding_dim) if appearance_embedding_dim > 0 else None
        self.embedding_transient = Embedding(num_images, transient_embedding_dim)
        self.mlp_base = MLP(position_encoding.get_out_dim(), base_mlp_num_layers, base_mlp_layer_width,
                            skip_connections=skip_connections, out_activation=nn.ReLU())
        self.mlp_transient = MLP(self.mlp_base.get_out_dim() + transient_embedding_dim, 4,
                                 base_mlp_layer_width, base_mlp_layer_width // 2, out_activation=nn.ReLU())
        appearance_width = self.embedding_appearance.get_out_dim() if self.embedding_appearance is not None else 0
        self.mlp_head = MLP(self.mlp_base.get_out_dim() + direction_encoding.get_out_dim() + appearance_width,
                            head_mlp_num_layers, head_mlp_layer_width, out_activation=nn.ReLU())
        self.field_head_density = DensityFieldHead(self.mlp_base.get_out_dim())
        self.field_head_rgb = RGBFieldHead(self.mlp_head.get_out_dim())
        self.field_head_transient_uncertainty = UncertaintyFieldHead(self.mlp_transient.get_out_dim())
        self.field_head_transient_rgb = TransientRGBFieldHead(self.mlp_transient.get_out_dim())
        self.field_head_transient_density = TransientDensityFieldHead(self.mlp_transient.get_out_dim())

    def get_density(self, ray_samples: RaySamples) -> Tuple[Tensor, Tensor]:
        # Stateful encoders observe two evaluations per density query.
        self.position_encoding(ray_samples.frustums.get_positions())
        features = self.mlp_base(self.position_encoding(ray_samples.frustums.get_positions()))
        return self.field_head_density(features), features

    def get_outputs(self, ray_samples: RaySamples, density_embedding: Optional[Float[Tensor, '*batch embedding_size']] = None) -> Dict[FieldHeadNames, Tensor]:
        direction = self.direction_encoding(ray_samples.frustums.directions)
        if ray_samples.camera_indices is None:
            raise AttributeError('Camera indices are not provided.')
        indices = ray_samples.camera_indices.squeeze().to(ray_samples.frustums.origins.device)
        inputs = [density_embedding, direction]
        if self.embedding_appearance is not None:
            inputs.append(self.embedding_appearance(indices))
        result = {FieldHeadNames.RGB: self.field_head_rgb(self.mlp_head(torch.cat(inputs, -1)))}
        transient = self.mlp_transient(torch.cat((density_embedding, self.embedding_transient(indices)), -1))
        for head in (self.field_head_transient_uncertainty, self.field_head_transient_rgb, self.field_head_transient_density):
            result[head.field_head_name] = head(transient)
        return result
