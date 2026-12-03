from typing import Dict, Literal, Optional, Tuple
import torch
from torch import Tensor, nn
from nerfstudio.cameras.rays import RaySamples
from nerfstudio.field_components.activations import trunc_exp
from nerfstudio.field_components.embedding import Embedding
from nerfstudio.field_components.encodings import NeRFEncoding, SHEncoding
from nerfstudio.field_components.field_heads import FieldHeadNames, PredNormalsFieldHead, SemanticFieldHead, TransientDensityFieldHead, TransientRGBFieldHead, UncertaintyFieldHead
from nerfstudio.field_components.mlp import MLP, MLPWithHashEncoding
from nerfstudio.field_components.spatial_distortions import SpatialDistortion
from nerfstudio.fields.base_field import Field, get_normalized_directions, normalized_field_positions, appearance_features


class NerfactoField(Field):
    aabb: Tensor

    def __init__(self, aabb: Tensor, num_images: int, num_layers: int = 2, hidden_dim: int = 64, geo_feat_dim: int = 15,
                 num_levels: int = 16, base_res: int = 16, max_res: int = 2048, log2_hashmap_size: int = 19,
                 num_layers_color: int = 3, num_layers_transient: int = 2, features_per_level: int = 2,
                 hidden_dim_color: int = 64, hidden_dim_transient: int = 64, appearance_embedding_dim: int = 32,
                 transient_embedding_dim: int = 16, use_transient_embedding: bool = False, use_semantics: bool = False,
                 num_semantic_classes: int = 100, pass_semantic_gradients: bool = False, use_pred_normals: bool = False,
                 use_average_appearance_embedding: bool = False, spatial_distortion: Optional[SpatialDistortion] = None,
                 average_init_density: float = 1., implementation: Literal['tcnn', 'torch'] = 'tcnn') -> None:
        super().__init__()
        self.register_buffer('aabb', aabb)
        for name, value in (('max_res', max_res), ('num_levels', num_levels), ('log2_hashmap_size', log2_hashmap_size)):
            self.register_buffer(name, torch.tensor(value))
        self.geo_feat_dim, self.num_images, self.base_res = geo_feat_dim, num_images, base_res
        self.spatial_distortion, self.average_init_density = spatial_distortion, average_init_density
        self.appearance_embedding_dim = appearance_embedding_dim
        self.embedding_appearance = Embedding(num_images, appearance_embedding_dim) if appearance_embedding_dim > 0 else None
        self.use_average_appearance_embedding = use_average_appearance_embedding
        self.use_transient_embedding, self.use_semantics, self.use_pred_normals = use_transient_embedding, use_semantics, use_pred_normals
        self.pass_semantic_gradients, self.step = pass_semantic_gradients, 0
        self.direction_encoding = SHEncoding(4, implementation)
        self.position_encoding = NeRFEncoding(3, 2, 0, 1, implementation=implementation)
        self.mlp_base = MLPWithHashEncoding(num_levels=num_levels, min_res=base_res, max_res=max_res,
            log2_hashmap_size=log2_hashmap_size, features_per_level=features_per_level, num_layers=num_layers,
            layer_width=hidden_dim, out_dim=geo_feat_dim + 1, implementation=implementation)
        if use_transient_embedding:
            self.transient_embedding_dim = transient_embedding_dim
            self.embedding_transient = Embedding(num_images, transient_embedding_dim)
            self.mlp_transient = MLP(geo_feat_dim + transient_embedding_dim, num_layers_transient, hidden_dim_transient,
                                     hidden_dim_transient, implementation=implementation)
            self.field_head_transient_uncertainty = UncertaintyFieldHead(hidden_dim_transient)
            self.field_head_transient_rgb = TransientRGBFieldHead(hidden_dim_transient)
            self.field_head_transient_density = TransientDensityFieldHead(hidden_dim_transient)
        if use_semantics:
            self.mlp_semantics = MLP(geo_feat_dim, 2, 64, hidden_dim_transient, implementation=implementation)
            self.field_head_semantics = SemanticFieldHead(num_semantic_classes, hidden_dim_transient)
        if use_pred_normals:
            self.mlp_pred_normals = MLP(geo_feat_dim + self.position_encoding.get_out_dim(), 3, 64, hidden_dim_transient, implementation=implementation)
            self.field_head_pred_normals = PredNormalsFieldHead(hidden_dim_transient)
        self.mlp_head = MLP(self.direction_encoding.get_out_dim() + geo_feat_dim + appearance_embedding_dim,
            num_layers_color, hidden_dim_color, 3, out_activation=nn.Sigmoid(), implementation=implementation)

    def get_density(self, ray_samples: RaySamples) -> Tuple[Tensor, Tensor]:
        points, inside = normalized_field_positions(self, ray_samples)
        assert points.numel() > 0, 'positions is empty.'
        self._sample_locations = points.requires_grad_(True)
        flat = points.reshape(-1, 3)
        assert flat.numel() > 0, 'positions_flat is empty.'
        features = self.mlp_base(flat).reshape(*ray_samples.frustums.shape, -1)
        raw, embedding = features.split((1, self.geo_feat_dim), -1)
        self._density_before_activation = raw
        return trunc_exp(raw.to(points)) * self.average_init_density * inside, embedding

    def get_outputs(self, ray_samples: RaySamples, density_embedding: Optional[Tensor] = None) -> Dict[FieldHeadNames, Tensor]:
        assert density_embedding is not None
        if ray_samples.camera_indices is None:
            raise AttributeError('Camera indices are not provided.')
        indices = ray_samples.camera_indices.squeeze()
        direction = get_normalized_directions(ray_samples.frustums.directions)
        shape = direction.shape[:-1]
        features = density_embedding.reshape(-1, self.geo_feat_dim)
        outputs = {}
        if self.use_transient_embedding and self.training:
            transient = self.embedding_transient(indices).reshape(-1, self.transient_embedding_dim)
            hidden = self.mlp_transient(torch.cat((features, transient), -1)).reshape(*shape, -1).to(direction)
            for head in (self.field_head_transient_uncertainty, self.field_head_transient_rgb, self.field_head_transient_density):
                outputs[head.field_head_name] = head(hidden)
        if self.use_semantics:
            semantic_features = features if self.pass_semantic_gradients else features.detach()
            hidden = self.mlp_semantics(semantic_features).reshape(*shape, -1).to(direction)
            outputs[FieldHeadNames.SEMANTICS] = self.field_head_semantics(hidden)
        if self.use_pred_normals:
            position = self.position_encoding(ray_samples.frustums.get_positions().reshape(-1, 3))
            hidden = self.mlp_pred_normals(torch.cat((position, features), -1)).reshape(*shape, -1).to(direction)
            outputs[FieldHeadNames.PRED_NORMALS] = self.field_head_pred_normals(hidden)
        color_inputs = [self.direction_encoding(direction.reshape(-1, 3)), features]
        if self.embedding_appearance is not None:
            appearance = appearance_features(self, indices, direction, self.appearance_embedding_dim)
            color_inputs.append(appearance.reshape(-1, self.appearance_embedding_dim))
        outputs[FieldHeadNames.RGB] = self.mlp_head(torch.cat(color_inputs, -1)).reshape(*shape, -1).to(direction)
        return outputs
