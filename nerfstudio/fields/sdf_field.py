import math
from dataclasses import dataclass, field
from typing import Dict, Literal, Optional, Type
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from jaxtyping import Float
from nerfstudio.cameras.rays import RaySamples
from nerfstudio.field_components.embedding import Embedding
from nerfstudio.field_components.encodings import NeRFEncoding
from nerfstudio.field_components.field_heads import FieldHeadNames
from nerfstudio.field_components.spatial_distortions import SpatialDistortion
from nerfstudio.fields.base_field import Field, FieldConfig, appearance_features
from nerfstudio.utils.external import tcnn


class LearnedVariance(nn.Module):
    variance: Tensor

    def __init__(self, init_val):
        super().__init__()
        self.variance = nn.Parameter(torch.ones(1) * init_val)

    def forward(self, x: Float[Tensor, '1']) -> Float[Tensor, '1']:
        return (10 * self.variance).exp() * torch.ones(len(x), 1, device=x.device)

    def get_variance(self) -> Float[Tensor, '1']:
        return (10 * self.variance).exp().clamp(1e-6, 1e6)


@dataclass
class SDFFieldConfig(FieldConfig):
    _target: Type = field(default_factory=lambda: SDFField)
    num_layers: int = 8
    hidden_dim: int = 256
    geo_feat_dim: int = 256
    num_layers_color: int = 4
    hidden_dim_color: int = 256
    appearance_embedding_dim: int = 32
    use_appearance_embedding: bool = False
    bias: float = .8
    geometric_init: bool = True
    inside_outside: bool = True
    weight_norm: bool = True
    use_grid_feature: bool = False
    divide_factor: float = 2.
    beta_init: float = .1
    encoding_type: Literal['hash', 'periodic', 'tensorf_vm'] = 'hash'
    num_levels: int = 16
    max_res: int = 2048
    base_res: int = 16
    log2_hashmap_size: int = 19
    features_per_level: int = 2
    use_hash: bool = True
    smoothstep: bool = True


class SDFField(Field):
    config: SDFFieldConfig

    def __init__(self, config: SDFFieldConfig, aabb: Float[Tensor, '2 3'], num_images: int,
                 use_average_appearance_embedding: bool = False, spatial_distortion: Optional[SpatialDistortion] = None) -> None:
        super().__init__()
        self.config, self.aabb = config, nn.Parameter(aabb, requires_grad=False)
        self.spatial_distortion, self.num_images = spatial_distortion, num_images
        self.embedding_appearance = Embedding(num_images, config.appearance_embedding_dim)
        self.use_average_appearance_embedding = use_average_appearance_embedding
        self.use_grid_feature, self.divide_factor = config.use_grid_feature, config.divide_factor
        growth = math.exp((math.log(config.max_res) - math.log(config.base_res)) / (config.num_levels - 1))
        if config.encoding_type == 'hash':
            self.encoding = tcnn.Encoding(n_input_dims=3, encoding_config=dict(
                otype='HashGrid' if config.use_hash else 'DenseGrid', n_levels=config.num_levels,
                n_features_per_level=config.features_per_level, log2_hashmap_size=config.log2_hashmap_size,
                base_resolution=config.base_res, per_level_scale=growth,
                interpolation='Smoothstep' if config.smoothstep else 'Linear'))
        self.position_encoding = NeRFEncoding(3, 6, 0., 5.)
        self.direction_encoding = NeRFEncoding(3, 4, 0., 3., include_input=True)
        self.initialize_geo_layers()
        self.deviation_network = LearnedVariance(config.beta_init)
        input_width = 6 + self.direction_encoding.get_out_dim() + config.geo_feat_dim + self.embedding_appearance.get_out_dim()
        widths = [input_width] + [config.hidden_dim_color] * config.num_layers_color + [3]
        self.num_layers_color = len(widths)
        for index, (before, after) in enumerate(zip(widths, widths[1:])):
            layer = nn.Linear(before, after)
            setattr(self, f'clin{index}', nn.utils.weight_norm(layer) if config.weight_norm else layer)
        self.softplus, self.relu, self.sigmoid = nn.Softplus(beta=100), nn.ReLU(), nn.Sigmoid()
        self._cos_anneal_ratio = 1.
        if self.use_grid_feature:
            assert spatial_distortion is not None, 'spatial distortion must be provided when using grid feature'

    def initialize_geo_layers(self) -> None:
        cfg = self.config
        input_width = 3 + self.position_encoding.get_out_dim() + self.encoding.n_output_dims
        widths = [input_width] + [cfg.hidden_dim] * cfg.num_layers + [1 + cfg.geo_feat_dim]
        self.num_layers, self.skip_in = len(widths), [4]
        for index, before in enumerate(widths[:-1]):
            after = widths[index + 1] - (input_width if index + 1 in self.skip_in else 0)
            layer = nn.Linear(before, after)
            if cfg.geometric_init:
                if index == len(widths) - 2:
                    sign = -1 if cfg.inside_outside else 1
                    nn.init.normal_(layer.weight, mean=sign * math.sqrt(math.pi / before), std=.0001)
                    nn.init.constant_(layer.bias, -sign * cfg.bias)
                else:
                    nn.init.zeros_(layer.bias)
                    std = math.sqrt(2 / after)
                    if index == 0:
                        nn.init.zeros_(layer.weight[:, 3:])
                        nn.init.normal_(layer.weight[:, :3], 0., std)
                    else:
                        nn.init.normal_(layer.weight, 0., std)
                        if index in self.skip_in:
                            nn.init.zeros_(layer.weight[:, -(input_width - 3):])
            setattr(self, f'glin{index}', nn.utils.weight_norm(layer) if cfg.weight_norm else layer)

    def set_cos_anneal_ratio(self, anneal: float) -> None:
        self._cos_anneal_ratio = anneal

    def forward_geonetwork(self, inputs: Float[Tensor, '*batch 3']) -> Float[Tensor, '*batch geo_features+1']:
        if self.use_grid_feature:
            assert self.spatial_distortion is not None, 'spatial distortion must be provided when using grid feature'
            grid = self.encoding((self.spatial_distortion(inputs) + 2) / 4)
        else:
            grid = torch.zeros_like(inputs[:, :1].repeat(1, self.encoding.n_output_dims))
        encoded = torch.cat((inputs, self.position_encoding(inputs), grid), -1)
        value = encoded
        for index in range(self.num_layers - 1):
            if index in self.skip_in:
                value = torch.cat((value, encoded), 1) / math.sqrt(2)
            value = getattr(self, f'glin{index}')(value)
            if index + 2 < self.num_layers:
                value = self.softplus(value)
        return value

    def get_sdf(self, ray_samples: RaySamples) -> Float[Tensor, 'num_samples ... 1']:
        inputs = ray_samples.frustums.get_start_positions().reshape(-1, 3)
        return self.forward_geonetwork(inputs).reshape(*ray_samples.frustums.shape, -1)[..., :1]

    def _sdf_and_gradient(self, points):
        points.requires_grad_(True)
        with torch.enable_grad():
            hidden = self.forward_geonetwork(points)
            sdf, features = hidden.split((1, self.config.geo_feat_dim), -1)
        derivative, = torch.autograd.grad(sdf, points, torch.ones_like(sdf), create_graph=True, retain_graph=True, only_inputs=True)
        return sdf, features, derivative

    def get_alpha(self, ray_samples: RaySamples, sdf: Optional[Float[Tensor, 'num_samples ... 1']] = None,
                  gradients: Optional[Float[Tensor, 'num_samples ... 1']] = None) -> Float[Tensor, 'num_samples ... 1']:
        if sdf is None or gradients is None:
            sdf, _, gradients = self._sdf_and_gradient(ray_samples.frustums.get_start_positions())
        cosine = (ray_samples.frustums.directions * gradients).sum(-1, keepdim=True)
        ratio = self._cos_anneal_ratio
        slope = -((.5 - cosine * .5).relu() * (1 - ratio) + (-cosine).relu() * ratio)
        assert ray_samples.deltas is not None, 'Ray samples must have deltas for alpha computation.'
        change = slope * ray_samples.deltas * .5
        inverse_variance = self.deviation_network.get_variance()
        start, end = ((sdf - change) * inverse_variance).sigmoid(), ((sdf + change) * inverse_variance).sigmoid()
        return ((start - end + 1e-5) / (start + 1e-5)).clamp(0, 1)

    def get_density(self, ray_samples: RaySamples):
        raise NotImplementedError

    def get_colors(self, points: Float[Tensor, '*batch 3'], directions: Float[Tensor, '*batch 3'],
                   normals: Float[Tensor, '*batch 3'], geo_features: Float[Tensor, '*batch geo_feat_dim'],
                   camera_indices: Tensor) -> Float[Tensor, '*batch 3']:
        appearance = appearance_features(self, camera_indices, directions, self.config.appearance_embedding_dim)
        if self.training and not self.config.use_appearance_embedding:
            appearance = torch.zeros_like(appearance)
        value = torch.cat((points, self.direction_encoding(directions), normals,
            geo_features.reshape(-1, self.config.geo_feat_dim), appearance.reshape(-1, self.config.appearance_embedding_dim)), -1)
        for index in range(self.num_layers_color - 1):
            value = getattr(self, f'clin{index}')(value)
            if index + 2 < self.num_layers_color:
                value = self.relu(value)
        return self.sigmoid(value)

    def get_outputs(self, ray_samples: RaySamples, density_embedding: Optional[Tensor] = None,
                    return_alphas: bool = False) -> Dict[FieldHeadNames, Tensor]:
        if ray_samples.camera_indices is None:
            raise AttributeError('Camera indices are not provided.')
        points = ray_samples.frustums.get_start_positions().reshape(-1, 3)
        sdf, features, gradient = self._sdf_and_gradient(points)
        directions = ray_samples.frustums.directions
        rgb = self.get_colors(points, directions.reshape(-1, 3), gradient, features, ray_samples.camera_indices.squeeze())
        shape = directions.shape[:-1]
        rgb, sdf, gradient = (value.reshape(*shape, -1) for value in (rgb, sdf, gradient))
        result = {FieldHeadNames.RGB: rgb, FieldHeadNames.SDF: sdf, FieldHeadNames.GRADIENT: gradient,
                  FieldHeadNames.NORMALS: F.normalize(gradient, dim=-1)}
        if return_alphas:
            result[FieldHeadNames.ALPHA] = self.get_alpha(ray_samples, sdf, gradient)
        return result

    def forward(self, ray_samples: RaySamples, compute_normals: bool = False, return_alphas: bool = False) -> Dict[FieldHeadNames, Tensor]:
        return self.get_outputs(ray_samples, return_alphas=return_alphas)
