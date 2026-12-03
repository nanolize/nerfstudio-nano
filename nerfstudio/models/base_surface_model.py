from __future__ import annotations
from abc import abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Tuple, Type
import torch
import torch.nn.functional as F
from torch.nn import Parameter
from nerfstudio.cameras.rays import RayBundle
from nerfstudio.field_components.encodings import NeRFEncoding
from nerfstudio.field_components.field_heads import FieldHeadNames as H
from nerfstudio.field_components.spatial_distortions import SceneContraction
from nerfstudio.fields.nerfacto_field import NerfactoField
from nerfstudio.fields.sdf_field import SDFFieldConfig
from nerfstudio.fields.vanilla_nerf_field import NeRFField
from nerfstudio.model_components.losses import L1Loss, MSELoss, ScaleAndShiftInvariantLoss, monosdf_normal_loss
from nerfstudio.model_components.ray_samplers import LinearDisparitySampler
from nerfstudio.model_components.renderers import SemanticRenderer
from nerfstudio.model_components.scene_colliders import AABBBoxCollider, NearFarCollider
from nerfstudio.models.base_model import Model, ModelConfig
from nerfstudio.models._common import rgb_modules, rgb_loss, image_report
from nerfstudio.utils import colormaps
from nerfstudio.utils.colors import get_color
from nerfstudio.utils.math import normalized_depth_scale_and_shift

@dataclass
class SurfaceModelConfig(ModelConfig):
    _target: Type = field(default_factory=lambda: SurfaceModel)
    near_plane: float = .05
    far_plane: float = 4.
    far_plane_bg: float = 1000.
    background_color: Literal['random', 'last_sample', 'white', 'black'] = 'black'
    use_average_appearance_embedding: bool = False
    eikonal_loss_mult: float = .1
    fg_mask_loss_mult: float = .01
    mono_normal_loss_mult: float = 0.
    mono_depth_loss_mult: float = 0.
    sdf_field: SDFFieldConfig = field(default_factory=SDFFieldConfig)
    background_model: Literal['grid', 'mlp', 'none'] = 'mlp'
    num_samples_outside: int = 32
    periodic_tvl_mult: float = 0.
    overwrite_near_far_plane: bool = False

class SurfaceModel(Model):
    config: SurfaceModelConfig

    def populate_modules(self):
        super().populate_modules()
        c = self.config
        self.scene_contraction = SceneContraction(order=float('inf'))
        self.field = c.sdf_field.setup(aabb=self.scene_box.aabb, spatial_distortion=self.scene_contraction,
            num_images=self.num_train_data, use_average_appearance_embedding=c.use_average_appearance_embedding)
        self.collider = (NearFarCollider(near_plane=c.near_plane, far_plane=c.far_plane) if c.overwrite_near_far_plane
                         else AABBBoxCollider(self.scene_box, near_plane=.05))
        if c.background_model == 'grid':
            self.field_background = NerfactoField(self.scene_box.aabb, spatial_distortion=self.scene_contraction,
                num_images=self.num_train_data, use_average_appearance_embedding=c.use_average_appearance_embedding)
        elif c.background_model == 'mlp':
            self.field_background = NeRFField(
                position_encoding=NeRFEncoding(in_dim=3, num_frequencies=10, min_freq_exp=0., max_freq_exp=9., include_input=True),
                direction_encoding=NeRFEncoding(in_dim=3, num_frequencies=4, min_freq_exp=0., max_freq_exp=3., include_input=True),
                spatial_distortion=self.scene_contraction)
        else:
            self.field_background = Parameter(torch.ones(1), requires_grad=False)
        self.sampler_bg = LinearDisparitySampler(num_samples=c.num_samples_outside)
        rgb_modules(self, depth='expected', normalized=False)
        if c.background_color in ('white', 'black'):
            self.renderer_rgb.background_color = get_color(c.background_color)
        self.renderer_normal = SemanticRenderer()
        self.rgb_loss, self.eikonal_loss = L1Loss(), MSELoss()
        self.depth_loss = ScaleAndShiftInvariantLoss(alpha=.5, scales=1)

    def get_param_groups(self) -> Dict[str, List[Parameter]]:
        background = self.field_background
        return dict(fields=list(self.field.parameters()), field_background=[background] if isinstance(background, Parameter) else list(background.parameters()))

    @abstractmethod
    def sample_and_forward_field(self, ray_bundle: RayBundle) -> Dict[str, Any]:
        pass

    def get_outputs(self, ray_bundle: RayBundle) -> Dict[str, torch.Tensor]:
        assert ray_bundle.metadata is not None and 'directions_norm' in ray_bundle.metadata, 'directions_norm is required in ray_bundle.metadata'
        sampled = self.sample_and_forward_field(ray_bundle=ray_bundle)
        values, weights, samples = sampled['field_outputs'], sampled['weights'], sampled['ray_samples']
        result = dict(rgb=self.renderer_rgb(rgb=values[H.RGB], weights=weights),
            depth=self.renderer_depth(weights=weights, ray_samples=samples) / ray_bundle.metadata['directions_norm'],
            normal=self.renderer_normal(semantics=values[H.NORMALS], weights=weights),
            accumulation=self.renderer_accumulation(weights=weights), weights=weights, directions_norm=ray_bundle.metadata['directions_norm'])
        if self.config.background_model != 'none':
            assert isinstance(self.field_background, torch.nn.Module), 'field_background should be a module'
            assert ray_bundle.fars is not None, 'fars is required in ray_bundle'
            ray_bundle.nears = ray_bundle.fars
            ray_bundle.fars = torch.full_like(ray_bundle.fars, self.config.far_plane_bg)
            background_samples = self.sampler_bg(ray_bundle)
            assert not isinstance(self.field_background, Parameter)
            background = self.field_background(background_samples)
            background_weights = background_samples.get_weights(background[H.DENSITY])
            result.update(bg_rgb=self.renderer_rgb(rgb=background[H.RGB], weights=background_weights),
                bg_depth=self.renderer_depth(weights=background_weights, ray_samples=background_samples),
                bg_accumulation=self.renderer_accumulation(weights=background_weights), bg_weights=background_weights)
            result['rgb'] = result['rgb'] + sampled['bg_transmittance'] * result['bg_rgb']
        if self.training:
            result['eik_grad'] = values[H.GRADIENT]
            result.update(sampled)
        if 'weights_list' in sampled:
            for index, (w, s) in enumerate(zip(sampled['weights_list'][:-1], sampled['ray_samples_list'][:-1])):
                result[f'prop_depth_{index}'] = self.renderer_depth(weights=w, ray_samples=s)
        result['normal_vis'] = .5 * (result['normal'] + 1)
        return result

    def get_loss_dict(self, outputs, batch, metrics_dict=None) -> Dict[str, torch.Tensor]:
        result = {'rgb_loss': rgb_loss(self, outputs, batch['image'].to(self.device))}
        if not self.training:
            return result
        c = self.config
        result['eikonal_loss'] = (outputs['eik_grad'].norm(p=2, dim=-1) - 1).square().mean() * c.eikonal_loss_mult
        if 'fg_mask' in batch and c.fg_mask_loss_mult > 0:
            result['fg_mask_loss'] = F.binary_cross_entropy(outputs['weights'].sum(1).clamp(.001, .999), batch['fg_mask'].float().to(self.device)) * c.fg_mask_loss_mult
        if 'normal' in batch and c.mono_normal_loss_mult > 0:
            result['normal_loss'] = monosdf_normal_loss(outputs['normal'], batch['normal'].to(self.device)) * c.mono_normal_loss_mult
        if 'depth' in batch and c.mono_depth_loss_mult > 0:
            target = batch['depth'].to(self.device)[..., None]
            result['depth_loss'] = self.depth_loss(outputs['depth'].reshape(1, 32, -1), (50 * target + .5).reshape(1, 32, -1),
                torch.ones_like(target).reshape(1, 32, -1).bool()) * c.mono_depth_loss_mult
        return result

    def get_metrics_dict(self, outputs, batch) -> Dict[str, torch.Tensor]:
        return {'psnr': self.psnr(outputs['rgb'], self.renderer_rgb.blend_background(batch['image'].to(self.device)))}

    def get_image_metrics_and_images(self, outputs: Dict[str, torch.Tensor], batch: Dict[str, torch.Tensor]) -> Tuple[Dict[str, float], Dict[str, torch.Tensor]]:
        metrics, images = image_report(self, outputs, batch)
        if 'depth' in batch:
            target = batch['depth'].to(self.device)
            scale, shift = normalized_depth_scale_and_shift(outputs['depth'][None, ..., 0], target[None], target[None] > 0)
            images['depth'] = colormaps.apply_depth_colormap(torch.cat((target[..., None], outputs['depth'] * scale + shift), 1))
        normal = (outputs['normal'] + 1) / 2
        images['normal'] = torch.cat(((batch['normal'].to(self.device) + 1) / 2, normal), 1) if 'normal' in batch else normal
        return metrics, images
