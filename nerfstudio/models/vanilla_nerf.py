from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Tuple, Type
import torch
from torch.nn import Parameter
from nerfstudio.cameras.rays import RayBundle
from nerfstudio.configs.config_utils import to_immutable_dict
from nerfstudio.field_components.encodings import NeRFEncoding
from nerfstudio.field_components.field_heads import FieldHeadNames
from nerfstudio.field_components.temporal_distortions import TemporalDistortionKind
from nerfstudio.fields.vanilla_nerf_field import NeRFField
from nerfstudio.model_components.losses import scale_gradients_by_distance_squared
from nerfstudio.model_components.ray_samplers import PDFSampler, UniformSampler
from nerfstudio.models.base_model import Model, ModelConfig
from nerfstudio.models._common import rgb_modules, rgb_loss, nchw
from nerfstudio.utils import colormaps, misc

@dataclass
class VanillaModelConfig(ModelConfig):
    _target: Type = field(default_factory=lambda: NeRFModel)
    num_coarse_samples: int = 64
    num_importance_samples: int = 128
    enable_temporal_distortion: bool = False
    temporal_distortion_params: Dict[str, Any] = to_immutable_dict(dict(kind=TemporalDistortionKind.DNERF))
    use_gradient_scaling: bool = False
    background_color: Literal['random', 'last_sample', 'black', 'white'] = 'white'

class NeRFModel(Model):
    config: VanillaModelConfig
    integrated = False

    def __init__(self, config: VanillaModelConfig, **kwargs) -> None:
        self.field_coarse = self.field_fine = self.temporal_distortion = None
        super().__init__(config=config, **kwargs)

    def populate_modules(self):
        Model.populate_modules(self)
        count, maximum = (16, 16.) if self.integrated else (10, 8.)
        position = NeRFEncoding(in_dim=3, num_frequencies=count, min_freq_exp=0., max_freq_exp=maximum, include_input=True)
        direction = NeRFEncoding(in_dim=3, num_frequencies=4, min_freq_exp=0., max_freq_exp=4., include_input=True)
        if self.integrated:
            self.field = NeRFField(position_encoding=position, direction_encoding=direction, use_integrated_encoding=True)
        else:
            self.field_coarse = NeRFField(position_encoding=position, direction_encoding=direction)
            self.field_fine = NeRFField(position_encoding=position, direction_encoding=direction)
        self.sampler_uniform = UniformSampler(num_samples=self.config.num_coarse_samples)
        self.sampler_pdf = PDFSampler(num_samples=self.config.num_importance_samples, include_original=not self.integrated)
        rgb_modules(self)
        if not self.integrated and getattr(self.config, 'enable_temporal_distortion', False):
            parameters = self.config.temporal_distortion_params
            self.temporal_distortion = parameters.pop('kind').to_temporal_distortion(parameters)

    def _fields(self, caller):
        fields = (self.field, self.field) if self.integrated else (self.field_coarse, self.field_fine)
        if any(f is None for f in fields):
            raise ValueError(f'populate_fields() must be called before {caller}')
        return fields

    def get_param_groups(self) -> Dict[str, List[Parameter]]:
        coarse, fine = self._fields('get_param_groups')
        groups = {'fields': list(coarse.parameters())}
        if not self.integrated:
            groups['fields'] += list(fine.parameters())
        if self.temporal_distortion is not None:
            groups['temporal_distortion'] = list(self.temporal_distortion.parameters())
        return groups

    def get_outputs(self, ray_bundle: RayBundle):
        networks = self._fields('get_outputs')
        samples = self.sampler_uniform(ray_bundle)
        result = {}
        for stage, network in zip(('coarse', 'fine'), networks):
            if stage == 'fine':
                samples = self.sampler_pdf(ray_bundle, samples, weights)
            if self.temporal_distortion is not None:
                offset = None if samples.times is None else self.temporal_distortion(samples.frustums.get_positions(), samples.times)
                samples.frustums.set_offsets(offset)
            values = network.forward(samples)
            if self.config.use_gradient_scaling:
                values = scale_gradients_by_distance_squared(values, samples)
            weights = samples.get_weights(values[FieldHeadNames.DENSITY])
            result.update({f'rgb_{stage}': self.renderer_rgb(rgb=values[FieldHeadNames.RGB], weights=weights),
                           f'accumulation_{stage}': self.renderer_accumulation(weights),
                           f'depth_{stage}': self.renderer_depth(weights, samples)})
        return result

    def get_loss_dict(self, outputs, batch, metrics_dict=None) -> Dict[str, torch.Tensor]:
        image = batch['image'].to(self.device if self.integrated else outputs['rgb_coarse'].device)
        return misc.scale_dict({f'rgb_loss_{s}': rgb_loss(self, outputs, image, '_' + s) for s in ('coarse', 'fine')}, self.config.loss_coefficients)

    def get_image_metrics_and_images(self, outputs: Dict[str, torch.Tensor], batch: Dict[str, torch.Tensor]) -> Tuple[Dict[str, float], Dict[str, torch.Tensor]]:
        if self.integrated:
            assert self.config.collider_params is not None, 'mip-NeRF requires collider parameters to be set.'
        assert self.config.collider_params is not None
        target = self.renderer_rgb.blend_background(batch['image'].to(outputs['rgb_coarse'].device))
        stages = ('coarse', 'fine')
        images = {'img': torch.cat([target] + [outputs['rgb_' + s] for s in stages], 1),
                  'accumulation': torch.cat([colormaps.apply_colormap(outputs['accumulation_' + s]) for s in stages], 1),
                  'depth': torch.cat([colormaps.apply_depth_colormap(outputs['depth_' + s], accumulation=outputs['accumulation_' + s], **self.config.collider_params) for s in stages], 1)}
        a = nchw(target)
        b, c = [nchw(outputs['rgb_' + s]) for s in stages]
        if self.integrated:
            b, c = b.clamp(0, 1), c.clamp(0, 1)
        coarse_psnr = float(self.psnr(a, b))
        fine_psnr = float(self.psnr(a, c))
        similarity = self.ssim(a, c)
        perceptual = self.lpips(a, c)
        assert isinstance(similarity, torch.Tensor)
        return dict(psnr=fine_psnr, coarse_psnr=coarse_psnr, fine_psnr=fine_psnr,
                    fine_ssim=float(similarity), fine_lpips=float(perceptual)), images
