from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Literal, Tuple, Type
import numpy as np
import torch
from torch.nn import Parameter
from nerfstudio.cameras.camera_optimizers import CameraOptimizerConfig
from nerfstudio.cameras.rays import RayBundle
from nerfstudio.configs.config_utils import to_immutable_dict
from nerfstudio.engine.callbacks import TrainingCallback, TrainingCallbackAttributes, TrainingCallbackLocation
from nerfstudio.field_components.encodings import NeRFEncoding, TensorCPEncoding, TensorVMEncoding, TriplaneEncoding
from nerfstudio.field_components.field_heads import FieldHeadNames
from nerfstudio.fields.tensorf_field import TensoRFField
from nerfstudio.model_components.losses import scale_gradients_by_distance_squared, tv_loss
from nerfstudio.model_components.ray_samplers import PDFSampler, UniformSampler
from nerfstudio.model_components.scene_colliders import AABBBoxCollider
from nerfstudio.models.base_model import Model, ModelConfig
from nerfstudio.models._common import rgb_modules, rgb_loss, image_report
from nerfstudio.utils import colors, misc

@dataclass
class TensoRFModelConfig(ModelConfig):
    _target: Type = field(default_factory=lambda: TensoRFModel)
    init_resolution: int = 128
    final_resolution: int = 300
    upsampling_iters: Tuple[int, ...] = (2000, 3000, 4000, 5500, 7000)
    loss_coefficients: Dict[str, float] = to_immutable_dict(dict(rgb_loss=1., tv_reg_density=.001, tv_reg_color=.0001, l1_reg=.0005))
    num_samples: int = 50
    num_uniform_samples: int = 200
    num_den_components: int = 16
    num_color_components: int = 48
    appearance_dim: int = 27
    tensorf_encoding: Literal['triplane', 'vm', 'cp'] = 'vm'
    regularization: Literal['none', 'l1', 'tv'] = 'l1'
    camera_optimizer: CameraOptimizerConfig = field(default_factory=lambda: CameraOptimizerConfig(mode='SO3xR3'))
    use_gradient_scaling: bool = False
    background_color: Literal['random', 'last_sample', 'black', 'white'] = 'white'

class TensoRFModel(Model):
    config: TensoRFModelConfig

    def __init__(self, config: TensoRFModelConfig, **kwargs) -> None:
        for name in ('init_resolution', 'upsampling_iters', 'num_den_components', 'num_color_components', 'appearance_dim'):
            setattr(self, name, getattr(config, name))
        self.upsampling_steps = np.rint(np.exp(np.linspace(np.log(config.init_resolution), np.log(config.final_resolution), len(config.upsampling_iters) + 1))).astype(int).tolist()[1:]
        super().__init__(config=config, **kwargs)

    def _resize(self, resolution):
        for encoding in (self.field.density_encoding, self.field.color_encoding):
            encoding.upsample_grid(resolution)

    def get_training_callbacks(self, training_callback_attributes: TrainingCallbackAttributes) -> List[TrainingCallback]:
        def resize(step):
            attrs = training_callback_attributes
            assert attrs.optimizers is not None
            assert attrs.pipeline is not None
            self._resize(self.upsampling_steps[self.upsampling_iters.index(step)])
            manager = attrs.optimizers
            options = manager.config['encodings']
            manager.optimizers['encodings'] = options['optimizer'].setup(params=attrs.pipeline.get_param_groups()['encodings'])
            if options['scheduler']:
                manager.schedulers['encodings'] = options['scheduler'].setup().get_scheduler(optimizer=manager.optimizers['encodings'], lr_init=options['optimizer'].lr)
        return [TrainingCallback(where_to_run=[TrainingCallbackLocation.AFTER_TRAIN_ITERATION], iters=self.upsampling_iters, func=resize)]

    def update_to_step(self, step: int) -> None:
        if step >= self.upsampling_iters[0]:
            times = sorted([*self.upsampling_iters, step + 1])
            self._resize(self.upsampling_steps[times.index(step + 1) - 1])

    def populate_modules(self):
        super().populate_modules()
        c = self.config
        encodings = dict(vm=TensorVMEncoding, cp=TensorCPEncoding, triplane=TriplaneEncoding)
        if c.tensorf_encoding not in encodings:
            raise ValueError(f'Encoding {c.tensorf_encoding} not supported')
        encoding = encodings[c.tensorf_encoding]
        self.field = TensoRFField(self.scene_box.aabb,
            density_encoding=encoding(resolution=self.init_resolution, num_components=self.num_den_components),
            color_encoding=encoding(resolution=self.init_resolution, num_components=self.num_color_components),
            feature_encoding=NeRFEncoding(in_dim=self.appearance_dim, num_frequencies=2, min_freq_exp=0, max_freq_exp=2),
            direction_encoding=NeRFEncoding(in_dim=3, num_frequencies=2, min_freq_exp=0, max_freq_exp=2),
            appearance_dim=self.appearance_dim, head_mlp_num_layers=2, head_mlp_layer_width=128, use_sh=False)
        self.sampler_uniform = UniformSampler(num_samples=c.num_uniform_samples, single_jitter=True)
        self.sampler_pdf = PDFSampler(num_samples=c.num_samples, single_jitter=True, include_original=False)
        rgb_modules(self)
        if c.enable_collider:
            self.collider = AABBBoxCollider(scene_box=self.scene_box)
        if c.tensorf_encoding == 'cp' and c.regularization == 'tv':
            raise RuntimeError('TV reg not supported for CP decomposition')
        self.camera_optimizer = c.camera_optimizer.setup(num_cameras=self.num_train_data, device='cpu')

    def get_param_groups(self) -> Dict[str, List[Parameter]]:
        groups = {'fields': [p for module in (self.field.mlp_head, self.field.B, self.field.field_output_rgb) for p in module.parameters()],
                  'encodings': [p for module in (self.field.color_encoding, self.field.density_encoding) for p in module.parameters()]}
        self.camera_optimizer.get_param_groups(param_groups=groups)
        return groups

    def get_outputs(self, ray_bundle: RayBundle):
        if self.training:
            self.camera_optimizer.apply_to_raybundle(ray_bundle)
        coarse = self.sampler_uniform(ray_bundle)
        weights = coarse.get_weights(self.field.get_density(coarse))
        mask = ~(self.renderer_accumulation(weights) < .0001).reshape(-1)
        fine = self.sampler_pdf(ray_bundle, coarse, weights)
        values = self.field.forward(fine, mask=mask, bg_color=colors.WHITE.to(weights.device))
        if self.config.use_gradient_scaling:
            values = scale_gradients_by_distance_squared(values, fine)
        weights = fine.get_weights(values[FieldHeadNames.DENSITY])
        alpha = self.renderer_accumulation(weights)
        color = self.renderer_rgb(rgb=values[FieldHeadNames.RGB], weights=weights)
        return dict(rgb=torch.where(alpha < 0, colors.WHITE.to(color.device), color),
                    accumulation=alpha.clamp_min(0), depth=self.renderer_depth(weights, fine))

    def get_loss_dict(self, outputs, batch, metrics_dict=None) -> Dict[str, torch.Tensor]:
        result = {'rgb_loss': rgb_loss(self, outputs, batch['image'].to(outputs['rgb'].device))}
        mode = self.config.regularization
        if mode == 'l1':
            result['l1_reg'] = torch.cat([p.reshape(-1) for p in self.field.density_encoding.parameters()]).abs().mean()
        elif mode == 'tv':
            density, color = self.field.density_encoding.plane_coef, self.field.color_encoding.plane_coef
            assert isinstance(color, torch.Tensor) and isinstance(density, torch.Tensor), 'TV reg only supported for TensoRF encoding types with plane_coef attribute'
            result.update(tv_reg_density=tv_loss(density), tv_reg_color=tv_loss(color))
        elif mode != 'none':
            raise ValueError(f'Regularization {mode} not supported')
        self.camera_optimizer.get_loss_dict(result)
        return misc.scale_dict(result, self.config.loss_coefficients)

    def get_image_metrics_and_images(self, outputs: Dict[str, torch.Tensor], batch: Dict[str, torch.Tensor]) -> Tuple[Dict[str, float], Dict[str, torch.Tensor]]:
        assert self.config.collider_params is not None
        metrics, images = image_report(self, outputs, batch, self.config.collider_params)
        self.camera_optimizer.get_metrics_dict(metrics)
        return metrics, images
