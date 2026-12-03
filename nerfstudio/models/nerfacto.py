from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Literal, Tuple, Type
import numpy as np
import torch
from torch.nn import Parameter
from nerfstudio.cameras.camera_optimizers import CameraOptimizer, CameraOptimizerConfig
from nerfstudio.cameras.rays import RayBundle, RaySamples
from nerfstudio.engine.callbacks import TrainingCallback, TrainingCallbackAttributes, TrainingCallbackLocation
from nerfstudio.field_components.field_heads import FieldHeadNames
from nerfstudio.field_components.spatial_distortions import SceneContraction
from nerfstudio.fields.density_fields import HashMLPDensityField
from nerfstudio.fields.nerfacto_field import NerfactoField
from nerfstudio.model_components.losses import distortion_loss, interlevel_loss, orientation_loss, pred_normal_loss, scale_gradients_by_distance_squared
from nerfstudio.model_components.ray_samplers import ProposalNetworkSampler, UniformSampler
from nerfstudio.model_components.renderers import DepthRenderer, NormalsRenderer
from nerfstudio.model_components.scene_colliders import NearFarCollider
from nerfstudio.model_components.shaders import NormalsShader
from nerfstudio.models.base_model import Model, ModelConfig
from nerfstudio.models._common import rgb_modules, rgb_loss, image_report
from nerfstudio.utils import colormaps

@dataclass
class NerfactoModelConfig(ModelConfig):
    _target: Type = field(default_factory=lambda: NerfactoModel)
    near_plane: float = .05
    far_plane: float = 1000.
    background_color: Literal['random', 'last_sample', 'black', 'white'] = 'last_sample'
    hidden_dim: int = 64
    hidden_dim_color: int = 64
    hidden_dim_transient: int = 64
    num_levels: int = 16
    base_res: int = 16
    max_res: int = 2048
    log2_hashmap_size: int = 19
    features_per_level: int = 2
    num_proposal_samples_per_ray: Tuple[int, ...] = (256, 96)
    num_nerf_samples_per_ray: int = 48
    proposal_update_every: int = 5
    proposal_warmup: int = 5000
    num_proposal_iterations: int = 2
    use_same_proposal_network: bool = False
    proposal_net_args_list: List[Dict] = field(default_factory=lambda: [dict(hidden_dim=16, log2_hashmap_size=17, num_levels=5, max_res=r, use_linear=False) for r in (128, 256)])
    proposal_initial_sampler: Literal['piecewise', 'uniform'] = 'piecewise'
    interlevel_loss_mult: float = 1.
    distortion_loss_mult: float = .002
    orientation_loss_mult: float = .0001
    pred_normal_loss_mult: float = .001
    use_proposal_weight_anneal: bool = True
    use_appearance_embedding: bool = True
    use_average_appearance_embedding: bool = True
    proposal_weights_anneal_slope: float = 10.
    proposal_weights_anneal_max_num_iters: int = 1000
    use_single_jitter: bool = True
    predict_normals: bool = False
    disable_scene_contraction: bool = False
    use_gradient_scaling: bool = False
    implementation: Literal['tcnn', 'torch'] = 'tcnn'
    appearance_embed_dim: int = 32
    average_init_density: float = 1.
    camera_optimizer: CameraOptimizerConfig = field(default_factory=lambda: CameraOptimizerConfig(mode='SO3xR3'))

class NerfactoModel(Model):
    config: NerfactoModelConfig

    def populate_modules(self):
        super().populate_modules()
        c = self.config
        contraction = None if c.disable_scene_contraction else SceneContraction(order=float('inf'))
        options = {key: getattr(c, key) for key in ('hidden_dim', 'num_levels', 'max_res', 'base_res', 'features_per_level', 'log2_hashmap_size', 'hidden_dim_color', 'hidden_dim_transient', 'use_average_appearance_embedding', 'average_init_density', 'implementation')}
        self.field = NerfactoField(self.scene_box.aabb, **options, spatial_distortion=contraction,
                                  num_images=self.num_train_data, use_pred_normals=c.predict_normals,
                                  appearance_embedding_dim=c.appearance_embed_dim if c.use_appearance_embedding else 0)
        self.camera_optimizer = c.camera_optimizer.setup(num_cameras=self.num_train_data, device='cpu')
        self.proposal_networks = torch.nn.ModuleList()
        self.density_fns = []
        if c.use_same_proposal_network:
            assert len(c.proposal_net_args_list) == 1, 'Only one proposal network is allowed.'
        for index in range(1 if c.use_same_proposal_network else c.num_proposal_iterations):
            options = c.proposal_net_args_list[min(index, len(c.proposal_net_args_list) - 1)]
            self.proposal_networks.append(HashMLPDensityField(self.scene_box.aabb, **options,
                spatial_distortion=contraction, average_init_density=c.average_init_density, implementation=c.implementation))
        self.density_fns = [self.proposal_networks[0 if c.use_same_proposal_network else i].density_fn for i in range(c.num_proposal_iterations)]
        self.proposal_sampler = ProposalNetworkSampler(
            num_nerf_samples_per_ray=c.num_nerf_samples_per_ray,
            num_proposal_samples_per_ray=c.num_proposal_samples_per_ray,
            num_proposal_network_iterations=c.num_proposal_iterations, single_jitter=c.use_single_jitter,
            update_sched=lambda step: np.clip(np.interp(step, [0, c.proposal_warmup], [0, c.proposal_update_every]), 1, c.proposal_update_every),
            initial_sampler=UniformSampler(single_jitter=c.use_single_jitter) if c.proposal_initial_sampler == 'uniform' else None)
        self.collider = NearFarCollider(near_plane=c.near_plane, far_plane=c.far_plane)
        rgb_modules(self)
        self.renderer_expected_depth = DepthRenderer(method='expected')
        self.renderer_normals = NormalsRenderer()
        self.normals_shader = NormalsShader()
        self.step = 0

    def get_param_groups(self) -> Dict[str, List[Parameter]]:
        groups = {name: list(module.parameters()) for name, module in [('proposal_networks', self.proposal_networks), ('fields', self.field)]}
        self.camera_optimizer.get_param_groups(param_groups=groups)
        return groups

    def get_training_callbacks(self, training_callback_attributes: TrainingCallbackAttributes) -> List[TrainingCallback]:
        if not self.config.use_proposal_weight_anneal:
            return []
        def anneal(step):
            self.step = step
            fraction = np.clip(step / self.config.proposal_weights_anneal_max_num_iters, 0, 1)
            slope = self.config.proposal_weights_anneal_slope
            self.proposal_sampler.set_anneal(fraction * slope / (1 + fraction * (slope - 1)))
        return [TrainingCallback(where_to_run=[where], update_every_num_iters=1, func=callback)
                for where, callback in [(TrainingCallbackLocation.BEFORE_TRAIN_ITERATION, anneal),
                                        (TrainingCallbackLocation.AFTER_TRAIN_ITERATION, self.proposal_sampler.step_cb)]]

    def get_outputs(self, ray_bundle: RayBundle):
        if self.training:
            self.camera_optimizer.apply_to_raybundle(ray_bundle)
        samples, weights_all, samples_all = self.proposal_sampler(ray_bundle, density_fns=self.density_fns)
        values = self.field.forward(samples, compute_normals=self.config.predict_normals)
        if self.config.use_gradient_scaling:
            values = scale_gradients_by_distance_squared(values, samples)
        weights = samples.get_weights(values[FieldHeadNames.DENSITY])
        weights_all.append(weights)
        samples_all.append(samples)
        with torch.no_grad():
            median = self.renderer_depth(weights=weights, ray_samples=samples)
        result = dict(rgb=self.renderer_rgb(rgb=values[FieldHeadNames.RGB], weights=weights),
                      accumulation=self.renderer_accumulation(weights=weights), depth=median,
                      expected_depth=self.renderer_expected_depth(weights=weights, ray_samples=samples))
        if self.config.predict_normals:
            for key, head in [('normals', FieldHeadNames.NORMALS), ('pred_normals', FieldHeadNames.PRED_NORMALS)]:
                result[key] = self.normals_shader(self.renderer_normals(values[head], weights=weights))
        if self.training:
            result.update(weights_list=weights_all, ray_samples_list=samples_all)
            if self.config.predict_normals:
                result['rendered_orientation_loss'] = orientation_loss(weights.detach(), values[FieldHeadNames.NORMALS], ray_bundle.directions)
                result['rendered_pred_normal_loss'] = pred_normal_loss(weights.detach(), values[FieldHeadNames.NORMALS].detach(), values[FieldHeadNames.PRED_NORMALS])
        for i in range(self.config.num_proposal_iterations):
            result[f'prop_depth_{i}'] = self.renderer_depth(weights=weights_all[i], ray_samples=samples_all[i])
        return result

    def get_metrics_dict(self, outputs, batch):
        result = {'psnr': self.psnr(outputs['rgb'], self.renderer_rgb.blend_background(batch['image'].to(self.device)))}
        if self.training:
            result['distortion'] = distortion_loss(outputs['weights_list'], outputs['ray_samples_list'])
        self.camera_optimizer.get_metrics_dict(result)
        return result

    def get_loss_dict(self, outputs, batch, metrics_dict=None):
        result = {'rgb_loss': rgb_loss(self, outputs, batch['image'].to(self.device))}
        if self.training:
            result['interlevel_loss'] = interlevel_loss(outputs['weights_list'], outputs['ray_samples_list']) * self.config.interlevel_loss_mult
            assert metrics_dict is not None and 'distortion' in metrics_dict
            result['distortion_loss'] = metrics_dict['distortion'] * self.config.distortion_loss_mult
            if self.config.predict_normals:
                for name in ('orientation', 'pred_normal'):
                    result[name + '_loss'] = outputs['rendered_' + name + '_loss'].mean() * getattr(self.config, name + '_loss_mult')
            self.camera_optimizer.get_loss_dict(result)
        return result

    def get_image_metrics_and_images(self, outputs: Dict[str, torch.Tensor], batch: Dict[str, torch.Tensor]) -> Tuple[Dict[str, float], Dict[str, torch.Tensor]]:
        metrics, images = image_report(self, outputs, batch)
        for i in range(self.config.num_proposal_iterations):
            key = f'prop_depth_{i}'
            images[key] = colormaps.apply_depth_colormap(outputs[key], accumulation=outputs['accumulation'])
        return metrics, images
