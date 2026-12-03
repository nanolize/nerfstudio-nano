from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional, Tuple, Type, Union
import nerfacc
import torch
from torch.nn import Parameter
from nerfstudio.cameras.rays import RayBundle
from nerfstudio.engine.callbacks import TrainingCallback, TrainingCallbackAttributes, TrainingCallbackLocation
from nerfstudio.field_components.field_heads import FieldHeadNames
from nerfstudio.field_components.spatial_distortions import SceneContraction
from nerfstudio.fields.nerfacto_field import NerfactoField
from nerfstudio.model_components.losses import scale_gradients_by_distance_squared
from nerfstudio.model_components.ray_samplers import VolumetricSampler
from nerfstudio.models.base_model import Model, ModelConfig
from nerfstudio.models._common import rgb_modules, rgb_loss, image_report

@dataclass
class InstantNGPModelConfig(ModelConfig):
    _target: Type = field(default_factory=lambda: NGPModel)
    enable_collider: bool = False
    collider_params: Optional[Dict[str, float]] = None
    grid_resolution: Union[int, List[int]] = 128
    grid_levels: int = 4
    max_res: int = 2048
    log2_hashmap_size: int = 19
    alpha_thre: float = .01
    cone_angle: float = .004
    render_step_size: Optional[float] = None
    near_plane: float = .05
    far_plane: float = 1e3
    use_gradient_scaling: bool = False
    use_appearance_embedding: bool = False
    background_color: Literal['random', 'black', 'white'] = 'random'
    disable_scene_contraction: bool = False

class NGPModel(Model):
    config: InstantNGPModelConfig
    field: NerfactoField

    def __init__(self, config: InstantNGPModelConfig, **kwargs) -> None:
        super().__init__(config=config, **kwargs)

    def populate_modules(self):
        super().populate_modules()
        c = self.config
        self.field = NerfactoField(aabb=self.scene_box.aabb, appearance_embedding_dim=0 if c.use_appearance_embedding else 32,
            num_images=self.num_train_data, log2_hashmap_size=c.log2_hashmap_size, max_res=c.max_res,
            spatial_distortion=None if c.disable_scene_contraction else SceneContraction(order=float('inf')))
        self.scene_aabb = Parameter(self.scene_box.aabb.reshape(-1), requires_grad=False)
        if c.render_step_size is None:
            c.render_step_size = torch.linalg.vector_norm(self.scene_aabb[3:] - self.scene_aabb[:3]).item() / 1000
        self.occupancy_grid = nerfacc.OccGridEstimator(roi_aabb=self.scene_aabb, resolution=c.grid_resolution, levels=c.grid_levels)
        self.sampler = VolumetricSampler(occupancy_grid=self.occupancy_grid, density_fn=self.field.density_fn)
        rgb_modules(self, depth='expected')

    def get_training_callbacks(self, training_callback_attributes: TrainingCallbackAttributes) -> List[TrainingCallback]:
        def refresh(step):
            self.occupancy_grid.update_every_n_steps(step=step, occ_eval_fn=lambda x: self.field.density_fn(x) * self.config.render_step_size)
        return [TrainingCallback(where_to_run=[TrainingCallbackLocation.BEFORE_TRAIN_ITERATION], update_every_num_iters=1, func=refresh)]

    def get_param_groups(self) -> Dict[str, List[Parameter]]:
        if self.field is None:
            raise ValueError('populate_fields() must be called before get_param_groups')
        return {'fields': list(self.field.parameters())}

    def get_outputs(self, ray_bundle: RayBundle):
        assert self.field is not None
        n = len(ray_bundle)
        c = self.config
        with torch.no_grad():
            samples, indices = self.sampler(ray_bundle=ray_bundle, near_plane=c.near_plane, far_plane=c.far_plane,
                render_step_size=c.render_step_size, alpha_thre=c.alpha_thre, cone_angle=c.cone_angle)
        values = self.field(samples)
        if c.use_gradient_scaling:
            values = scale_gradients_by_distance_squared(values, samples)
        packed = nerfacc.pack_info(indices, n)
        weights = nerfacc.render_weight_from_density(t_starts=samples.frustums.starts[..., 0],
            t_ends=samples.frustums.ends[..., 0], sigmas=values[FieldHeadNames.DENSITY][..., 0], packed_info=packed)[0].unsqueeze(-1)
        args = dict(weights=weights, ray_indices=indices, num_rays=n)
        return dict(rgb=self.renderer_rgb(rgb=values[FieldHeadNames.RGB], **args),
                    accumulation=self.renderer_accumulation(**args), depth=self.renderer_depth(ray_samples=samples, **args),
                    num_samples_per_ray=packed[:, 1])

    def get_metrics_dict(self, outputs, batch):
        target = self.renderer_rgb.blend_background(batch['image'].to(self.device))
        return dict(psnr=self.psnr(outputs['rgb'], target), num_samples_per_batch=outputs['num_samples_per_ray'].sum())

    def get_loss_dict(self, outputs, batch, metrics_dict=None):
        return {'rgb_loss': rgb_loss(self, outputs, batch['image'].to(self.device))}

    def get_image_metrics_and_images(self, outputs: Dict[str, torch.Tensor], batch: Dict[str, torch.Tensor]) -> Tuple[Dict[str, float], Dict[str, torch.Tensor]]:
        return image_report(self, outputs, batch)
