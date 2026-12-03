from __future__ import annotations
from abc import abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Type, Union
import torch
from torch import nn
from torch.nn import Parameter
from nerfstudio.cameras.cameras import Cameras
from nerfstudio.cameras.rays import RayBundle
from nerfstudio.configs.base_config import InstantiateConfig
from nerfstudio.configs.config_utils import to_immutable_dict
from nerfstudio.data.scene_box import OrientedBox, SceneBox
from nerfstudio.engine.callbacks import TrainingCallback, TrainingCallbackAttributes
from nerfstudio.model_components.scene_colliders import NearFarCollider

@dataclass
class ModelConfig(InstantiateConfig):
    _target: Type = field(default_factory=lambda: Model)
    enable_collider: bool = True
    collider_params: Optional[Dict[str, float]] = to_immutable_dict(dict(near_plane=2.0, far_plane=6.0))
    loss_coefficients: Dict[str, float] = to_immutable_dict(dict(rgb_loss_coarse=1.0, rgb_loss_fine=1.0))
    eval_num_rays_per_chunk: int = 4096
    prompt: Optional[str] = None

class Model(nn.Module):
    config: ModelConfig

    def __init__(self, config: ModelConfig, scene_box: SceneBox, num_train_data: int, **kwargs) -> None:
        nn.Module.__init__(self)
        self.config, self.scene_box, self.num_train_data = config, scene_box, num_train_data
        self.kwargs = kwargs
        self.render_aabb = self.collider = None
        self.populate_modules()
        self.callbacks = None
        self.device_indicator_param = Parameter(torch.empty(0))

    @property
    def device(self):
        return self.device_indicator_param.device

    def populate_modules(self):
        if self.config.enable_collider:
            planes = self.config.collider_params
            assert planes is not None
            self.collider = NearFarCollider(near_plane=planes['near_plane'], far_plane=planes['far_plane'])

    def get_training_callbacks(self, training_callback_attributes: TrainingCallbackAttributes) -> List[TrainingCallback]:
        return []

    @abstractmethod
    def get_param_groups(self) -> Dict[str, List[Parameter]]:
        pass

    @abstractmethod
    def get_outputs(self, ray_bundle: Union[RayBundle, Cameras]) -> Dict[str, Union[torch.Tensor, List]]:
        pass

    def forward(self, ray_bundle: Union[RayBundle, Cameras]) -> Dict[str, Union[torch.Tensor, List]]:
        return self.get_outputs(ray_bundle if self.collider is None else self.collider(ray_bundle))

    def get_metrics_dict(self, outputs, batch) -> Dict[str, torch.Tensor]:
        return {}

    @abstractmethod
    def get_loss_dict(self, outputs, batch, metrics_dict=None) -> Dict[str, torch.Tensor]:
        pass

    @torch.no_grad()
    def get_outputs_for_camera(self, camera: Cameras, obb_box: Optional[OrientedBox] = None) -> Dict[str, torch.Tensor]:
        rays = camera.generate_rays(camera_indices=0, keep_shape=True, obb_box=obb_box)
        return self.get_outputs_for_camera_ray_bundle(rays)

    @torch.no_grad()
    def get_outputs_for_camera_ray_bundle(self, camera_ray_bundle: RayBundle) -> Dict[str, torch.Tensor]:
        chunks = {}
        stride = self.config.eval_num_rays_per_chunk
        h, w = camera_ray_bundle.origins.shape[:2]
        for start in range(0, len(camera_ray_bundle), stride):
            rays = camera_ray_bundle.get_row_major_sliced_ray_bundle(start, start + stride).to(self.device)
            for name, result in self.forward(ray_bundle=rays).items():
                if torch.is_tensor(result):
                    chunks.setdefault(name, []).append(result.to(camera_ray_bundle.directions.device))
        return {name: torch.cat(parts, 0).view(h, w, -1) for name, parts in chunks.items()}

    def get_rgba_image(self, outputs: Dict[str, torch.Tensor], output_name: str = 'rgb') -> torch.Tensor:
        alpha_key = output_name.replace('rgb', 'accumulation')
        if alpha_key not in outputs:
            raise NotImplementedError(f'get_rgba_image is not implemented for model {self.__class__.__name__}')
        color = outputs[output_name]
        alpha = torch.ones_like(color[..., :1])
        if self.renderer_rgb.background_color == 'random':
            alpha = outputs[alpha_key]
            if alpha.ndim < color.ndim:
                alpha = alpha.unsqueeze(-1)
            color = color / alpha.clamp_min(1e-10)
        return torch.cat([color, alpha], -1)

    @abstractmethod
    def get_image_metrics_and_images(self, outputs: Dict[str, torch.Tensor], batch: Dict[str, torch.Tensor]) -> Tuple[Dict[str, float], Dict[str, torch.Tensor]]:
        pass

    def load_model(self, loaded_state: Dict[str, Any]) -> None:
        self.load_state_dict(dict((name.replace('module.', ''), tensor) for name, tensor in loaded_state['model'].items()))

    def update_to_step(self, step: int) -> None:
        pass
