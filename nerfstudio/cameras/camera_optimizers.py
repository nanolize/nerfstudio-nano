from __future__ import annotations
from dataclasses import dataclass, field
from typing import Literal, Optional, Type, Union
import warnings
import numpy
import torch
from torch import Tensor, nn
import tyro
from jaxtyping import Float, Int
from typing_extensions import assert_never
from nerfstudio.configs.base_config import InstantiateConfig
from nerfstudio.engine.optimizers import OptimizerConfig
from nerfstudio.engine.schedulers import SchedulerConfig
from nerfstudio.cameras.cameras import Cameras
from nerfstudio.cameras.rays import RayBundle
from nerfstudio.cameras.lie_groups import exp_map_SE3, exp_map_SO3xR3


@dataclass
class CameraOptimizerConfig(InstantiateConfig):
    _target: Type = field(default_factory=lambda: CameraOptimizer)
    mode: Literal['off','SO3xR3','SE3'] = 'off'
    trans_l2_penalty: float = 1e-2
    rot_l2_penalty: float = 1e-3
    optimizer: tyro.conf.Suppress[Optional[OptimizerConfig]] = None
    scheduler: tyro.conf.Suppress[Optional[SchedulerConfig]] = None

    def __post_init__(self):
        from nerfstudio.utils.rich_utils import CONSOLE
        for name in ('optimizer','scheduler'):
            if getattr(self,name) is not None:
                CONSOLE.print(f"\n{name} is no longer specified in the CameraOptimizerConfig, it is now defined with the rest of the param groups inside the config file under the name 'camera_opt'\n",style='bold yellow')
                warnings.warn('above message coming from',FutureWarning,stacklevel=3)


class CameraOptimizer(nn.Module):
    config: CameraOptimizerConfig

    def __init__(self, config: CameraOptimizerConfig, num_cameras: int, device: Union[torch.device,str], non_trainable_camera_indices: Optional[Int[Tensor,'num_non_trainable_cameras']]=None, **kwargs) -> None:
        super().__init__()
        self.config, self.num_cameras, self.device = config,num_cameras,device
        self.non_trainable_camera_indices = non_trainable_camera_indices
        if config.mode in ('SO3xR3','SE3'):
            self.pose_adjustment = nn.Parameter(torch.zeros(num_cameras,6,device=device))
        elif config.mode != 'off':
            assert_never(config.mode)

    def forward(self, indices: Int[Tensor, 'camera_indices']) -> Float[Tensor, 'camera_indices 3 4']:
        if self.config.mode == 'off':
            return torch.eye(4,device=self.device)[:3].unsqueeze(0).repeat(len(indices),1,1)
        if self.config.mode == 'SE3':
            correction = exp_map_SE3(self.pose_adjustment[indices])
        elif self.config.mode == 'SO3xR3':
            correction = exp_map_SO3xR3(self.pose_adjustment[indices])
        else:
            assert_never(self.config.mode)
        if self.non_trainable_camera_indices is not None:
            self.non_trainable_camera_indices = self.non_trainable_camera_indices.to(self.pose_adjustment.device)
            correction[self.non_trainable_camera_indices] = torch.eye(4,device=self.pose_adjustment.device)[:3]
        return correction

    def apply_to_raybundle(self, raybundle: RayBundle) -> None:
        if self.config.mode == 'off':
            return
        correction = self(raybundle.camera_indices.squeeze())
        raybundle.origins = raybundle.origins + correction[...,3]
        raybundle.directions = (correction[...,:3] @ raybundle.directions[...,None]).squeeze()

    def apply_to_camera(self, camera: Cameras) -> torch.Tensor:
        original = camera.camera_to_worlds
        if self.config.mode == 'off' or camera.metadata is None or 'cam_idx' not in camera.metadata:
            return original
        correction = self(torch.tensor([camera.metadata['cam_idx']],dtype=torch.long)).to(camera.device)
        return torch.cat((correction[...,:3] @ original[...,:3],original[...,3:] + correction[...,3:]),-1)

    def get_loss_dict(self, loss_dict: dict) -> None:
        if self.config.mode != 'off':
            translation, rotation = self.pose_adjustment.split(3,-1)
            loss_dict['camera_opt_regularizer'] = self.config.trans_l2_penalty*translation.norm(dim=-1).mean() + self.config.rot_l2_penalty*rotation.norm(dim=-1).mean()

    def get_correction_matrices(self):
        return self(torch.arange(self.num_cameras,dtype=torch.long))

    def get_metrics_dict(self, metrics_dict: dict) -> None:
        if self.config.mode == 'off':
            return
        translation, rotation = self.pose_adjustment.detach().split(3,-1)
        for name,values in (('translation',translation.norm(dim=-1)),('rotation',rotation.norm(dim=-1))):
            for statistic in ('max','mean'):
                value = getattr(values,statistic)()
                metrics_dict[f'camera_opt_{name}_{statistic}'] = numpy.rad2deg(value.cpu()) if name == 'rotation' else value

    def get_param_groups(self, param_groups: dict) -> None:
        parameters = list(self.parameters())
        if self.config.mode == 'off':
            assert not parameters
        else:
            assert parameters
            param_groups['camera_opt'] = parameters
