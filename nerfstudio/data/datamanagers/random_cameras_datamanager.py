from __future__ import annotations
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Literal, Tuple, Type, Union
import torch
from torch import Tensor
from torch.nn import Parameter
from rich.progress import Console
from nerfstudio.cameras.cameras import Cameras
from nerfstudio.cameras.rays import RayBundle
from nerfstudio.configs.config_utils import to_immutable_dict
from nerfstudio.data.datamanagers.base_datamanager import DataManager, DataManagerConfig
from nerfstudio.data.datasets.base_dataset import InputDataset
from nerfstudio.data.scene_box import SceneBox
from nerfstudio.data.utils.dataloaders import RandIndicesEvalDataloader

CONSOLE = Console(width=120)


class TrivialDataset(InputDataset):
    def __init__(self, cameras: Cameras):
        self.cameras, self.size = cameras, cameras.size
        self.alpha_color, self.mask_filenames = None, None
        self.scene_box = SceneBox(torch.tensor([[-1.]*3, [1.]*3]))
        self.metadata = to_immutable_dict({})

    def __len__(self):
        return self.size

    def __getitem__(self, index: int) -> Dict:
        pixels = torch.ones(256, 256, 3)
        pixels[128:] = 0
        return dict(image=pixels, image_idx=index)


def random_train_pose(size: int, resolution: int, device: Union[torch.device, str], radius_mean: float = 1.0, radius_std: float = 0.1, central_rotation_range: Tuple[float, float] = (0, 360), vertical_rotation_range: Tuple[float, float] = (-90, 0), focal_range: Tuple[float, float] = (0.75, 1.35), jitter_std: float = 0.01, center: Tuple[float, float, float] = (0, 0, 0)) -> Tuple[Cameras, Tensor, Tensor]:
    vmin, vmax = vertical_rotation_range
    polar = (1 - 2*(torch.rand(size)*(vmax-vmin) + vmin+90)/180).acos()
    azimuth = torch.deg2rad(torch.rand(size)*(central_rotation_range[1]-central_rotation_range[0])+central_rotation_range[0])
    rz = torch.eye(3).repeat(size, 1, 1)
    rx = rz.clone()
    rz[:, 0, 0] = rz[:, 1, 1] = azimuth.cos()
    rz[:, 0, 1], rz[:, 1, 0] = -azimuth.sin(), azimuth.sin()
    rx[:, 1, 1] = rx[:, 2, 2] = polar.cos()
    rx[:, 1, 2], rx[:, 2, 1] = -polar.sin(), polar.sin()
    origins = torch.zeros(size, 3)
    noise = torch.randn(size, 3)
    origins[:, 2] = radius_mean + radius_std*noise[:, 2]
    rotation = rz @ rx
    translation = (rotation @ origins[..., None]) + torch.randn(size, 3, 1)*jitter_std + torch.tensor(center)[None, :, None]
    focal = (torch.rand(size)*(focal_range[1]-focal_range[0]) + focal_range[0])*resolution
    cameras = Cameras(camera_to_worlds=torch.cat((rotation, translation), -1), fx=focal, fy=focal, cx=resolution/2, cy=resolution/2).to(device)
    return cameras, torch.rad2deg(polar), torch.rad2deg(azimuth)


@dataclass
class RandomCamerasDataManagerConfig(DataManagerConfig):
    _target: Type = field(default_factory=lambda: RandomCamerasDataManager)
    train_resolution: int = 64
    eval_resolution: int = 64
    num_eval_angles: int = 256
    train_images_per_batch: int = 1
    eval_images_per_batch: int = 1
    radius_mean: float = 2.5
    radius_std: float = 0.1
    focal_range: Tuple[float, float] = (0.7, 1.35)
    vertical_rotation_range: Tuple[float, float] = (-90, 0)
    jitter_std: float = 0.05
    center: Tuple[float, float, float] = (0, 0, 0)
    horizontal_rotation_warmup: int = 0


class RandomCamerasDataManager(DataManager):
    def __init__(self, config: RandomCamerasDataManagerConfig, device: Union[torch.device, str] = 'cpu', test_mode: Literal['test', 'val', 'inference'] = 'val', world_size: int = 1, local_rank: int = 0, **kwargs):
        self.config, self.device = config, device
        self.world_size, self.local_rank = world_size, local_rank
        self.sampler, self.test_mode = None, test_mode
        self.test_split = 'test' if test_mode in ('test', 'inference') else 'val'
        if config.data is not None:
            CONSOLE.print('[red] --data should not be used with the RandomCamerasDataManager[/red]')
            sys.exit(1)
        cameras, _, _ = self._poses(config.num_eval_angles, config.eval_resolution, (-180, 180))
        self.train_dataset, self.eval_dataset = TrivialDataset(cameras), TrivialDataset(cameras)
        self.eval_dataloader = RandIndicesEvalDataloader(self.eval_dataset, device=device, num_workers=world_size*4)
        super().__init__()

    def _poses(self, count, resolution, central=(0, 360)):
        cfg = self.config
        return random_train_pose(count, resolution, self.device, radius_mean=cfg.radius_mean, radius_std=cfg.radius_std, central_rotation_range=central, vertical_rotation_range=cfg.vertical_rotation_range, focal_range=cfg.focal_range, jitter_std=cfg.jitter_std, center=cfg.center)

    def next_train(self, step: int) -> Tuple[RayBundle, Dict]:
        self.train_count += 1
        span = min(step/max(1, self.config.horizontal_rotation_warmup), 1)*180
        camera, vertical, central = self._poses(self.config.train_images_per_batch, self.config.train_resolution, (-span, span))
        rays = camera.generate_rays(torch.arange(self.config.train_images_per_batch)).flatten()
        return rays, dict(vertical=vertical, central=central, initialization=True)

    def next_eval(self, step: int) -> Tuple[RayBundle, Dict]:
        self.eval_count += 1
        camera, vertical, central = self._poses(self.config.eval_images_per_batch, self.config.eval_resolution)
        rays = camera.generate_rays(torch.arange(self.config.train_images_per_batch)[:, None]).flatten()
        return rays, dict(vertical=vertical, central=central)

    def next_eval_image(self, step: int) -> Tuple[Cameras, Dict]:
        for camera, data in self.eval_dataloader:
            assert camera.shape[0] == 1
            return camera, data
        raise ValueError('No more eval images')

    def get_train_rays_per_batch(self) -> int:
        return self.config.train_resolution**2

    def get_eval_rays_per_batch(self) -> int:
        return self.config.eval_resolution**2

    def get_param_groups(self) -> Dict[str, List[Parameter]]:
        return {}
