from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Type
import imageio
import numpy as np
import torch
from nerfstudio.cameras.cameras import Cameras, CameraType
from nerfstudio.data.dataparsers.base_dataparser import DataParser, DataParserConfig, DataparserOutputs
from nerfstudio.data.scene_box import SceneBox
from nerfstudio.utils.colors import get_color
from nerfstudio.utils.io import load_from_json


@dataclass
class BlenderDataParserConfig(DataParserConfig):
    _target: Type = field(default_factory=lambda: Blender)
    data: Path = Path('data/blender/lego')
    scale_factor: float = 1.0
    alpha_color: Optional[str] = 'white'
    ply_path: Optional[Path] = None


@dataclass
class Blender(DataParser):
    config: BlenderDataParserConfig
    def __init__(self, config: BlenderDataParserConfig):
        super().__init__(config)
        self.data, self.scale_factor, self.alpha_color = config.data, config.scale_factor, config.alpha_color
        self.alpha_color_tensor = None if self.alpha_color is None else get_color(self.alpha_color)

    def _generate_dataparser_outputs(self, split='train'):
        meta = load_from_json(self.data / f'transforms_{split}.json')
        paths = [self.data / (f['file_path'].replace('./', '') + '.png') for f in meta['frames']]
        c2w = torch.tensor(np.asarray([f['transform_matrix'] for f in meta['frames']], dtype=np.float32))[:, :3]
        c2w[:, :, 3] *= self.scale_factor
        reader = imageio.imread if self.includes_time else imageio.v2.imread
        h, w = reader(paths[0]).shape[:2]
        focal = w / (2 * np.tan(float(meta['camera_angle_x']) / 2))
        times = torch.tensor([f['time'] for f in meta['frames']], dtype=torch.float32) if self.includes_time else None
        camera = Cameras(camera_to_worlds=c2w, fx=focal, fy=focal, cx=w/2, cy=h/2, camera_type=CameraType.PERSPECTIVE, times=times)
        metadata = self._load_3D_points(self.data / self.config.ply_path) if getattr(self.config, 'ply_path', None) is not None else {}
        return DataparserOutputs(paths, camera, alpha_color=self.alpha_color_tensor, scene_box=SceneBox(torch.tensor([[-1.5]*3, [1.5]*3])), dataparser_scale=self.scale_factor, metadata=metadata)

    def _load_3D_points(self, ply_file_path: Path):
        import open3d as o3d
        cloud = o3d.io.read_point_cloud(str(ply_file_path))
        return dict(points3D_xyz=torch.from_numpy(np.asarray(cloud.points, dtype=np.float32) * self.config.scale_factor), points3D_rgb=torch.from_numpy((np.asarray(cloud.colors) * 255).astype(np.uint8)))
