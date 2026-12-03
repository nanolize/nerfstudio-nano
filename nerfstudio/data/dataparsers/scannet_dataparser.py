from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Type

import cv2
import numpy as np
import torch

from nerfstudio.cameras import camera_utils
from nerfstudio.cameras.cameras import Cameras, CameraType
from nerfstudio.data.dataparsers.base_dataparser import DataParser, DataParserConfig, DataparserOutputs
from nerfstudio.data.dataparsers.phototourism_dataparser import _cube, _normalize_poses, _split_indices


@dataclass
class ScanNetDataParserConfig(DataParserConfig):
    _target: Type = field(default_factory=lambda: ScanNet)
    data: Path = Path("./nvsmask3d/data/scene_example")
    scale_factor: float = 1.0
    scene_scale: float = 1.0
    center_method: Literal["poses", "focus", "none"] = "poses"
    auto_scale_poses: bool = True
    train_split_fraction: float = 0.9
    depth_unit_scale_factor: float = 1e-3
    load_3D_points: bool = True
    point_cloud_color: bool = True
    ply_file_path: Path = Path("nvsmask3d/data/scene_example/scene_example.ply")


@dataclass
class ScanNet(DataParser):
    config: ScanNetDataParserConfig

    def _generate_dataparser_outputs(self, split="train"):
        folders = [sorted((self.config.data / name).iterdir(), key=lambda p: int(p.name.split(".")[0]))
                   for name in ("color", "depth", "pose")]
        height, width, _ = cv2.imread(str(folders[0][0].absolute())).shape
        intrinsic = np.loadtxt(self.config.data / "intrinsic/intrinsic_color.txt")
        retained, matrices = [], []
        for color_path, depth_path, pose_path in zip(*folders):
            pose = torch.tensor(np.loadtxt(pose_path).reshape(4, 4), dtype=torch.float32)
            pose[:3, 1:3] = -pose[:3, 1:3]
            if pose.isinf().any():
                continue
            retained.append((color_path, depth_path))
            matrices.append(pose)
        chosen = _split_indices(len(retained), self.config.train_split_fraction, split)
        poses, transform, factor = _normalize_poses(torch.stack(matrices), self.config, "none")
        calibration = torch.tensor(np.stack([intrinsic] * len(retained)), dtype=torch.float32)[chosen.tolist()]
        poses = poses[chosen.tolist()]
        rgb_paths = [retained[i][0] for i in chosen]
        depth_paths = [retained[i][1] for i in chosen]
        cameras = Cameras(
            camera_to_worlds=poses[:, :3, :4], height=height, width=width,
            fx=calibration[:, 0, 0], fy=calibration[:, 1, 1], cx=calibration[:, 0, 2], cy=calibration[:, 1, 2],
            camera_type=CameraType.PERSPECTIVE,
        )
        metadata = dict(depth_filenames=depth_paths or None, depth_unit_scale_factor=self.config.depth_unit_scale_factor)
        if self.config.load_3D_points:
            cloud = self._load_3D_points(self.config.ply_file_path, transform, factor, self.config.point_cloud_color)
            if cloud is not None:
                metadata.update(cloud)
        return DataparserOutputs(image_filenames=rgb_paths, cameras=cameras, scene_box=_cube(self.config.scene_scale),
                                 metadata=metadata, dataparser_transform=transform, dataparser_scale=factor)

    def _load_3D_points(self, ply_file_path: Path, transform_matrix: torch.Tensor,
                        scale_factor: float, points_color: bool) -> dict:
        import open3d as o3d

        cloud = o3d.io.read_point_cloud(str(ply_file_path))
        if not len(cloud.points):
            return {}
        xyz = torch.as_tensor(np.asarray(cloud.points, dtype=np.float32))
        homogeneous = torch.nn.functional.pad(xyz, (0, 1), value=1)
        result = dict(points3D_xyz=(homogeneous @ transform_matrix.T) * scale_factor)
        if points_color:
            result["points3D_rgb"] = torch.as_tensor((np.asarray(cloud.colors) * 255).astype(np.uint8))
        return result
