from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Type
import cv2
import numpy as np
import torch
from nerfstudio.cameras import camera_utils
from nerfstudio.cameras.cameras import Cameras, CameraType
from nerfstudio.data.dataparsers.base_dataparser import DataParser, DataParserConfig, DataparserOutputs
from nerfstudio.data.scene_box import SceneBox
from nerfstudio.data.utils.dataparsers_utils import get_train_eval_split_fraction


def traj_string_to_matrix(traj_string: str):
    fields = traj_string.split()
    assert len(fields) == 7
    extrinsic = np.eye(4)
    extrinsic[:3, :3] = cv2.Rodrigues(np.array(fields[1:4], float))[0]
    extrinsic[:3, 3] = np.asarray(fields[4:], float)
    return fields[0], np.linalg.inv(extrinsic)


@dataclass
class ARKitScenesDataParserConfig(DataParserConfig):
    _target: Type = field(default_factory=lambda: ARKitScenes)
    data: Path = Path('data/ARKitScenes/3dod/Validation/41069021')
    scale_factor: float = 1.0
    scene_scale: float = 1.0
    center_method: Literal['poses', 'focus', 'none'] = 'poses'
    auto_scale_poses: bool = True
    train_split_fraction: float = 0.9
    depth_unit_scale_factor: float = 1e-3


@dataclass
class ARKitScenes(DataParser):
    config: ARKitScenesDataParserConfig
    def _generate_dataparser_outputs(self, split='train'):
        cfg = self.config
        video = cfg.data.name
        root = cfg.data / f'{video}_frames'
        identifiers = sorted(p.name.split('.png')[0].split('_')[1] for p in sorted((root / 'lowres_depth').iterdir()))
        trajectory = {}
        for line in (root / 'lowres_wide.traj').read_text(encoding='utf-8').splitlines():
            stamp, pose = traj_string_to_matrix(line)
            trajectory[f'{round(float(stamp), 3):.3f}'] = pose
        calibration = root / 'lowres_wide_intrinsics'
        w, h = np.loadtxt(sorted(calibration.iterdir())[0])[:2]
        intrinsics = torch.tensor(np.stack([self._get_intrinsic(calibration, ident, video) for ident in identifiers]), dtype=torch.float32)
        poses = torch.tensor(np.stack([self._get_pose(ident, trajectory) for ident in identifiers]), dtype=torch.float32)
        images = [root / 'lowres_wide' / f'{video}_{ident}.png' for ident in identifiers]
        if split not in ('train', 'val', 'test'):
            raise ValueError(f'Unknown dataparser split {split}')
        indices = get_train_eval_split_fraction(images, cfg.train_split_fraction)[split != 'train']
        poses, transform = camera_utils.auto_orient_and_center_poses(poses, method='none', center_method=cfg.center_method)
        scale = cfg.scale_factor / float(poses[:, :3, 3].abs().max()) if cfg.auto_scale_poses else cfg.scale_factor
        poses[:, :3, 3] *= scale
        intrinsics = intrinsics[indices]
        cameras = Cameras(camera_to_worlds=poses[indices, :3, :4], fx=intrinsics[:, 0, 0], fy=intrinsics[:, 1, 1], cx=intrinsics[:, 0, 2], cy=intrinsics[:, 1, 2], height=int(h), width=int(w), camera_type=CameraType.PERSPECTIVE)
        depths = [root / 'lowres_depth' / f'{video}_{identifiers[i]}.png' for i in indices]
        return DataparserOutputs([images[i] for i in indices], cameras, scene_box=SceneBox(torch.tensor([[-cfg.scene_scale]*3, [cfg.scene_scale]*3], dtype=torch.float32)), dataparser_scale=scale, dataparser_transform=transform, metadata=dict(depth_filenames=depths or None, depth_unit_scale_factor=cfg.depth_unit_scale_factor))

    @staticmethod
    def _get_intrinsic(intrinsics_dir: Path, frame_id: str, video_id: str):
        options = [frame_id, f'{float(frame_id)-0.001:.3f}', f'{float(frame_id)+0.001:.3f}']
        for stamp in options:
            path = intrinsics_dir / f'{video_id}_{stamp}.pincam'
            if path.exists():
                break
        _, _, fx, fy, cx, cy = np.loadtxt(path)
        return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])

    @staticmethod
    def _get_pose(frame_id: str, poses_from_traj: dict):
        selected = poses_from_traj.get(str(frame_id))
        if selected is None:
            for stamp, value in poses_from_traj.items():
                if abs(float(frame_id) - float(stamp)) < .005:
                    selected = value
        assert selected is not None
        pose = np.array(selected, copy=True)
        pose[:3, 1:3] = -pose[:3, 1:3]
        pose = pose[[1, 0, 2, 3]]
        pose[2] = -pose[2]
        return pose
