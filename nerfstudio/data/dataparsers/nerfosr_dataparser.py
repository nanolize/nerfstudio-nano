from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Literal, Tuple, Type
import numpy as np
import torch
from nerfstudio.cameras import camera_utils
from nerfstudio.cameras.cameras import Cameras, CameraType
from nerfstudio.data.dataparsers.base_dataparser import DataParser, DataParserConfig, DataparserOutputs
from nerfstudio.data.scene_box import SceneBox


def _find_files(directory: str, exts: List[str]):
    root = Path(directory)
    return sorted(str(p) for pattern in exts for p in root.glob(pattern)) if root.is_dir() else []


def _parse_osm_txt(filename: str):
    assert Path(filename).is_file()
    return np.asarray(Path(filename).read_text(encoding='UTF-8').split(), dtype=float).reshape(4, 4).astype(np.float32)


def get_camera_params(scene_dir: str, split: Literal['train', 'validation', 'test']) -> Tuple[torch.Tensor, torch.Tensor, int]:
    poses = [_parse_osm_txt(p) for p in _find_files(f'{scene_dir}/{split}/pose', ['*.txt'])]
    intrinsics = [_parse_osm_txt(p) for p in _find_files(f'{scene_dir}/{split}/intrinsics', ['*.txt'])[:len(poses)]]
    stacked = torch.from_numpy(np.stack(poses))
    stacked[:, :3, 1:3] *= -1
    return torch.from_numpy(np.stack(intrinsics)), stacked, len(poses)


@dataclass
class NeRFOSRDataParserConfig(DataParserConfig):
    _target: Type = field(default_factory=lambda: NeRFOSR)
    data: Path = Path('data/NeRF-OSR/Data/')
    scene: str = 'stjacob'
    scene_scale: float = 1.0
    scale_factor: float = 1.0
    use_masks: bool = False
    orientation_method: Literal['pca', 'up', 'vertical', 'none'] = 'vertical'
    center_method: Literal['poses', 'focus', 'none'] = 'focus'
    auto_scale_poses: bool = True


@dataclass
class NeRFOSR(DataParser):
    config: NeRFOSRDataParserConfig
    def _generate_dataparser_outputs(self, split='train'):
        cfg = self.config
        split = 'validation' if split == 'val' else split
        root = cfg.data / cfg.scene / ('final_clean' if cfg.scene == 'trevi' else 'final')
        groups = [get_camera_params(str(root), part) for part in ('train', 'validation', 'test')]
        intrinsic = torch.cat([g[0] for g in groups])
        poses, _ = camera_utils.auto_orient_and_center_poses(torch.cat([g[1] for g in groups]), method=cfg.orientation_method, center_method=cfg.center_method)
        poses[:, :3, 3] *= cfg.scale_factor / poses[:, :3, 3].abs().max() if cfg.auto_scale_poses else cfg.scale_factor
        n, v = groups[0][2], groups[1][2]
        subset = {'train': slice(0, n), 'validation': slice(n, n+v), 'test': slice(n+v, None)}.get(split, slice(None))
        poses, intrinsic = poses[subset], intrinsic[subset]
        cameras = Cameras(camera_to_worlds=poses[:, :3, :4], fx=intrinsic[:, 0, 0], fy=intrinsic[:, 1, 1], cx=intrinsic[:, 0, 2], cy=intrinsic[:, 1, 2], camera_type=CameraType.PERSPECTIVE)
        patterns = ['*.png', '*.jpg', '*.JPG', '*.PNG']
        images = _find_files(str(root / split / 'rgb'), patterns)
        masks = _find_files(str(root / split / 'mask'), patterns) if cfg.use_masks else []
        return DataparserOutputs(images, cameras, scene_box=SceneBox(torch.tensor([[-cfg.scene_scale]*3, [cfg.scene_scale]*3], dtype=torch.float32)), mask_filenames=masks or None, dataparser_scale=cfg.scale_factor)
