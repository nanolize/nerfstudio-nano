from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Literal, Tuple, Type
import imageio
import numpy as np
import torch
from nerfstudio.cameras import camera_utils
from nerfstudio.cameras.cameras import Cameras, CameraType
from nerfstudio.data.dataparsers.base_dataparser import DataParser, DataParserConfig, DataparserOutputs
from nerfstudio.data.scene_box import SceneBox
from nerfstudio.data.utils.dataparsers_utils import split_indices
from nerfstudio.utils.io import load_from_json
from nerfstudio.utils.rich_utils import CONSOLE


@dataclass
class InstantNGPDataParserConfig(DataParserConfig):
    _target: Type = field(default_factory=lambda: InstantNGP)
    data: Path = Path('data/ours/posterv2')
    scene_scale: float = 0.3333
    eval_mode: Literal['fraction', 'filename', 'interval', 'all'] = 'fraction'
    train_split_fraction: float = 0.9
    eval_interval: int = 8


@dataclass
class InstantNGP(DataParser):
    config: InstantNGPDataParserConfig
    def _generate_dataparser_outputs(self, split='train'):
        source = self.config.data if self.config.data.suffix == '.json' else self.config.data / 'transforms.json'
        meta = load_from_json(source)
        paths, masks, poses = [], [], []
        skipped = 0
        for frame in meta['frames']:
            path = source.parent / frame['file_path']
            if not path.exists():
                path = source.parent / (frame['file_path'] + '.png')
            if not path.exists():
                CONSOLE.log(f"couldn't find {path} image")
                skipped += 1
                continue
            if 'w' not in meta:
                h, w = imageio.v2.imread(path).shape[:2]
                meta['w'] = w
                if 'h' in meta:
                    assert meta['h'] == h, f"height of image dont not correspond metadata {h} != {meta['h']}"
                else:
                    meta['h'] = h
            paths.append(path)
            poses.append(frame['transform_matrix'])
            if 'mask_path' in frame:
                masks.append(source.parent / frame['mask_path'])
        CONSOLE.print(f'Skipping {skipped} files in dataset split {split}.')
        assert paths, '''
        No image files found.
        You should check the file_paths in the transforms.json file to make sure they are correct.
        '''
        idx = split_indices(self.config, paths, split)
        pose = torch.tensor(np.asarray(poses, dtype=np.float32))[idx, :3]
        pose[:, :, 3] *= self.config.scene_scale
        fx, fy = self.get_focal_lengths(meta)
        distortion = camera_utils.get_distortion_params(**{k: float(meta.get(k, 0)) for k in ('k1', 'k2', 'k3', 'k4', 'p1', 'p2')})
        cameras = Cameras(camera_to_worlds=pose, fx=float(fx), fy=float(fy), cx=float(meta.get('cx', meta['w']/2)), cy=float(meta.get('cy', meta['h']/2)), height=int(meta['h']), width=int(meta['w']), distortion_params=distortion, camera_type=CameraType.FISHEYE if meta.get('is_fisheye', False) else CameraType.PERSPECTIVE)
        extent = 0.5 * meta.get('aabb_scale', 1)
        return DataparserOutputs([paths[i] for i in idx], cameras, scene_box=SceneBox(torch.tensor([[-extent]*3, [extent]*3], dtype=torch.float32)), mask_filenames=[masks[i] for i in idx] if masks else None, dataparser_scale=self.config.scene_scale)

    @classmethod
    def get_focal_lengths(cls, meta: Dict) -> Tuple[float, float]:
        def focal(axis, dimension):
            if 'fl_' + axis in meta:
                return meta['fl_' + axis]
            if axis + '_fov' in meta:
                angle = np.deg2rad(meta[axis + '_fov'])
            elif 'camera_angle_' + axis in meta:
                angle = meta['camera_angle_' + axis]
            else:
                return 0
            return meta[dimension] / (2 * np.tan(angle / 2))
        fx = focal('x', 'w')
        fy = focal('y', 'h') if 'camera_angle_y' in meta and 'y_fov' in meta else fx
        if fx == 0 or fy == 0:
            raise AttributeError('Focal length cannot be calculated from transforms.json (missing fields).')
        return fx, fy
