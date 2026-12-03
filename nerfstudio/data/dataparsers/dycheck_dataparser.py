from __future__ import annotations
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple, Type
import cv2
import numpy as np
import torch
from nerfstudio.cameras.cameras import Cameras, CameraType
from nerfstudio.data.dataparsers.base_dataparser import DataParser, DataParserConfig, DataparserOutputs
from nerfstudio.data.scene_box import SceneBox
from nerfstudio.utils.colors import get_color
from nerfstudio.utils.io import load_from_json
from nerfstudio.utils.rich_utils import CONSOLE


def downscale(img, scale: int) -> np.ndarray:
    if scale == 1:
        return img
    h, w = img.shape[:2]
    if h % scale or w % scale:
        raise ValueError(f'Image shape ({h},{w}) must be divisible by the scale ({scale}).')
    return cv2.resize(img, (w // scale, h // scale), cv2.INTER_AREA)


def upscale(img, scale: int) -> np.ndarray:
    return img if scale == 1 else cv2.resize(img, (img.shape[1]*scale, img.shape[0]*scale), cv2.INTER_AREA)


def rescale(img, scale_factor: float, interpolation: int = cv2.INTER_AREA) -> np.ndarray:
    factor = float(scale_factor)
    if factor <= 0:
        raise ValueError('scale_factor must be a non-negative number.')
    if factor == 1:
        return img
    if factor.is_integer():
        return upscale(img, int(factor))
    if (1/factor).is_integer() and all((s*factor).is_integer() for s in img.shape[:2]):
        return downscale(img, int(1/factor))
    print(f'Resizing image by non-integer factor {factor}, this may lead to artifacts.')
    sizes = [math.ceil(s*factor)//2*2 for s in img.shape[:2]]
    return cv2.resize(img, tuple(sizes[::-1]), interpolation)


def _load_scene_info(data_dir: Path) -> Tuple[np.ndarray, float, float, float]:
    scene = load_from_json(data_dir / 'scene.json')
    return np.array(scene['center'], dtype=np.float32), scene['scale'], scene['near'], scene['far']


def _load_metadata_info(data_dir: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    names = np.array(load_from_json(data_dir / 'dataset.json')['ids'])
    metadata = load_from_json(data_dir / 'metadata.json')
    times, cameras = [np.array([metadata[n][key] for n in names], dtype=np.uint32) for key in ('warp_id', 'camera_id')]
    lookup = np.zeros((times.max()+1, cameras.max()+1), dtype=names.dtype)
    lookup[times, cameras] = names
    return lookup, times, cameras


def _rescale_depth(depth_raw: np.ndarray, cam: Dict) -> np.ndarray:
    yy, xx = np.mgrid[:cam['height'], :cam['width']].astype(np.float32)
    rays = np.stack(((xx-cam['cx'])/cam['fx'], (yy-cam['cy'])/cam['fy'], np.ones_like(xx)), -1)
    rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
    rotation = np.asarray(cam['camera_to_worlds'])[:, :3]
    rays = rays @ rotation.T
    rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
    cosine = rays @ np.asarray(cam['camera_to_worlds'])[:, 2]
    return (depth_raw[..., None] if depth_raw.ndim == 2 else depth_raw) / cosine[..., None]


@dataclass
class DycheckDataParserConfig(DataParserConfig):
    _target: Type = field(default_factory=lambda: Dycheck)
    data: Path = Path('data/iphone/mochi-high-five')
    scale_factor: float = 5.0
    alpha_color: str = 'white'
    downscale_factor: int = 1
    scene_box_bound: float = 1.5


@dataclass
class Dycheck(DataParser):
    config: DycheckDataParserConfig
    includes_time: bool = True

    def __init__(self, config: DycheckDataParserConfig):
        super().__init__(config)
        self.data, self.scale_factor, self.alpha_color = config.data, config.scale_factor, config.alpha_color
        info = load_from_json(self.data / 'extra.json')
        self._factor, self._fps = info['factor'], info['fps']
        for name in ('bbox', 'lookat', 'up'):
            setattr(self, '_' + name, np.array(info[name], dtype=np.float32))
        self._center, self._scale, self._near, self._far = _load_scene_info(self.data)
        self._frame_names_map, self._time_ids, self._camera_ids = _load_metadata_info(self.data)

    def _generate_dataparser_outputs(self, split='train'):
        cfg = self.config
        cfg.scale_factor = cfg.scene_box_bound / (4 * self._scale * self._far)
        if not (self.data / 'splits' / f'{split}.json').exists():
            CONSOLE.print(f'split {split} not found, using split train')
            split = 'train'
        selected = load_from_json(self.data / 'splits' / f'{split}.json')
        names, times = np.array(selected['frame_names']), np.array(selected['time_ids'])
        if split != 'train':
            CONSOLE.print(f'split {split} is empty, using the 1st training image')
            selected = load_from_json(self.data / 'splits/train.json')
            names, times = np.array(selected['frame_names'])[:1], np.array(selected['time_ids'])[:1]
        images, depths, cams = self.process_frames(names.tolist(), times)
        camera = Cameras(camera_type=CameraType.PERSPECTIVE, **{key: torch.stack([torch.as_tensor(c[key]) for c in cams]) for key in cams[0]})
        scale = self._scale * cfg.scale_factor
        return DataparserOutputs(images, camera, alpha_color=get_color(self.alpha_color) if self.alpha_color is not None else None, scene_box=SceneBox(torch.tensor([[-cfg.scene_box_bound]*3, [cfg.scene_box_bound]*3], dtype=torch.float32)), metadata=dict(depth_filenames=depths, depth_unit_scale_factor=scale, scale=scale, near=self._near*scale, far=self._far*scale))

    def process_frames(self, frame_names: List[str], time_ids: np.ndarray) -> Tuple[List, List, List]:
        factor = self.config.downscale_factor
        images = [self.data / f'rgb/{factor}x/{name}.png' for name in frame_names]
        depths = [self.data / f'processed_depth/{factor}x/{name}.npy' for name in frame_names]
        cameras = []
        for i, name in enumerate(frame_names):
            spec = load_from_json(self.data / f'camera/{name}.json')
            pose = torch.empty(3, 4)
            pose[:, :3] = torch.as_tensor(spec['orientation']).T
            pose[:, 3] = (torch.as_tensor(spec['position'])-torch.as_tensor(self._center))*self._scale*self.config.scale_factor
            pose[:, 1:3] *= -1
            pose = pose[[0, 2, 1]]
            pose[1] *= -1
            cameras.append(dict(camera_to_worlds=pose, fx=spec['focal_length']/factor, fy=spec['focal_length']*spec['pixel_aspect_ratio']/factor, cx=spec['principal_point'][0]/factor, cy=spec['principal_point'][1]/factor, height=spec['image_size'][1]//factor, width=spec['image_size'][0]//factor, times=torch.as_tensor(time_ids[i]/self._time_ids.max()).float()))
        if not images[0].exists():
            CONSOLE.print(f'downscale factor {factor}x not exist, converting')
            h, w = cv2.imread(str(self.data / f'rgb/1x/{frame_names[0]}.png')).shape[:2]
            images[0].parent.mkdir(exist_ok=True)
            for name, output in zip(frame_names, images):
                raw = cv2.imread(str(self.data / f'rgb/1x/{name}.png'))
                cv2.imwrite(str(output), cv2.resize(raw, (w//factor, h//factor)))
            CONSOLE.print('finished')
        if not depths[0].exists():
            CONSOLE.print(f'processed depth downscale factor {factor}x not exist, converting')
            depths[0].parent.mkdir(exist_ok=True, parents=True)
            for i, (name, output) in enumerate(zip(frame_names, depths)):
                depth = np.load(self.data / f'depth/1x/{name}.npy')
                mask = rescale((depth != 0).astype(np.uint8)*255, 1/factor, cv2.INTER_AREA)
                depth = rescale(depth, 1/factor, cv2.INTER_AREA)
                depth[mask != 255] = 0
                np.save(str(output), _rescale_depth(depth, cameras[i]))
            CONSOLE.print('finished')
        return images, depths, cameras
