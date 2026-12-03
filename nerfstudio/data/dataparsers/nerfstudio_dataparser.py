from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Optional, Tuple, Type
import json
import numpy as np
import torch
from PIL import Image
from nerfstudio.cameras import camera_utils
from nerfstudio.cameras.cameras import CAMERA_MODEL_TO_TYPE, Cameras, CameraType
from nerfstudio.data.dataparsers.base_dataparser import DataParser, DataParserConfig, DataparserOutputs
from nerfstudio.data.scene_box import SceneBox
from nerfstudio.data.utils.dataparsers_utils import split_indices
from nerfstudio.utils.io import load_from_json
from nerfstudio.utils.rich_utils import CONSOLE

MAX_AUTO_RESOLUTION = 1600


@dataclass
class NerfstudioDataParserConfig(DataParserConfig):
    _target: Type = field(default_factory=lambda: Nerfstudio)
    data: Path = Path()
    scale_factor: float = 1.0
    downscale_factor: Optional[int] = None
    scene_scale: float = 1.0
    orientation_method: Literal['pca', 'up', 'vertical', 'none'] = 'up'
    center_method: Literal['poses', 'focus', 'none'] = 'poses'
    auto_scale_poses: bool = True
    eval_mode: Literal['fraction', 'filename', 'interval', 'all'] = 'fraction'
    train_split_fraction: float = 0.9
    eval_interval: int = 8
    depth_unit_scale_factor: float = 1e-3
    mask_color: Optional[Tuple[float, float, float]] = None
    load_3D_points: bool = False


def _distortion(record):
    if 'distortion_params' in record:
        return torch.tensor(record['distortion_params'], dtype=torch.float32)
    return camera_utils.get_distortion_params(**{k: float(record.get(k, 0)) for k in ('k1', 'k2', 'k3', 'k4', 'p1', 'p2')})


@dataclass
class Nerfstudio(DataParser):
    config: NerfstudioDataParserConfig
    downscale_factor: Optional[int] = None

    def _generate_dataparser_outputs(self, split='train'):
        cfg = self.config
        assert cfg.data.exists(), f'Data directory {cfg.data} does not exist.'
        source = cfg.data if cfg.data.suffix == '.json' else cfg.data / 'transforms.json'
        root = source.parent
        meta = load_from_json(source)
        frames = sorted(meta['frames'], key=lambda f: self._get_fname(Path(f['file_path']), root))
        images = [self._get_fname(Path(f['file_path']), root) for f in frames]
        masks = [self._get_fname(Path(f['mask_path']), root, 'masks_') for f in frames if 'mask_path' in f]
        depths = [self._get_fname(Path(f['depth_file_path']), root, 'depths_') for f in frames if 'depth_file_path' in f]
        assert not masks or len(masks) == len(images), '''
        Different number of image and mask filenames.
        You should check that mask_path is specified for every frame (or zero frames) in transforms.json.
        '''
        assert not depths or len(depths) == len(images), '''
        Different number of image and depth filenames.
        You should check that depth_file_path is specified for every frame (or zero frames) in transforms.json.
        '''
        if f'{split}_filenames' in meta:
            selected = {self._get_fname(Path(p), root) for p in meta[f'{split}_filenames']}
            unmatched = selected.difference(images)
            if unmatched:
                raise RuntimeError(f'Some filenames for split {split} were not found: {unmatched}.')
            indices = [i for i, p in enumerate(images) if p in selected]
            CONSOLE.log(f'[yellow] Dataset is overriding {split}_indices to {indices}')
            indices = np.array(indices, dtype=np.int32)
        elif any(f'{s}_filenames' in meta for s in ('train', 'val', 'test')):
            raise RuntimeError(f"The dataset's list of filenames for split {split} is missing.")
        else:
            indices = split_indices(cfg, images, split)
        idx = torch.tensor(indices, dtype=torch.long)
        method = meta.get('orientation_override', cfg.orientation_method)
        if 'orientation_override' in meta:
            CONSOLE.log(f'[yellow] Dataset is overriding orientation method to {method}')
        poses = torch.tensor(np.asarray([f['transform_matrix'] for f in frames], dtype=np.float32))
        poses, orient = camera_utils.auto_orient_and_center_poses(poses, method=method, center_method=cfg.center_method)
        scale = cfg.scale_factor / float(poses[:, :3, 3].abs().max()) if cfg.auto_scale_poses else cfg.scale_factor
        poses[:, :3, 3] *= scale
        intrinsics = {}
        for dest, key in (('fx', 'fl_x'), ('fy', 'fl_y'), ('cx', 'cx'), ('cy', 'cy'), ('height', 'h'), ('width', 'w')):
            integer = dest in ('height', 'width')
            convert = int if integer else float
            if key in meta:
                intrinsics[dest] = convert(meta[key])
            else:
                for frame in frames:
                    assert key in frame, f'{dest} not specified in frame'
                intrinsics[dest] = torch.tensor([convert(f[key]) for f in frames], dtype=torch.int32 if integer else torch.float32)[idx]
        fixed = any(k in meta for k in ('k1', 'k2', 'k3', 'p1', 'p2', 'distortion_params'))
        distort = _distortion(meta) if fixed else torch.stack([_distortion(f) for f in frames])[idx]
        kind = CAMERA_MODEL_TO_TYPE[meta['camera_model']] if 'camera_model' in meta else CameraType.PERSPECTIVE
        camera_meta = {}
        if kind in (CameraType.FISHEYE, CameraType.FISHEYE624) and meta.get('fisheye_crop_radius') is not None:
            camera_meta['fisheye_crop_radius'] = meta['fisheye_crop_radius']
        cameras = Cameras(camera_to_worlds=poses[idx, :3, :4], distortion_params=distort, camera_type=kind, metadata=camera_meta, **intrinsics)
        assert self.downscale_factor is not None
        cameras.rescale_output_resolution(scaling_factor=1.0/self.downscale_factor)
        colmap = cfg.data / 'colmap/sparse/0'
        if 'applied_transform' not in meta and colmap.exists():
            meta['applied_transform'] = [[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, -1, 0]]
        applied = None
        transform = orient
        if 'applied_transform' in meta:
            applied = torch.tensor(meta['applied_transform'], dtype=orient.dtype)
            homogeneous = torch.eye(4, dtype=orient.dtype)
            homogeneous[:3] = applied
            transform = orient @ homogeneous
        scale *= float(meta.get('applied_scale', 1))
        metadata = dict(depth_filenames=[depths[i] for i in indices] if depths else None, depth_unit_scale_factor=cfg.depth_unit_scale_factor, mask_color=cfg.mask_color)
        if not hasattr(self, 'prompted_user'):
            self.prompted_user = False
        if cfg.load_3D_points:
            cloud_path = None
            if 'ply_file_path' in meta:
                cloud_path = root / meta['ply_file_path']
            elif colmap.exists():
                from rich.prompt import Confirm
                if not self.prompted_user:
                    self.create_pc = Confirm.ask("load_3D_points is true, but the dataset was processed with an outdated ns-process-data that didn't convert colmap points to .ply! Update the colmap dataset automatically?")
                if self.create_pc:
                    from nerfstudio.process_data.colmap_utils import create_ply_from_colmap
                    file = cfg.data / 'transforms.json'
                    updated = json.loads(file.read_text())
                    updated.setdefault('applied_transform', meta['applied_transform'])
                    create_ply_from_colmap(filename='sparse_pc.ply', recon_dir=colmap, output_dir=cfg.data, applied_transform=applied)
                    updated['ply_file_path'] = 'sparse_pc.ply'
                    file.write_text(json.dumps(updated, indent=4), encoding='utf-8')
                    cloud_path = root / 'sparse_pc.ply'
            elif not self.prompted_user:
                CONSOLE.print('[bold yellow]Warning: load_3D_points set to true but no point cloud found. splatfacto will use random point cloud initialization.')
            if cloud_path:
                metadata.update(self._load_3D_points(cloud_path, orient, scale) or {})
            self.prompted_user = True
        return DataparserOutputs([images[i] for i in indices], cameras, scene_box=SceneBox(torch.tensor([[-cfg.scene_scale]*3, [cfg.scene_scale]*3], dtype=torch.float32)), mask_filenames=[masks[i] for i in indices] if masks else None, dataparser_scale=scale, dataparser_transform=transform, metadata=metadata)

    def _load_3D_points(self, ply_file_path: Path, transform_matrix: torch.Tensor, scale_factor: float):
        import open3d as o3d
        cloud = o3d.io.read_point_cloud(str(ply_file_path))
        if not len(cloud.points):
            return None
        xyz = torch.from_numpy(np.asarray(cloud.points, dtype=np.float32))
        xyz = (xyz @ transform_matrix[:, :3].T + transform_matrix[:, 3]) * scale_factor
        rgb = torch.from_numpy((np.asarray(cloud.colors) * 255).astype(np.uint8))
        return dict(points3D_xyz=xyz, points3D_rgb=rgb)

    def _get_fname(self, filepath: Path, data_dir: Path, downsample_folder_prefix='images_') -> Path:
        if self.downscale_factor is None:
            self.downscale_factor = self.config.downscale_factor
            if self.downscale_factor is None:
                resolution = max(Image.open(data_dir / filepath).size)
                factor = 1
                while resolution / factor > MAX_AUTO_RESOLUTION and (data_dir / f'{downsample_folder_prefix}{factor*2}' / filepath.name).exists():
                    factor *= 2
                self.downscale_factor = factor
                CONSOLE.log(f'Auto image downscale factor of {factor}')
        if self.downscale_factor > 1:
            return data_dir / f'{downsample_folder_prefix}{self.downscale_factor}' / filepath.name
        return data_dir / filepath
