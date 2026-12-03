from __future__ import annotations
import math
import sys
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import List, Literal, Optional, Type
import numpy as np
import torch
from PIL import Image
from rich.prompt import Confirm
from nerfstudio.cameras import camera_utils
from nerfstudio.cameras.cameras import CAMERA_MODEL_TO_TYPE, Cameras
from nerfstudio.data.dataparsers.base_dataparser import DataParser, DataParserConfig, DataparserOutputs
from nerfstudio.data.scene_box import SceneBox
from nerfstudio.data.utils import colmap_parsing_utils as colmap_utils
from nerfstudio.data.utils.dataparsers_utils import split_indices
from nerfstudio.process_data.colmap_utils import parse_colmap_camera_params
from nerfstudio.utils.rich_utils import CONSOLE, status
from nerfstudio.utils.scripts import run_command

MAX_AUTO_RESOLUTION = 1600


@dataclass
class ColmapDataParserConfig(DataParserConfig):
    _target: Type = field(default_factory=lambda: ColmapDataParser)
    data: Path = Path()
    scale_factor: float = 1.0
    downscale_factor: Optional[int] = None
    downscale_rounding_mode: Literal['floor', 'round', 'ceil'] = 'floor'
    tiling_factor: int = 1
    scene_scale: float = 1.0
    orientation_method: Literal['pca', 'up', 'vertical', 'none'] = 'up'
    center_method: Literal['poses', 'focus', 'none'] = 'poses'
    auto_scale_poses: bool = True
    assume_colmap_world_coordinate_convention: bool = True
    eval_mode: Literal['fraction', 'filename', 'interval', 'all'] = 'interval'
    train_split_fraction: float = 0.9
    eval_interval: int = 8
    depth_unit_scale_factor: float = 1e-3
    images_path: Path = Path('images')
    masks_path: Optional[Path] = None
    depths_path: Optional[Path] = None
    colmap_path: Path = Path('colmap/sparse/0')
    load_3D_points: bool = True
    max_2D_matches_per_3D_point: int = 0


class ColmapDataParser(DataParser):
    def __init__(self, config: ColmapDataParserConfig):
        super().__init__(config)
        self._downscale_factor = None

    def _get_all_images_and_cameras(self, recon_dir: Path):
        if (recon_dir / 'cameras.txt').exists():
            calibration = colmap_utils.read_cameras_text(recon_dir / 'cameras.txt')
            images = colmap_utils.read_images_text(recon_dir / 'images.txt')
        elif (recon_dir / 'cameras.bin').exists():
            calibration = colmap_utils.read_cameras_binary(recon_dir / 'cameras.bin')
            images = colmap_utils.read_images_binary(recon_dir / 'images.bin')
        else:
            raise ValueError(f'Could not find cameras.txt or cameras.bin in {recon_dir}')
        calibration = {k: parse_colmap_camera_params(v) for k, v in calibration.items()}
        frames = []
        model = None
        world = np.eye(4)[[0, 2, 1, 3]]
        world[2] *= -1
        for ident in sorted(images):
            image = images[ident]
            extrinsic = np.eye(4)
            extrinsic[:3, :3] = colmap_utils.qvec2rotmat(image.qvec)
            extrinsic[:3, 3] = image.tvec
            pose = np.linalg.inv(extrinsic)
            pose[:3, 1:3] *= -1
            if self.config.assume_colmap_world_coordinate_convention:
                pose = world @ pose
            frame = dict(file_path=(self.config.data / self.config.images_path / image.name).as_posix(), transform_matrix=pose, colmap_im_id=ident, **calibration[image.camera_id])
            for key, folder in (('mask_path', self.config.masks_path), ('depth_path', self.config.depths_path)):
                if folder is not None:
                    frame[key] = (self.config.data / folder / image.name).with_suffix('.png').as_posix()
            if model is not None:
                assert model == frame['camera_model'], 'Multiple camera models are not supported'
            model = frame['camera_model']
            frames.append(frame)
        assert frames, 'No images found in the colmap model'
        result = dict(frames=frames, camera_model=model)
        if self.config.assume_colmap_world_coordinate_convention:
            result['applied_transform'] = world[:3].tolist()
        return result

    def _get_image_indices(self, image_filenames, split):
        file = self.config.data / f'{split}_list.txt'
        if file.exists():
            CONSOLE.log(f'Using {split}_list.txt to get indices for split {split}.')
            names = {self.config.data / self.config.images_path / s for s in file.read_text(encoding='utf8').splitlines()}
            missing = names.difference(image_filenames)
            if missing:
                raise RuntimeError(f'Some filenames for split {split} were not found: {set(map(str, missing))}.')
            indices = [i for i, path in enumerate(image_filenames) if path in names]
            CONSOLE.log(f'[yellow] Dataset is overriding {split}_indices to {indices}')
            return np.array(indices, dtype=np.int32)
        if any((self.config.data / (s + '_list.txt')).exists() for s in ('train', 'test', 'validation')):
            raise RuntimeError(f"The dataset's list of filenames for split {split} is missing.")
        return split_indices(self.config, image_filenames, split)

    def _generate_dataparser_outputs(self, split: str = 'train', **kwargs):
        cfg = self.config
        assert cfg.data.exists(), f'Data directory {cfg.data} does not exist.'
        reconstruction = cfg.data / cfg.colmap_path
        assert reconstruction.exists(), f'Colmap path {reconstruction} does not exist.'
        meta = self._get_all_images_and_cameras(reconstruction)
        frames = meta['frames']
        paths = [[Path(f[key]) for f in frames if key in f] for key in ('file_path', 'mask_path', 'depth_path')]
        assert not paths[1] or len(paths[1]) == len(paths[0]), '''
        Different number of image and mask filenames.
        You should check that mask_path is specified for every frame (or zero frames) in transforms.json.
        '''
        assert not paths[2] or len(paths[2]) == len(paths[0]), '''
        Different number of image and depth filenames.
        You should check that depth_file_path is specified for every frame (or zero frames) in transforms.json.
        '''
        distortion = []
        for frame in frames:
            if any(float(frame.get(k, 0)) != 0 for k in ('k4', 'k5', 'k6')):
                raise ValueError("K4/K5/K6 is non-zero! Note that Nerfstudio camera model's K4 has different meaning than colmap OPENCV camera model K4. Nerfstudio's K4 is the 4-th order of radial distortion coefficient, while colmap/OPENCV's K4 is 4-th coefficient in fractional radial distortion model.")
            distortion.append(camera_utils.get_distortion_params(**{k: float(frame.get(k, 0)) for k in ('k1', 'k2', 'k3', 'k4', 'p1', 'p2')}))
        poses, transform = camera_utils.auto_orient_and_center_poses(torch.tensor(np.asarray([f['transform_matrix'] for f in frames], dtype=np.float32)), method=cfg.orientation_method, center_method=cfg.center_method)
        scale = cfg.scale_factor / float(poses[:, :3, 3].abs().max()) if cfg.auto_scale_poses else cfg.scale_factor
        poses[:, :3, 3] *= scale
        indices = self._get_image_indices(paths[0], split)
        *paths, factor = self._setup_downscale_factor(*paths)
        paths = self._setup_tiling(*paths)
        tiles = cfg.tiling_factor ** 2
        selected_paths = [[group[i*tiles+j] for i in indices for j in range(tiles)] if group else [] for group in paths]
        idx = torch.tensor(indices, dtype=torch.long)
        intrinsics = {out: torch.tensor([f[key] for f in frames], dtype=torch.int32 if key in ('h', 'w') else torch.float32)[idx].repeat_interleave(tiles) for out, key in (('fx', 'fl_x'), ('fy', 'fl_y'), ('cx', 'cx'), ('cy', 'cy'), ('height', 'h'), ('width', 'w'))}
        cameras = Cameras(camera_to_worlds=poses[idx, :3, :4].repeat_interleave(tiles, 0), distortion_params=torch.stack(distortion)[idx].repeat_interleave(tiles, 0), camera_type=CAMERA_MODEL_TO_TYPE[meta['camera_model']], **intrinsics)
        cameras.update_tiling_intrinsics(tiling_factor=cfg.tiling_factor)
        cameras.rescale_output_resolution(scaling_factor=1/factor, scale_rounding_mode=cfg.downscale_rounding_mode)
        if 'applied_transform' in meta:
            previous = torch.eye(4, dtype=transform.dtype)
            previous[:3] = torch.tensor(meta['applied_transform'], dtype=transform.dtype)
            transform = transform @ previous
        scale *= float(meta.get('applied_scale', 1))
        metadata = dict(depth_filenames=selected_paths[2] or None, depth_unit_scale_factor=cfg.depth_unit_scale_factor)
        if cfg.load_3D_points:
            metadata.update(self._load_3D_points(reconstruction, transform, scale))
        return DataparserOutputs(selected_paths[0], cameras, scene_box=SceneBox(torch.tensor([[-cfg.scene_scale]*3, [cfg.scene_scale]*3], dtype=torch.float32)), mask_filenames=selected_paths[1] or None, dataparser_scale=scale, dataparser_transform=transform, metadata=metadata)

    def _load_3D_points(self, colmap_path: Path, transform_matrix: torch.Tensor, scale_factor: float):
        if (colmap_path / 'points3D.bin').exists():
            points = colmap_utils.read_points3D_binary(colmap_path / 'points3D.bin')
        elif (colmap_path / 'points3D.txt').exists():
            points = colmap_utils.read_points3D_text(colmap_path / 'points3D.txt')
        else:
            raise ValueError(f'Could not find points3D.txt or points3D.bin in {colmap_path}')
        records = list(points.values())
        xyz = torch.tensor(np.array([p.xyz for p in records]), dtype=torch.float32)
        xyz = (xyz @ transform_matrix[:, :3].T + transform_matrix[:, 3]) * scale_factor
        counts = torch.tensor([len(p.image_ids) for p in records], dtype=torch.int64)
        result = dict(points3D_xyz=xyz, points3D_rgb=torch.tensor(np.array([p.rgb for p in records]), dtype=torch.uint8), points3D_error=torch.tensor(np.array([p.error for p in records]), dtype=torch.float32), points3D_num_points2D=counts)
        limit = self.config.max_2D_matches_per_3D_point
        if limit != 0:
            if (colmap_path / 'images.txt').exists():
                images = colmap_utils.read_images_text(colmap_path / 'images.txt')
            elif (colmap_path / 'images.bin').exists():
                images = colmap_utils.read_images_binary(colmap_path / 'images.bin')
            else:
                raise ValueError(f'Could not find images.txt or images.bin in {colmap_path}')
            width = min(int(counts.max()), limit) if limit > 0 else int(counts.max())
            ids, coords = [], []
            for point in records:
                imids, xyids = np.asarray(point.image_ids, dtype=np.int64), np.asarray(point.point2D_idxs, dtype=np.int32)
                if limit != -1:
                    selection = np.argsort(point.error)[:limit]
                    imids, xyids = imids[selection], xyids[selection]
                xy = torch.tensor(np.stack([images[i].xys[j] for i, j in zip(imids, xyids)]), dtype=torch.float32)
                padded_ids = torch.full((width,), -1, dtype=torch.int64)
                padded_ids[:len(imids)] = torch.from_numpy(imids)
                padded_xy = torch.zeros(width, xy.shape[-1])
                padded_xy[:len(xy)] = xy
                assert self._downscale_factor is not None
                ids.append(padded_ids)
                coords.append(padded_xy / self._downscale_factor)
            result.update(points3D_image_ids=torch.stack(ids), points3D_points2D_xy=torch.stack(coords))
        return result

    def _tile_images(self, paths, get_fname, tiling_factor):
        assert isinstance(tiling_factor, int) and tiling_factor > 1
        with status(msg='[bold yellow]Tiling images...', spinner='growVertical'):
            for path in paths:
                image = Image.open(path)
                widths = [image.width//tiling_factor + (i < image.width % tiling_factor) for i in range(tiling_factor)]
                heights = [image.height//tiling_factor + (i < image.height % tiling_factor) for i in range(tiling_factor)]
                target = get_fname(path)
                target.parent.mkdir(parents=True, exist_ok=True)
                y = 0
                for row, h in enumerate(heights):
                    x = 0
                    for col, w in enumerate(widths):
                        image.crop((x, y, x+w, y+h)).save(target.with_stem(f'{target.stem}_{row*tiling_factor+col}'))
                        x += w
                    y += h
        CONSOLE.log('[bold green]:tada: Done tiling images.')

    def _relocated(self, parent, filepath, suffix):
        return parent.with_name(parent.name + suffix) / filepath.relative_to(parent)

    def _setup_tiling(self, image_filenames: List[Path], mask_filenames: List[Path], depth_filenames: List[Path]):
        groups = (image_filenames, mask_filenames, depth_filenames)
        factor = self.config.tiling_factor
        if factor == 1:
            return groups
        assert self._downscale_factor == 1, 'Tiling not supported with downscaling, please set --downscale_factor=1'
        folders = (self.config.images_path, self.config.masks_path, self.config.depths_path)
        convert = lambda folder, path: self._relocated(self.config.data / folder, path, f'_tiled_{factor}')
        if not all(convert(folders[0], p).parent.exists() for p in image_filenames):
            for group, folder in zip(groups, folders):
                if group:
                    assert folder is not None
                    self._tile_images(group, partial(convert, folder), factor)
        return tuple([convert(folder, p.with_stem(f'{p.stem}_{i}')) for p in group for i in range(factor**2)] if group else [] for group, folder in zip(groups, folders))

    def _downscale_images(self, paths, get_fname, downscale_factor: int, downscale_rounding_mode: str = 'floor', nearest_neighbor: bool = False):
        assert isinstance(downscale_factor, int) and downscale_factor > 1
        with status(msg='[bold yellow]Downscaling images...', spinner='growVertical'):
            for path in paths:
                rounding = {'floor': math.floor, 'round': round, 'ceil': math.ceil}.get(downscale_rounding_mode)
                if rounding is None:
                    raise ValueError("Invalid mode. Choose from 'floor', 'round', or 'ceil'.")
                w, h = [rounding(x/downscale_factor) for x in Image.open(path).size]
                target = get_fname(path)
                target.parent.mkdir(parents=True, exist_ok=True)
                flag = ':flags=neighbor' if nearest_neighbor else ''
                run_command(f'ffmpeg -y -noautorotate -i "{path}"  -q:v 2 -vf scale={w}:{h}{flag}  "{target}"')
        CONSOLE.log('[bold green]:tada: Done downscaling images.')

    def _setup_downscale_factor(self, image_filenames: List[Path], mask_filenames: List[Path], depth_filenames: List[Path]):
        groups = (image_filenames, mask_filenames, depth_filenames)
        folders = (self.config.images_path, self.config.masks_path, self.config.depths_path)
        first = next(iter(image_filenames))
        convert = lambda folder, p: self._relocated(self.config.data / folder, p, f'_{self._downscale_factor}')
        if self._downscale_factor is None:
            factor = self.config.downscale_factor
            if factor is None:
                factor = 1
                resolution = max(Image.open(first).size)
                while resolution/factor > MAX_AUTO_RESOLUTION:
                    factor *= 2
                CONSOLE.log(f'Using image downscale factor of {factor}')
            self._downscale_factor = factor
            if factor > 1 and not all(convert(folders[0], p).parent.exists() for p in image_filenames):
                CONSOLE.print(f'[bold red]Downscaled images do not exist for factor of {factor}.[/bold red]')
                if not Confirm.ask(f"\nWould you like to downscale the images using '{self.config.downscale_rounding_mode}' rounding mode now?", default=False, console=CONSOLE):
                    sys.exit(1)
                for i, (group, folder) in enumerate(zip(groups, folders)):
                    if group:
                        assert folder is not None
                        self._downscale_images(group, partial(convert, folder), factor, self.config.downscale_rounding_mode, nearest_neighbor=i != 0)
        if self._downscale_factor > 1:
            groups = tuple([convert(folder, p) for p in group] if group else [] for folder, group in zip(folders, groups))
        assert isinstance(self._downscale_factor, int)
        return *groups, self._downscale_factor
