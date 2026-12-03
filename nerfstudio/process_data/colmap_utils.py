import json
from pathlib import Path
from typing import Any, Dict, Literal, Optional, Union

import appdirs
import cv2
import numpy as np
import requests
import torch
from packaging.version import Version
from rich.progress import track

from nerfstudio.data.utils.colmap_parsing_utils import qvec2rotmat, read_cameras_binary, read_images_binary, read_points3D_binary, read_points3D_text
from nerfstudio.process_data.process_data_utils import CameraModel
from nerfstudio.utils import colormaps
from nerfstudio.utils.rich_utils import CONSOLE, status
from nerfstudio.utils.scripts import run_command


def get_colmap_version(colmap_cmd: str, default_version: str = '3.8') -> Version:
    result = run_command(f'{colmap_cmd} -h', verbose=False)
    assert result is not None
    version_line = next((line for line in result.split('\n') if line.startswith('COLMAP')), None)
    if version_line is not None:
        return Version(version_line.split(' ')[1])
    CONSOLE.print(f'[bold red]Could not find COLMAP version. Using default {default_version}')
    return Version(default_version)


def get_vocab_tree() -> Path:
    dest = Path(appdirs.user_data_dir('nerfstudio')) / 'vocab_tree.fbow'
    if dest.exists():
        return dest
    response = requests.get('https://demuc.de/colmap/vocab_tree_flickr100K_words32K.bin', stream=True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open('wb') as stream:
        size = response.headers.get('content-length')
        assert size is not None
        for block in track(response.iter_content(chunk_size=1024), total=int(size) / 1024 + 1, description='Downloading vocab tree...'):
            if block:
                stream.write(block)
                stream.flush()
    return dest


def run_colmap(image_dir: Path, colmap_dir: Path, camera_model: CameraModel,
               camera_mask_path: Optional[Path] = None, gpu: bool = True, verbose: bool = False,
               matching_method: Literal['vocab_tree', 'exhaustive', 'sequential'] = 'vocab_tree',
               refine_intrinsics: bool = True, colmap_cmd: str = 'colmap') -> None:
    version = get_colmap_version(colmap_cmd)
    database = colmap_dir / 'database.db'
    database.unlink(missing_ok=True)
    feature = f'{colmap_cmd} feature_extractor --database_path {database} --image_path {image_dir} --ImageReader.single_camera 1 --ImageReader.camera_model {camera_model.value} --SiftExtraction.use_gpu {int(gpu)}'
    if camera_mask_path is not None:
        feature += f' --ImageReader.camera_mask_path {camera_mask_path}'
    with status(msg='[bold yellow]Running COLMAP feature extractor...', spinner='moon', verbose=verbose):
        run_command(feature, verbose=verbose)
    CONSOLE.log('[bold green]:tada: Done extracting COLMAP features.')
    matching = f'{colmap_cmd} {matching_method}_matcher --database_path {database} --SiftMatching.use_gpu {int(gpu)}'
    if matching_method == 'vocab_tree':
        matching += f' --VocabTreeMatching.vocab_tree_path "{get_vocab_tree()}"'
    with status(msg='[bold yellow]Running COLMAP feature matcher...', spinner='runner', verbose=verbose):
        run_command(matching, verbose=verbose)
    CONSOLE.log('[bold green]:tada: Done matching COLMAP features.')
    sparse = colmap_dir / 'sparse'
    sparse.mkdir(parents=True, exist_ok=True)
    mapping = f'{colmap_cmd} mapper --database_path {database} --image_path {image_dir} --output_path {sparse}'
    if version >= Version('3.7'):
        mapping += ' --Mapper.ba_global_function_tolerance=1e-6'
    with status(msg='[bold yellow]Running COLMAP bundle adjustment... (This may take a while)', spinner='circle', verbose=verbose):
        run_command(mapping, verbose=verbose)
    CONSOLE.log('[bold green]:tada: Done COLMAP bundle adjustment.')
    if refine_intrinsics:
        with status(msg='[bold yellow]Refine intrinsics...', spinner='dqpb', verbose=verbose):
            run_command(f'{colmap_cmd} bundle_adjuster --input_path {sparse}/0 --output_path {sparse}/0 --BundleAdjustment.refine_principal_point 1', verbose=verbose)
        CONSOLE.log('[bold green]:tada: Done refining intrinsics.')


def parse_colmap_camera_params(camera) -> Dict[str, Any]:
    model = camera.model
    supported = ('SIMPLE_PINHOLE', 'PINHOLE', 'SIMPLE_RADIAL', 'RADIAL', 'OPENCV', 'OPENCV_FISHEYE', 'SIMPLE_RADIAL_FISHEYE', 'RADIAL_FISHEYE')
    if model not in supported:
        raise NotImplementedError(f'{model} camera model is not supported yet!')
    p = [float(v) for v in camera.params]
    fisheye = model.endswith('FISHEYE')
    shared_focal = model.startswith('SIMPLE') or model in ('RADIAL', 'RADIAL_FISHEYE')
    intrinsics = [p[0], *p[:3]] if shared_focal else p[:4]
    result = dict(w=camera.width, h=camera.height)
    result.update(zip(('fl_x', 'fl_y', 'cx', 'cy'), intrinsics))
    distortion_names = ('k1', 'k2', 'k3', 'k4') if fisheye else ('k1', 'k2', 'p1', 'p2')
    result.update(dict.fromkeys(distortion_names, 0.0))
    result.update(zip(distortion_names, p[3 if shared_focal else 4:]))
    result['camera_model'] = 'OPENCV_FISHEYE' if fisheye else 'OPENCV'
    return result


def colmap_to_json(recon_dir: Path, output_dir: Path, camera_mask_path: Optional[Path] = None,
                   image_id_to_depth_path: Optional[Dict[int, Path]] = None,
                   image_rename_map: Optional[Dict[str, str]] = None, ply_filename='sparse_pc.ply',
                   keep_original_world_coordinate: bool = False, use_single_camera_mode: bool = True) -> int:
    cameras = read_cameras_binary(recon_dir / 'cameras.bin')
    images = read_images_binary(recon_dir / 'images.bin')
    if set(cameras) == {1}:
        document = parse_colmap_camera_params(cameras[1])
    else:
        CONSOLE.print(f'[bold yellow]Warning: More than one camera is found in {recon_dir}')
        print(cameras)
        document = {}
        use_single_camera_mode = False
    # World coordinates map (x, y, z) to (x, z, -y); camera Y and Z flip separately.
    world = np.array([[1., 0., 0., 0.], [0., 0., 1., 0.], [0., -1., 0., 0.], [0., 0., 0., 1.]])
    frames = []
    for ident, im in images.items():
        pose = np.eye(4)
        pose[:3, :3], pose[:3, 3] = qvec2rotmat(im.qvec), im.tvec.reshape(3)
        pose = np.linalg.inv(pose) @ np.diag([1, -1, -1, 1])
        if not keep_original_world_coordinate:
            pose = world @ pose
        name = im.name if image_rename_map is None else image_rename_map[im.name]
        frame = dict(file_path=Path(f'./images/{name}').as_posix(), transform_matrix=pose.tolist(), colmap_im_id=ident)
        if camera_mask_path is not None:
            frame['mask_path'] = camera_mask_path.relative_to(camera_mask_path.parent.parent).as_posix()
        if image_id_to_depth_path is not None:
            depth = image_id_to_depth_path[ident]
            frame['depth_file_path'] = str(depth.relative_to(depth.parent.parent))
        if not use_single_camera_mode:
            frame.update(parse_colmap_camera_params(cameras[im.camera_id]))
        frames.append(frame)
    document['frames'] = frames
    transform = None if keep_original_world_coordinate else world[:3]
    if transform is not None:
        document['applied_transform'] = transform.tolist()
    assert ply_filename.endswith('.ply'), f"ply_filename: {ply_filename} does not end with '.ply'"
    create_ply_from_colmap(ply_filename, recon_dir, output_dir, None if transform is None else torch.tensor(transform, dtype=torch.float32))
    document['ply_file_path'] = ply_filename
    with (output_dir / 'transforms.json').open('w', encoding='utf-8') as stream:
        json.dump(document, stream, indent=4)
    return len(frames)


def create_sfm_depth(recon_dir: Path, output_dir: Path, verbose: bool = True,
                     depth_scale_to_integer_factor: float = 1000.0, min_depth: float = 0.001,
                     max_depth: float = 10000, max_repoj_err: float = 2.5, min_n_visible: int = 2,
                     include_depth_debug: bool = False, input_images_dir: Optional[Path] = None) -> Dict[int, Path]:
    points = read_points3D_binary(recon_dir / 'points3D.bin')
    cameras = read_cameras_binary(recon_dir / 'cameras.bin')
    images = read_images_binary(recon_dir / 'images.bin')
    width, height = cameras[1].width, cameras[1].height
    iterator = images.items()
    if verbose:
        iterator = track(iterator, total=len(images), description='Creating depth maps ...')
    paths = {}
    for ident, im in iterator:
        observed = [(points[pid], xy) for pid, xy in zip(im.point3D_ids, im.xys) if pid != -1]
        xyz = np.asarray([p.xyz for p, _ in observed])
        uv = np.asarray([xy for _, xy in observed]).reshape(-1, 2)
        z = xyz @ qvec2rotmat(im.qvec)[2] + im.tvec[-1]
        good = (z >= min_depth) & (z <= max_depth)
        good &= np.asarray([p.error <= max_repoj_err and len(p.image_ids) >= min_n_visible for p, _ in observed], dtype=bool)
        good &= (uv[:, 0] >= 0) & (uv[:, 0] < width) & (uv[:, 1] >= 0) & (uv[:, 1] < height)
        pixels = uv[good].astype(int)
        depth = np.zeros((height, width), dtype=np.float32)
        depth[pixels[:, 1], pixels[:, 0]] = z[good]
        dest = output_dir / str(im.name)
        if dest.suffix == '.jpg':
            dest = dest.with_suffix('.png')
        cv2.imwrite(str(dest), (depth * depth_scale_to_integer_factor).astype(np.uint16))
        paths[ident] = dest
        if include_depth_debug:
            assert input_images_dir is not None, 'Need explicit input_images_dir for debug images'
            assert input_images_dir.exists(), input_images_dir
            colored = colormaps.apply_depth_colormap(torch.from_numpy(depth.reshape(-1, 1))).numpy().reshape(height, width, 3) * 255
            debug = cv2.imread(str(input_images_dir / im.name)) * .3 + .7 + colored
            dest = output_dir / 'debug_depth' / (str(im.name) + '.debug.jpg')
            dest.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(dest), debug.astype(np.uint8))
    return paths


def get_matching_summary(num_initial_frames: int, num_matched_frames: int) -> str:
    ratio = num_matched_frames / num_initial_frames
    if ratio == 1:
        return '[bold green]COLMAP found poses for all images, CONGRATS!'
    if ratio < .4:
        return f'[bold red]COLMAP only found poses for {ratio * 100:.2f}% of the images. This is low.\nThis can be caused by a variety of reasons, such poor scene coverage, blurry images, or large exposure changes.'
    if ratio < .8:
        return f"[bold yellow]COLMAP only found poses for {ratio * 100:.2f}% of the images.\nThis isn't great, but may be ok.\nMissing poses can be caused by a variety of reasons, such poor scene coverage, blurry images, or large exposure changes."
    return f'[bold green]COLMAP found poses for {ratio * 100:.2f}% of the images.'


def create_ply_from_colmap(filename: str, recon_dir: Path, output_dir: Path,
                           applied_transform: Union[torch.Tensor, None]) -> None:
    if (recon_dir / 'points3D.bin').exists():
        cloud = read_points3D_binary(recon_dir / 'points3D.bin')
    elif (recon_dir / 'points3D.txt').exists():
        cloud = read_points3D_text(recon_dir / 'points3D.txt')
    else:
        raise ValueError(f'Could not find points3D.txt or points3D.bin in {recon_dir}')
    positions = torch.tensor(np.asarray([p.xyz for p in cloud.values()], dtype=np.float32))
    if applied_transform is not None:
        assert applied_transform.shape == (3, 4)
        positions = positions @ applied_transform[:, :3].T + applied_transform[:, 3]
    with (output_dir / filename).open('w') as stream:
        stream.write(f'ply\nformat ascii 1.0\nelement vertex {len(positions)}\n')
        for field in ('x', 'y', 'z'):
            stream.write(f'property float {field}\n')
        for field in ('red', 'green', 'blue'):
            stream.write(f'property uint8 {field}\n')
        stream.write('end_header\n')
        for position, point in zip(positions, cloud.values()):
            stream.write(' '.join(format(v, '8f') for v in position) + ' ' + ' '.join(str(v) for v in np.asarray(point.rgb, dtype=np.uint8)) + '\n')
