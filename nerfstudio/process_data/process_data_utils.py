import math
import random
import re
import shutil
from collections import OrderedDict
from enum import Enum
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import imageio
import numpy as np

from nerfstudio.utils.rich_utils import CONSOLE, status
from nerfstudio.utils.scripts import run_command

POLYCAM_UPSCALING_TIMES = 2
ALLOWED_RAW_EXTS = ['.cr2']
RAW_CONVERTED_SUFFIX = '.jpg'


class CameraModel(Enum):
    OPENCV = 'OPENCV'
    OPENCV_FISHEYE = 'OPENCV_FISHEYE'
    EQUIRECTANGULAR = 'EQUIRECTANGULAR'
    PINHOLE = 'PINHOLE'
    SIMPLE_PINHOLE = 'SIMPLE_PINHOLE'


CAMERA_MODELS = dict(zip(('perspective', 'fisheye', 'equirectangular', 'pinhole', 'simple_pinhole'), CameraModel))


def list_images(data: Path, recursive=True):
    extensions = {'.jpg', '.jpeg', '.png', '.tif', '.tiff', *ALLOWED_RAW_EXTS}
    return sorted(p for p in data.glob('**/[!.]*' if recursive else '[!.]*') if p.suffix.lower() in extensions)


def get_image_filenames(directory: Path, max_num_images=-1):
    files = list_images(directory)
    n = len(files)
    if max_num_images != -1 and n > max_num_images:
        files = [files[i] for i in np.linspace(0, n - 1, max_num_images).round().astype(int)]
    return files, n


def get_num_frames_in_video(video: Path):
    answer = run_command(f'ffprobe -v error -select_streams v:0 -count_packets -show_entries stream=nb_read_packets -of csv=p=0 "{video}"')
    assert answer is not None
    match = re.search(r'\d+', answer)
    assert match is not None
    return int(match.group())


def _levels(directory, count, clear=False):
    paths = [Path(f'{directory}_{2 ** level}') if level else directory for level in range(count + 1)]
    for p in paths:
        if clear:
            shutil.rmtree(p, ignore_errors=True)
        p.mkdir(parents=True, exist_ok=True)
    return paths


def _scale_graph(count, nearest=False):
    labels = ''.join(f'[t{i}]' for i in range(count + 1))
    flags = ':flags=neighbor' if nearest else ''
    branches = ';'.join(f'[t{i}]scale=iw/{2**i}:ih/{2**i}{flags}[out{i}]' for i in range(count + 1))
    return f'split={count + 1}{labels};{branches}'


def _crop_filter(crop):
    top, bottom, left, right = crop
    return f'crop=w=iw*{1-left-right}:h=ih*{1-top-bottom}:x=iw*{left}:y=ih*{top}'


def convert_video_to_images(
    video_path: Path, image_dir: Path, num_frames_target: int, num_downscales: int,
    crop_factor: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0),
    verbose: bool = False, image_prefix: str = 'frame_', keep_image_dir: bool = False,
    random_seed: Optional[int] = None,
) -> Tuple[List[str], int]:
    if not keep_image_dir:
        for level in range(num_downscales + 1):
            shutil.rmtree(image_dir if level == 0 else f'{image_dir}_{2**level}', ignore_errors=True)
    image_dir.mkdir(parents=True, exist_ok=True)
    error = None
    if any(c < 0 or c > 1 for c in crop_factor):
        error = '[bold red]Error: Invalid crop factor. All crops must be in [0,1].'
    elif video_path.is_dir():
        error = f'[bold red]Error: Video path is a directory, not a path: {video_path}'
    elif not video_path.exists():
        error = f'[bold red]Error: Video does not exist: {video_path}'
    if error:
        CONSOLE.print(error)
        raise SystemExit(1)
    with status(msg='Converting video to images...', spinner='bouncingBall', verbose=verbose):
        total = get_num_frames_in_video(video_path)
        if total == 0:
            CONSOLE.print(f'[bold red]Error: Video has no frames: {video_path}')
            raise SystemExit(1)
        CONSOLE.print('Number of frames in video:', total)
        destinations = _levels(image_dir, num_downscales)
        interval = total // num_frames_target
        command = f'ffmpeg -i "{video_path}" -vsync vfr'
        if random_seed:
            random.seed(random_seed)
            indices = sorted(random.sample(range(total), num_frames_target))
            selection = "select='" + '+'.join(f'eq(n\\,{i})' for i in indices) + "',setpts=N/TB,"
            CONSOLE.print(f'Extracting {num_frames_target} frames using seed {random_seed} random selection.')
        elif interval > 1:
            selection = f'thumbnail={interval},setpts=N/TB,'
            CONSOLE.print(f'Extracting {math.ceil(total / interval)} frames in evenly spaced intervals')
        else:
            selection = ''
            command += ' -pix_fmt bgr8'
            CONSOLE.print("[bold red]Can't satisfy requested number of frames. Extracting all frames.")
        crop = _crop_filter(crop_factor) + ',' if any(crop_factor) else ''
        command += f' -filter_complex "{selection}{crop}{_scale_graph(num_downscales)}"'
        for i, folder in enumerate(destinations):
            command += f' -map "[out{i}]" "{folder / (image_prefix + "%05d.png")}"'
        run_command(command, verbose=verbose)
        count = len(list(image_dir.glob('*.png')))
        CONSOLE.log('[bold green]:tada: Done converting video to images.')
        return [f'Starting with {total} video frames', f"We extracted {count} images with prefix '{image_prefix}'"], count


def copy_images_list(image_paths, image_dir: Path, num_downscales: int, image_prefix='frame_',
                     crop_border_pixels=None, crop_factor=(0.0, 0.0, 0.0, 0.0), verbose=False,
                     keep_image_dir=False, upscale_factor=None, nearest_neighbor=False, same_dimensions=True):
    clear = image_dir.is_dir() and bool(image_paths) and not keep_image_dir and image_dir != image_paths[0].parent
    directories = _levels(image_dir, num_downscales, clear)
    outputs = []
    for i, source in enumerate(image_paths, 1):
        if verbose:
            CONSOLE.log(f'Copying image {i} of {len(image_paths)}...')
        dest = image_dir / f'{image_prefix}{i:05d}{source.suffix}'
        try:
            if source.suffix.lower() in ALLOWED_RAW_EXTS:
                try:
                    import rawpy
                except ImportError:
                    import newrawpy as rawpy
                dest = dest.with_suffix(RAW_CONVERTED_SUFFIX)
                with rawpy.imread(str(source)) as raw:
                    imageio.imsave(dest, raw.postprocess())
                image_paths[i - 1] = dest
            elif same_dimensions:
                shutil.copy(source, dest)
            else:
                command = f'ffmpeg -y -i {source} -metadata:s:v:0 rotate=0 {dest}'
                if verbose:
                    CONSOLE.log(f'... {command}')
                run_command(command, verbose=verbose)
        except shutil.SameFileError:
            pass
        outputs.append(dest)
    crop = ''
    if crop_border_pixels is not None:
        crop = f'crop=iw-{2*crop_border_pixels}:ih-{2*crop_border_pixels}'
    elif any(crop_factor):
        crop = _crop_filter(crop_factor)
    if crop:
        crop += '[cropped];[cropped]'
    prefix = '[0:v]'
    if upscale_factor is not None:
        prefix += f'scale=iw*{upscale_factor}:ih*{upscale_factor}:flags=neighbor[upscaled];[upscaled]'
    for i in range(1, (1 if same_dimensions else len(image_paths)) + 1):
        name = image_prefix + ('%05d' if same_dimensions else f'{i:05d}') + outputs[0].suffix
        command = f'ffmpeg -y -noautorotate -i "{image_dir / name}"  -filter_complex "{prefix}{crop}{_scale_graph(num_downscales, nearest_neighbor)}"'
        for level, directory in enumerate(directories):
            command += f' -map "[out{level}]" -q:v 2 "{directory / name}"'
        if verbose:
            CONSOLE.log(f'... {command}')
        run_command(command, verbose=verbose)
    if outputs:
        CONSOLE.log(f"[bold green]:tada: Done copying images with prefix '{image_prefix}'.")
    else:
        CONSOLE.log('[bold red]:skull: No usable images in the data folder.')
    return outputs


def copy_and_upscale_polycam_depth_maps_list(polycam_depth_image_filenames, depth_dir, num_downscales,
                                             crop_border_pixels=None, verbose=False):
    depth_dir.mkdir(parents=True, exist_ok=True)
    with status(msg='[bold yellow] Upscaling depth maps...', spinner='growVertical', verbose=verbose):
        factor = 2 ** POLYCAM_UPSCALING_TIMES
        assert isinstance(factor, int) and factor > 1
        result = copy_images_list(polycam_depth_image_filenames, depth_dir, num_downscales,
                                  crop_border_pixels=crop_border_pixels, verbose=verbose,
                                  upscale_factor=factor, nearest_neighbor=True)
    CONSOLE.log('[bold green]:tada: Done upscaling depth maps.')
    return result


def copy_images(data, image_dir, image_prefix='frame_', verbose=False, keep_image_dir=False,
                crop_factor=(0.0, 0.0, 0.0, 0.0), num_downscales=0, same_dimensions=True):
    with status(msg='[bold yellow]Copying images...', spinner='bouncingBall', verbose=verbose):
        sources = list_images(data)
        if not sources:
            CONSOLE.log('[bold red]:skull: No usable images in the data folder.')
            raise SystemExit(1)
        outputs = copy_images_list(sources, image_dir, num_downscales, image_prefix,
                                  crop_factor=crop_factor, verbose=verbose, keep_image_dir=keep_image_dir,
                                  same_dimensions=same_dimensions)
        return OrderedDict(zip(sources, outputs))


def downscale_images(image_dir, num_downscales, folder_name='images', nearest_neighbor=False, verbose=False):
    if not num_downscales:
        return 'No downscaling performed.'
    with status(msg='[bold yellow]Downscaling images...', spinner='growVertical', verbose=verbose):
        for level in range(1, num_downscales + 1):
            factor = 2 ** level
            directory = image_dir.parent / f'{folder_name}_{factor}'
            directory.mkdir(parents=True, exist_ok=True)
            for source in list_images(image_dir):
                flags = ':flags=neighbor' if nearest_neighbor else ''
                run_command(f'ffmpeg -y -noautorotate -i "{source}"  -q:v 2 -vf scale=iw/{factor}:ih/{factor}{flags}  "{directory / source.name}"', verbose=verbose)
    CONSOLE.log('[bold green]:tada: Done downscaling images.')
    labels = [f'[bold blue]{2**i}x[/bold blue]' for i in range(1, num_downscales + 1)]
    return 'We downsampled the images by ' + ', '.join(labels[:-1]) + ' and ' + labels[-1]


def find_tool_feature_matcher_combination(sfm_tool, feature_type, matcher_type):
    classical = feature_type in ('any', 'sift') and matcher_type in ('any', 'NN')
    tool = ('colmap' if classical else 'hloc') if sfm_tool == 'any' else sfm_tool
    if tool == 'colmap':
        return ('colmap', 'sift', 'NN') if classical else (None, None, None)
    if tool != 'hloc':
        return None, None, None
    feature = 'superpoint_aachen' if feature_type in ('any', 'superpoint') else feature_type
    matcher = {'any': 'superglue', 'NN': 'NN-mutual'}.get(matcher_type, matcher_type)
    return tool, feature, matcher


def generate_circle_mask(height, width, percent_radius):
    if percent_radius <= 0:
        CONSOLE.log('[bold red]:skull: The radius of the circle mask must be positive.')
        raise SystemExit(1)
    if percent_radius >= 1:
        return None
    result = np.zeros((height, width), np.uint8)
    cv2.circle(result, (width // 2, height // 2), int(percent_radius * np.hypot(width, height) / 2), 1, -1)
    return result


def generate_crop_mask(height, width, crop_factor):
    if not np.any(crop_factor):
        return None
    if any(c < 0 or c > 1 for c in crop_factor):
        CONSOLE.log('[bold red]Invalid crop percentage, must be between 0 and 1.')
        raise SystemExit(1)
    t, b, l, r = [int(v * size) for v, size in zip(crop_factor, (height, height, width, width))]
    result = np.zeros((height, width), np.uint8)
    result[t:height-b, l:width-r] = 1
    return result


def generate_mask(height, width, crop_factor, percent_radius):
    rectangular = generate_crop_mask(height, width, crop_factor)
    circular = generate_circle_mask(height, width, percent_radius)
    if rectangular is None:
        return circular
    return rectangular if circular is None else rectangular * circular


def save_mask(image_dir, num_downscales, crop_factor=(0, 0, 0, 0), percent_radius=1.0):
    height, width = cv2.imread(str(next(image_dir.glob('frame_*')))).shape[:2]
    mask = generate_mask(height, width, crop_factor, percent_radius)
    if mask is None:
        return None
    mask = mask * 255
    for level, directory in enumerate(_levels(image_dir.parent / 'masks', num_downscales)):
        scaled = mask if not level else cv2.resize(mask, (width // 2**level, height // 2**level), interpolation=cv2.INTER_NEAREST)
        cv2.imwrite(str(directory / 'mask.png'), scaled)
    CONSOLE.log(':tada: Generated and saved masks.')
    return image_dir.parent / 'masks/mask.png'
