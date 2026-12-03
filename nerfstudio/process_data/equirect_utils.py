import os
from pathlib import Path
import cv2
import numpy as np
import torch
from rich.progress import BarColumn, Progress, TaskProgressColumn, TextColumn, TimeRemainingColumn
from nerfstudio.utils.rich_utils import CONSOLE, ItersPerSecColumn


def euler_rodriguez_rotation_matrix(axis: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
    direction = axis / torch.linalg.vector_norm(axis)
    x, y, z = direction
    skew = torch.stack((x*0, -z, y, z, x*0, -x, -y, x, x*0)).reshape(3, 3)
    cosine = torch.cos(theta)
    rotation = cosine * torch.eye(3, device=axis.device) + (1-cosine) * direction[:, None] * direction[None, :] + torch.sin(theta) * skew
    return rotation.detach().cpu()


def remap_cubic(img: torch.Tensor, map_x: torch.Tensor, map_y: torch.Tensor, border_mode='border') -> torch.Tensor:
    grid = torch.stack(((map_x / img.shape[-1] + 1) * 2 - 1,
                        (map_y / img.shape[-2] + 1) * 2 - 1), -1)
    if border_mode == 'border':
        grid = grid.clamp(-1, 1)
    elif border_mode == 'wrap':
        grid = (grid + 1).remainder(2) - 1
    return torch.nn.functional.grid_sample(img, grid[None].expand(img.shape[0], -1, -1, -1), mode='bicubic', padding_mode='zeros')


def equirect2persp(img: torch.Tensor, fov: int, theta: int, phi: int, hd: int, wd: int) -> torch.Tensor:
    device = img.device
    hspan, vspan = [2 * torch.tan(torch.tensor(angle / 2, device=device).deg2rad()) for angle in (float(fov), fov * hd / wd)]
    horizontal = (torch.arange(wd, device=device) - wd/2) * hspan / wd
    vertical = -(torch.arange(hd, device=device) - hd/2) * vspan / hd
    zz, yy = torch.meshgrid(vertical, horizontal, indexing='ij')
    rays = torch.stack((torch.ones_like(yy), yy, zz), -1)
    rays = rays / rays.norm(dim=-1, keepdim=True)
    first = euler_rodriguez_rotation_matrix(torch.tensor([0., 0., 1.], device=device), torch.tensor(float(theta), device=device).deg2rad()).to(device)
    second = euler_rodriguez_rotation_matrix(first[:, 1], torch.tensor(-float(phi), device=device).deg2rad()).to(device)
    rays = rays @ first.T @ second.T
    longitude = torch.atan(rays[..., 1] / rays[..., 0])
    longitude = torch.where(rays[..., 0] > 0, longitude,
                           longitude + torch.where(rays[..., 1] > 0, torch.pi, -torch.pi))
    latitude = -torch.asin(rays[..., 2])
    height, width = img.shape[-2:]
    return remap_cubic(img, longitude / torch.pi * (width/2) + width/2,
                       latitude / torch.pi * height + height/2, border_mode='wrap')


def _crop_top(bound_arr, fov, crop_factor):
    edge = 90 - 180*crop_factor - fov/2
    for i in range(len(bound_arr)-1, -1, -1):
        value = bound_arr[i]
        if value > edge + fov/2:
            bound_arr[i] = None
        elif value > edge:
            bound_arr[i] = edge
            for j in range(i):
                bound_arr[j] -= (value-edge) / 2**(i-j)
            break
    return bound_arr


def _crop_bottom(bound_arr, fov, crop_factor):
    edge = -90 + 180*crop_factor + fov/2
    for i, value in enumerate(bound_arr):
        if value < edge - fov/2:
            bound_arr[i] = None
        elif value < edge:
            bound_arr[i] = edge
            for j in range(i+1, len(bound_arr)):
                bound_arr[j] += (edge-value) / 2**(j-i)
            break
    return bound_arr


def _crop_bound_arr_vertical(bound_arr, fov, crop_factor=(0., 0., 0., 0.)):
    if crop_factor[1] > 0:
        _crop_bottom(bound_arr, fov, crop_factor[1])
    if crop_factor[0] > 0:
        _crop_top(bound_arr, fov, crop_factor[0])
    return bound_arr


def generate_planar_projections_from_equirectangular(image_dir: Path, planar_image_size,
                                                    samples_per_im, crop_factor=(0., 0., 0., 0.)) -> Path:
    if any(c < 0 or c > 1 for c in crop_factor):
        CONSOLE.print('[bold red] Invalid crop factor. All values must be in [0,1].')
        raise SystemExit(1)
    device = torch.device('cuda')
    views = []
    fov = 110 if samples_per_im == 14 else 120
    if samples_per_im in (8, 14):
        pitches = _crop_bound_arr_vertical([-45, 0, 45], fov, crop_factor)
        intervals = (60, 90, 90) if samples_per_im == 14 else (90, 180, 180)
        for index, step in zip((1, 2, 0), intervals):
            if pitches[index] is not None:
                views.extend((yaw, pitches[index]) for yaw in np.arange(-180+360*crop_factor[3], 180-360*crop_factor[2], step))
    target = image_dir / 'planar_projections'
    target.mkdir(exist_ok=True)
    files = os.listdir(image_dir)
    with Progress(TextColumn('[bold blue]Generating Planar Images', justify='right'), BarColumn(),
                  TaskProgressColumn(show_speed=True), ItersPerSecColumn(suffix='equirect frames/s'),
                  TimeRemainingColumn(elapsed_when_finished=True, compact=True)) as progress:
        for name in progress.track(files, description='', total=len(files)):
            if name.lower().endswith(('.jpg', '.png', '.jpeg', '.tiff', '.tif')):
                image = torch.tensor(cv2.imread(str(image_dir / name)), dtype=torch.float32, device=device).permute(2, 0, 1)[None] / 255
                for i, (yaw, pitch) in enumerate(views):
                    projection = equirect2persp(image, fov, yaw, pitch, planar_image_size[1], planar_image_size[0])
                    pixels = (projection * 255).squeeze().permute(1, 2, 0).to(torch.uint8).cpu().numpy()
                    cv2.imwrite(str(target / f'{name[:-4]}_{i}.jpg'), pixels)
    return target


def compute_resolution_from_equirect(image_dir: Path, num_images):
    for name in os.listdir(image_dir):
        if name.lower().endswith(('.jpg', '.png', '.jpeg', '.tiff', '.tif')):
            shape = cv2.imread(str(image_dir / name)).shape
            side = int(np.sqrt(shape[0] * shape[1] / num_images))
            return side, side
    raise ValueError('No images found in the directory.')
