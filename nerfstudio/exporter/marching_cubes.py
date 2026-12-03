from itertools import product
from typing import Callable, List, Optional, Tuple, Union
import numpy as np
import torch
import trimesh
from jaxtyping import Bool, Float
from skimage import measure
from torch import Tensor

avg_pool_3d = torch.nn.AvgPool3d(2, stride=2)
upsample = torch.nn.Upsample(scale_factor=2, mode='nearest')


def create_point_pyramid(points: Float[Tensor, '3 height width depth']) -> List[Float[Tensor, '3 height width depth']]:
    levels = [points]
    for _ in range(3):
        levels.insert(0, avg_pool_3d(levels[0].unsqueeze(0)).squeeze(0))
    return levels


def evaluate_sdf(sdf: Callable[[Tensor], Tensor], points: Float[Tensor, 'batch 3']) -> Float[Tensor, 'batch']:
    return torch.cat([sdf(chunk) for chunk in points.split(100000)], 0)


def evaluate_multiresolution_sdf(evaluate: Callable, points_pyramid: List[Float[Tensor, '3 height width depth']], coarse_mask: Union[Bool[Tensor, '1 1 height width depth'], None], x_max: float, x_min: float, crop_n: int) -> Float[Tensor, 'batch']:
    threshold = 16 * (x_max - x_min) / crop_n
    active, values = None, None
    for level, grid in enumerate(points_pyramid):
        size = grid.shape[-1]
        points = grid.reshape(3, -1).T.contiguous()
        if active is None:
            if coarse_mask is None:
                values = evaluate(points)
            else:
                values = torch.ones_like(points[:, 1])
                valid = torch.nn.functional.grid_sample(coarse_mask, points[None, None, None])[0, 0, 0, 0] > 0
                if valid.any():
                    values[valid] = evaluate(points[valid].contiguous())
        else:
            active = active.flatten()
            if active.any():
                values[active] = evaluate(points[active].contiguous())
        if level < 3:
            shape = (1, 1, size, size, size)
            active = upsample((values.abs() < threshold).reshape(shape).float()).bool()
            values = upsample(values.reshape(shape)).flatten()
        threshold /= 2
    assert values is not None
    return values


@torch.no_grad()
def generate_mesh_with_multires_marching_cubes(geometry_callable_field: Callable, resolution: int = 512, bounding_box_min: Tuple[float, float, float] = (-1.0, -1.0, -1.0), bounding_box_max: Tuple[float, float, float] = (1.0, 1.0, 1.0), isosurface_threshold: float = 0.0, coarse_mask: Union[None, Bool[Tensor, 'height width depth']] = None) -> trimesh.Trimesh:
    assert resolution % 512 == 0, f'''resolution must be divisible by 512, got {resolution}.
        This is important because the algorithm uses a multi-resolution approach
        to evaluate the SDF where the minimum resolution is 512.'''
    mask_volume = None if coarse_mask is None else coarse_mask.permute(2, 1, 0)[None, None].cuda().float()
    count = resolution // 512
    boundaries = [np.linspace(lo, hi, count + 1) for lo, hi in zip(bounding_box_min, bounding_box_max)]
    pieces = []
    for index in product(range(count), repeat=3):
        lower = np.array([axis[i] for axis, i in zip(boundaries, index)])
        upper = np.array([axis[i + 1] for axis, i in zip(boundaries, index)])
        coords = np.stack(np.meshgrid(*(np.linspace(lo, hi, 512) for lo, hi in zip(lower, upper)), indexing='ij'))
        points = torch.tensor(coords, dtype=torch.float).cuda()
        mask = None
        if mask_volume is not None:
            mask = (torch.nn.functional.grid_sample(mask_volume, points.permute(1, 2, 3, 0)[None].cuda()) > 0).cpu().numpy()[0, 0]
        values = evaluate_multiresolution_sdf(lambda x: evaluate_sdf(geometry_callable_field, x), create_point_pyramid(points), mask_volume, upper[0], lower[0], 512).detach().cpu().numpy().reshape(512, 512, 512)
        relevant = values if mask is None else values[mask]
        if relevant.size == 0 or relevant.min() > isosurface_threshold or relevant.max() < isosurface_threshold:
            continue
        if values.min() <= isosurface_threshold <= values.max():
            vertices, faces, normals, _ = measure.marching_cubes(volume=values.astype(np.float32), level=isosurface_threshold, spacing=tuple((upper - lower) / 511), mask=mask)
            pieces.append(trimesh.Trimesh(vertices + lower, faces, normals))
    result = trimesh.util.concatenate(pieces)
    result.merge_vertices(merge_tex=True, merge_norm=True)
    return result
