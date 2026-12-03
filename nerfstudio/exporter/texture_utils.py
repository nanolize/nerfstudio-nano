from __future__ import annotations
import math
from pathlib import Path
from typing import Literal, Optional, Tuple, Union
import mediapy as media
import numpy as np
import torch
import xatlas
from jaxtyping import Float
from torch import Tensor
from nerfstudio.cameras.rays import RayBundle
from nerfstudio.exporter.exporter_utils import Mesh
from nerfstudio.pipelines.base_pipeline import Pipeline
from nerfstudio.utils.rich_utils import CONSOLE, get_progress
TORCH_DEVICE = Union[torch.device, str]


def get_parallelogram_area(p: Float[Tensor, '*bs 2'], v0: Float[Tensor, '*bs 2'], v1: Float[Tensor, '*bs 2']) -> Float[Tensor, '*bs']:
    a, b = p - v0, v1 - v0
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def get_texture_image(num_pixels_w: int, num_pixels_h: int, device: TORCH_DEVICE) -> Tuple[Float[Tensor, 'num_pixels_h num_pixels_w 2'], Float[Tensor, 'num_pixels_h num_pixels_w 2']]:
    sizes = (num_pixels_w, num_pixels_h)
    indices = torch.stack(torch.meshgrid(*(torch.arange(n, device=device) for n in sizes), indexing='xy'), -1)
    coords = torch.stack(torch.meshgrid(*(torch.linspace(0.5 / n, 1 - 0.5 / n, n, device=device) for n in sizes), indexing='xy'), -1)
    return coords, indices


def _barycentric(point, triangles):
    a, b, c = triangles.unbind(-2)
    area = get_parallelogram_area(c, a, b)
    return torch.stack([get_parallelogram_area(point, b, c), get_parallelogram_area(point, c, a), get_parallelogram_area(point, a, b)], -1) / area[..., None]


def _interpolate(vertices, normals, faces, indices, weights):
    selected = faces[indices]
    origins = (vertices[selected] * weights[..., None]).sum(-2).float()
    directions = -(normals[selected] * weights[..., None]).sum(-2).float()
    return origins, torch.nn.functional.normalize(directions, dim=-1)


def unwrap_mesh_per_uv_triangle(vertices: Float[Tensor, 'num_verts 3'], faces: Float[Tensor, 'num_faces 3'], vertex_normals: Float[Tensor, 'num_verts 3'], px_per_uv_triangle: int) -> Tuple[Float[Tensor, 'num_faces 3 2'], Float[Tensor, 'num_pixels num_pixels 3'], Float[Tensor, 'num_pixels num_pixels num_pixels']]:
    assert len(vertices) == len(vertex_normals), 'Number of vertices and vertex normals must be equal'
    n = px_per_uv_triangle
    squares = math.ceil(len(faces) / 2)
    columns = math.ceil(math.sqrt(squares))
    rows = math.ceil(squares / columns)
    width, height = columns * (n + 3), rows * n
    device = vertices.device
    pixel = torch.tensor([1 / width, 1 / height], device=device)
    cell = torch.tensor([(n + 3) / width, n / height], device=device)
    factor = (n - 1) / n
    first = torch.tensor([[0, 0], [n / width, 0], [0, n / height]], device=device) * factor + pixel / 2
    second = (torch.tensor([[(n + 3) / width, n / height], [3 / width, n / height], [(n + 3) / width, 0]], device=device) - cell) * factor + cell - pixel / 2
    offsets = torch.stack(torch.meshgrid(torch.arange(columns, device=device), torch.arange(rows, device=device), indexing='xy'), -1) * cell
    uv = (torch.stack((first, second)).reshape(1, 1, 6, 2) + offsets[:, :, None]).reshape(-1, 3, 2)[:len(faces)]
    points, pixels = get_texture_image(width, height, device)
    x, y = pixels.unbind(-1)
    cell_index = y.div(n, rounding_mode='floor') * columns + x.div(n + 3, rounding_mode='floor')
    lower = (x % (n + 3) + y % n) >= n + 1
    indices = (cell_index * 2 + lower).clamp(0, len(faces) - 1)
    weights = _barycentric(points, uv[indices])
    origins, directions = _interpolate(vertices, vertex_normals, faces, indices, weights)
    return uv, origins, directions


def unwrap_mesh_with_xatlas(vertices: Float[Tensor, 'num_verts 3'], faces: Float[Tensor, 'num_faces 3 torch.long'], vertex_normals: Float[Tensor, 'num_verts 3'], num_pixels_per_side=1024, num_faces_per_barycentric_chunk=10) -> Tuple[Float[Tensor, 'num_faces 3 2'], Float[Tensor, 'num_pixels num_pixels 3'], Float[Tensor, 'num_pixels num_pixels num_pixels']]:
    _, indices, coords = xatlas.parametrize(vertices.cpu().numpy(), faces.cpu().numpy(), vertex_normals.cpu().numpy())
    uv = torch.from_numpy(coords[indices]).to(vertices.device)
    points, _ = get_texture_image(num_pixels_per_side, num_pixels_per_side, vertices.device)
    flat = points.reshape(1, -1, 2)
    best_distance = torch.full_like(flat[0, :, 0], torch.finfo(torch.float32).max)
    best_triangle = torch.zeros_like(best_distance, dtype=torch.long)
    best_weights = torch.zeros((*best_distance.shape, 3), device=vertices.device)
    progress = get_progress('Chunking faces for rasterization')
    with progress:
        for chunk in progress.track(range(len(uv) // num_faces_per_barycentric_chunk)):
            start = chunk * num_faces_per_barycentric_chunk
            weights = _barycentric(flat, uv[start:start + num_faces_per_barycentric_chunk, None])
            distance, closest = weights.abs().sum(-1).min(0)
            improve = distance < best_distance
            best_distance = torch.where(improve, distance, best_distance)
            best_triangle = torch.where(improve, closest + start, best_triangle)
            selected = weights[closest, torch.arange(flat.shape[1], device=vertices.device)]
            best_weights = torch.where(improve[:, None], selected, best_weights)
    origins, directions = _interpolate(vertices, vertex_normals, faces, best_triangle, best_weights)
    shape = (num_pixels_per_side, num_pixels_per_side, 3)
    return uv, origins.reshape(shape), directions.reshape(shape)


def export_textured_mesh(mesh: Mesh, pipeline: Pipeline, output_dir: Path, px_per_uv_triangle: Optional[int], unwrap_method: Literal['xatlas', 'custom'] = 'xatlas', raylen_method: Literal['edge', 'none'] = 'edge', num_pixels_per_side=1024) -> None:
    vertices, faces, normals = [x.to(pipeline.device) for x in (mesh.vertices, mesh.faces, mesh.normals)]
    summary = [f'Unwrapped mesh using {unwrap_method} method.', f'Mesh has {len(vertices)} vertices and {len(faces)} faces.']
    if unwrap_method == 'xatlas':
        CONSOLE.print('Unwrapping mesh with xatlas method... this may take a while.')
        uv, origins, directions = unwrap_mesh_with_xatlas(vertices, faces, normals, num_pixels_per_side=num_pixels_per_side)
    elif unwrap_method == 'custom':
        CONSOLE.print('Unwrapping mesh with custom method...')
        assert px_per_uv_triangle is not None
        uv, origins, directions = unwrap_mesh_per_uv_triangle(vertices, faces, normals, px_per_uv_triangle)
    else:
        raise ValueError(f'Unwrap method {unwrap_method} not supported.')
    print('\033[A\033[A')
    CONSOLE.print(f'[bold green]:white_check_mark: Unwrapped mesh with {unwrap_method} method')
    if raylen_method == 'edge':
        length = (vertices[faces[:, 1]] - vertices[faces[:, 0]]).norm(dim=-1).mean().float() * 2
    elif raylen_method == 'none':
        length = 0.0
    else:
        raise ValueError(f'Ray length method {raylen_method} not supported.')
    summary.append(f'Length of rendered rays to compute texture values: {length}')
    one, zero = torch.ones_like(origins[..., :1]), torch.zeros_like(origins[..., :1])
    rays = RayBundle(origins=origins - length * 0.5 * directions, directions=directions, pixel_area=one, camera_indices=zero, nears=zero.clone(), fars=one * length, metadata={'directions_norm': one.clone()})
    CONSOLE.print('Creating texture image by rendering with NeRF...')
    with torch.no_grad():
        outputs = pipeline.model.get_outputs_for_camera_ray_bundle(rays)
    texture = pipeline.model.get_rgba_image(outputs, 'rgb')[..., :3].cpu().numpy()
    media.write_image(str(output_dir / 'material_0.png'), texture)
    CONSOLE.print('Writing relevant OBJ information to files...')
    material = ['# Generated with nerfstudio', 'newmtl material_0', 'Ka 1.000 1.000 1.000', 'Kd 1.000 1.000 1.000', 'Ks 0.000 0.000 0.000', 'd 1.0', 'illum 2', 'Ns 1.00000000', 'map_Kd material_0.png']
    (output_dir / 'material_0.mtl').write_text('\n'.join(material) + '\n', encoding='utf-8')
    vertices, faces, normals, uv = [x.cpu().numpy() for x in (vertices, faces, normals, uv)]
    with (output_dir / 'mesh.obj').open('w', encoding='utf-8') as output:
        output.write('# Generated with nerfstudio\nmtllib material_0.mtl\nusemtl material_0\n')
        progress = get_progress('Writing vertices to file', suffix='lines-per-sec')
        with progress:
            for row in progress.track(vertices):
                output.write(f'v {row[0]} {row[1]} {row[2]}\n')
        progress = get_progress('Writing texture coordinates to file', suffix='lines-per-sec')
        with progress:
            for face_uv in progress.track(uv):
                for u, v in face_uv:
                    output.write(f'vt {u} {1.0 - v}\n')
        progress = get_progress('Writing vertex normals to file', suffix='lines-per-sec')
        with progress:
            for row in progress.track(normals):
                output.write(f'vn {row[0]} {row[1]} {row[2]}\n')
        progress = get_progress('Writing faces to file', suffix='lines-per-sec')
        with progress:
            for index in progress.track(range(len(faces))):
                references = [f'{v + 1}/{index * 3 + corner + 1}/{v + 1}' for corner, v in enumerate(faces[index])]
                output.write('f ' + ' '.join(references) + '\n')
    summary.extend([f"OBJ file saved to {output_dir / 'mesh.obj'}", f"MTL file saved to {output_dir / 'material_0.mtl'}", f"Texture image saved to {output_dir / 'material_0.png'} with resolution {texture.shape[1]}x{texture.shape[0]} (WxH)"])
    CONSOLE.rule('[bold green]:tada: :tada: :tada: All DONE :tada: :tada: :tada:')
    for message in summary:
        CONSOLE.print(message, justify='center')
    CONSOLE.rule()
