from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple, Union
import numpy as np
import pymeshlab
import torch
import torch.nn.functional as F
from jaxtyping import Bool, Float
from skimage import measure
from torch import Tensor
from nerfstudio.exporter.exporter_utils import Mesh, render_trajectory
from nerfstudio.pipelines.base_pipeline import Pipeline
from nerfstudio.utils.rich_utils import CONSOLE
TORCH_DEVICE = Union[torch.device, str]


@dataclass
class TSDF:
    voxel_coords: Float[Tensor, '3 xdim ydim zdim']
    values: Float[Tensor, 'xdim ydim zdim']
    weights: Float[Tensor, 'xdim ydim zdim']
    colors: Float[Tensor, 'xdim ydim zdim 3']
    voxel_size: Float[Tensor, '3']
    origin: Float[Tensor, '3']
    truncation_margin: float = 5.0

    def to(self, device: TORCH_DEVICE):
        for name in ('voxel_coords', 'values', 'weights', 'colors', 'voxel_size', 'origin'):
            setattr(self, name, getattr(self, name).to(device))
        return self

    @property
    def device(self) -> TORCH_DEVICE:
        return self.voxel_coords.device

    @property
    def truncation(self) -> float:
        return self.truncation_margin * self.voxel_size[0].item()

    @staticmethod
    def from_aabb(aabb: Float[Tensor, '2 3'], volume_dims: Float[Tensor, '3']):
        shape = volume_dims.tolist()
        spacing = (aabb[1] - aabb[0]) / volume_dims
        axes = [torch.arange(size) for size in shape]
        coords = torch.stack(torch.meshgrid(*axes, indexing='ij')) * spacing[:, None, None, None] + aabb[0, :, None, None, None]
        return TSDF(coords, -torch.ones(shape), torch.zeros(shape), torch.zeros(shape + [3]), spacing, aabb[0])

    def get_mesh(self) -> Mesh:
        v, f, n, _ = measure.marching_cubes(self.values.clamp(-1, 1).cpu().numpy(), level=0, allow_degenerate=False)
        indices = np.round(v).astype(int).T
        colors = self.colors[tuple(indices)]
        vertices, faces, normals = [torch.from_numpy(a.copy()).to(self.values.device) for a in (v, f, n)]
        return Mesh(vertices * self.voxel_size[None] + self.origin[None], faces, normals, colors)

    @classmethod
    def export_mesh(cls, mesh: Mesh, filename: str) -> None:
        assert mesh.colors is not None
        colors = mesh.colors.cpu().numpy().astype('float64')
        colors = np.column_stack((colors, np.ones(len(colors))))
        model = pymeshlab.Mesh(vertex_matrix=mesh.vertices.cpu().numpy().astype('float64'), face_matrix=mesh.faces.cpu().numpy().astype('int32'), v_normals_matrix=mesh.normals.cpu().numpy().astype('float64'), v_color_matrix=colors)
        meshes = pymeshlab.MeshSet()
        meshes.add_mesh(model, 'mesh')
        meshes.save_current_mesh(filename)

    def integrate_tsdf(self, c2w: Float[Tensor, 'batch 4 4'], K: Float[Tensor, 'batch 3 3'], depth_images: Float[Tensor, 'batch 1 height width'], color_images: Optional[Float[Tensor, 'batch 3 height width']] = None, mask_images: Optional[Bool[Tensor, 'batch 1 height width']] = None) -> None:
        if mask_images is not None:
            raise NotImplementedError('Mask images are not supported yet.')
        xyz = self.voxel_coords.reshape(3, -1)
        homogeneous = torch.cat((xyz, torch.ones_like(xyz[:1])))
        camera = torch.inverse(c2w) @ homogeneous[None].expand(len(c2w), -1, -1)
        camera[:, 1:3] *= -1
        distance = camera[:, :3].square().sum(1, keepdim=True).sqrt()
        pixel = (K @ (camera[:, :3] / camera[:, 2:3]))[:, :2].transpose(1, 2)
        size = torch.tensor([depth_images.shape[-1], depth_images.shape[-2]], device=self.device)
        grid = (pixel * 2 / size - 1)[:, None]
        depth = F.grid_sample(depth_images, grid, mode='nearest', padding_mode='zeros', align_corners=False).squeeze(2)
        colors = None if color_images is None else F.grid_sample(color_images, grid, mode='nearest', padding_mode='zeros', align_corners=False).squeeze(2)
        delta = depth - distance
        samples = (delta / self.truncation).clamp(-1, 1)
        valid = (distance > 0) & (depth > 0) & (delta > -self.truncation)
        for index in range(len(c2w)):
            mask = valid[index].reshape(self.values.shape)
            weights = self.weights[mask]
            denominator = weights + 1
            self.values[mask] = (self.values[mask] * weights + samples[index][valid[index]]) / denominator
            self.weights[mask] = denominator.clamp(max=1)
            if colors is not None:
                observed = colors[index][:, valid[index, 0]].T
                self.colors[mask] = (self.colors[mask] * weights[:, None] + observed) / denominator[:, None]


def export_tsdf_mesh(pipeline: Pipeline, output_dir: Path, downscale_factor: int = 2, depth_output_name: str = 'depth', rgb_output_name: str = 'rgb', resolution: Union[int, List[int]] = field(default_factory=lambda: [256, 256, 256]), batch_size: int = 10, use_bounding_box: bool = True, bounding_box_min: Tuple[float, float, float] = (-1.0, -1.0, -1.0), bounding_box_max: Tuple[float, float, float] = (1.0, 1.0, 1.0), refine_mesh_using_initial_aabb_estimate: bool = False, refinement_epsilon: float = 1e-2) -> None:
    assert pipeline.datamanager.train_dataset is not None
    data = pipeline.datamanager.train_dataset._dataparser_outputs
    bounds = torch.tensor([bounding_box_min, bounding_box_max]) if use_bounding_box else data.scene_box.aabb
    if not isinstance(resolution, (int, list)):
        raise ValueError('Resolution must be an int or a list.')
    shape = torch.tensor([resolution] * 3 if isinstance(resolution, int) else resolution)
    volume = TSDF.from_aabb(bounds, shape).to(pipeline.device)
    cameras = data.cameras
    rgb, depth = render_trajectory(pipeline, cameras, rgb_output_name=rgb_output_name, depth_output_name=depth_output_name, rendered_resolution_scaling_factor=1 / downscale_factor, disable_distortion=True, return_rgba_images=True)
    poses = cameras.camera_to_worlds.to(pipeline.device)
    poses = torch.cat((poses, torch.zeros(len(poses), 1, 4, device=pipeline.device)), 1)
    poses[:, 3, 3] = 1
    intrinsics = cameras.get_intrinsics_matrices().to(pipeline.device)
    rgb = torch.tensor(np.array([image[..., :3] for image in rgb]), device=pipeline.device).permute(0, 3, 1, 2)
    depth = torch.tensor(np.array(depth), device=pipeline.device).permute(0, 3, 1, 2)
    for iteration in range(2 if refine_mesh_using_initial_aabb_estimate else 1):
        if iteration:
            CONSOLE.print('Refining the TSDF based on the Mesh AABB')
            bounds = torch.stack((mesh.vertices.min(0).values - refinement_epsilon, mesh.vertices.max(0).values + refinement_epsilon)).cpu()
            volume = TSDF.from_aabb(bounds, shape).to(pipeline.device)
        CONSOLE.print('Integrating the updated TSDF' if iteration else 'Integrating the TSDF')
        for start in range(0, len(poses), batch_size):
            section = slice(start, start + batch_size)
            volume.integrate_tsdf(poses[section], intrinsics[section], depth[section], color_images=rgb[section])
        CONSOLE.print('Computing the updated Mesh' if iteration else 'Computing Mesh')
        mesh = volume.get_mesh()
    CONSOLE.print('Saving TSDF Mesh')
    volume.export_mesh(mesh, filename=str(output_dir / 'tsdf_mesh.ply'))
