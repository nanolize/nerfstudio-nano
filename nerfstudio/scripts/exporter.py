from __future__ import annotations
import json
import sys
import typing
from collections import OrderedDict
from dataclasses import dataclass, field
from importlib.metadata import version
from pathlib import Path
from typing import List, Optional, Tuple, Union
import numpy as np
import open3d as o3d
import torch
import tyro
from typing_extensions import Annotated, Literal
from nerfstudio.cameras.rays import RayBundle
from nerfstudio.data.datamanagers.base_datamanager import VanillaDataManager
from nerfstudio.data.datamanagers.parallel_datamanager import ParallelDataManager
from nerfstudio.data.scene_box import OrientedBox
from nerfstudio.exporter import texture_utils, tsdf_utils
from nerfstudio.exporter.exporter_utils import collect_camera_poses, generate_point_cloud, get_mesh_from_filename
from nerfstudio.exporter.marching_cubes import generate_mesh_with_multires_marching_cubes
from nerfstudio.models.splatfacto import SplatfactoModel
from nerfstudio.pipelines.base_pipeline import Pipeline, VanillaPipeline
from nerfstudio.utils.eval_utils import eval_setup
from nerfstudio.utils.rich_utils import CONSOLE


@dataclass
class Exporter:
    load_config: Path
    output_dir: Path

    def _pipeline(self, **kwargs):
        self.output_dir.mkdir(parents=True, exist_ok=True)
        return eval_setup(self.load_config, **kwargs)[1]


def validate_pipeline(normal_method: str, normal_output_name: str, pipeline: Pipeline) -> None:
    if normal_method != 'model_output':
        return
    CONSOLE.print('Checking that the pipeline has a normal output.')
    origins = torch.zeros(1, 3, device=pipeline.device)
    directions = torch.ones_like(origins)
    rays = RayBundle(origins=origins, directions=directions, pixel_area=torch.ones_like(origins[:, :1]), camera_indices=torch.zeros_like(origins[:, :1]), metadata={'directions_norm': torch.linalg.vector_norm(directions, dim=-1, keepdim=True)})
    outputs = pipeline.model(rays)
    if normal_output_name not in outputs:
        messages = [f"[bold yellow]Warning: Normal output '{normal_output_name}' not found in pipeline outputs.", f'Available outputs: {list(outputs.keys())}', '[bold yellow]Warning: Please train a model with normals (e.g., nerfacto with predicted normals turned on).', '[bold yellow]Warning: Or change --normal-method', '[bold yellow]Exiting early.']
        for message in messages:
            CONSOLE.print(message)
        sys.exit(1)


def _crop(config):
    values = config.obb_center, config.obb_rotation, config.obb_scale
    return OrientedBox.from_params(*values) if all(value is not None for value in values) else None


def _point_cloud(config, pipeline):
    validate_pipeline(config.normal_method, config.normal_output_name, pipeline)
    manager = pipeline.datamanager
    assert isinstance(manager, (VanillaDataManager, ParallelDataManager))
    if isinstance(manager, VanillaDataManager):
        assert manager.train_pixel_sampler is not None
        manager.train_pixel_sampler.num_rays_per_batch = config.num_rays_per_batch
    return generate_point_cloud(pipeline=pipeline, num_points=config.num_points, remove_outliers=config.remove_outliers, reorient_normals=config.reorient_normals, estimate_normals=config.normal_method == 'open3d', rgb_output_name=config.rgb_output_name, depth_output_name=config.depth_output_name, normal_output_name=config.normal_output_name if config.normal_method == 'model_output' else None, crop_obb=_crop(config), std_ratio=config.std_ratio)


def _texture(config, pipeline, filename, message='Texturing mesh with NeRF'):
    mesh = get_mesh_from_filename(str(filename), target_num_faces=config.target_num_faces)
    CONSOLE.print(message)
    texture_utils.export_textured_mesh(mesh, pipeline, config.output_dir, px_per_uv_triangle=config.px_per_uv_triangle if config.unwrap_method == 'custom' else None, unwrap_method=config.unwrap_method, num_pixels_per_side=config.num_pixels_per_side)


def _done(message):
    print('\033[A\033[A')
    CONSOLE.print('[bold green]:white_check_mark: ' + message)


@dataclass
class ExportPointCloud(Exporter):
    num_points: int = 1000000
    remove_outliers: bool = True
    reorient_normals: bool = True
    normal_method: Literal['open3d', 'model_output'] = 'model_output'
    normal_output_name: str = 'normals'
    depth_output_name: str = 'depth'
    rgb_output_name: str = 'rgb'
    obb_center: Optional[Tuple[float, float, float]] = None
    obb_rotation: Optional[Tuple[float, float, float]] = None
    obb_scale: Optional[Tuple[float, float, float]] = None
    num_rays_per_batch: int = 32768
    std_ratio: float = 10.0
    save_world_frame: bool = False

    def main(self) -> None:
        pipeline = self._pipeline()
        cloud = _point_cloud(self, pipeline)
        if self.save_world_frame:
            points = np.asarray(cloud.points)
            poses = np.tile(np.eye(4, dtype=np.float32)[None, :3], (len(points), 1, 1))
            poses[:, :3, 3] = points
            original = pipeline.datamanager.train_dataparser_outputs.transform_poses_to_original_space(torch.from_numpy(poses))
            cloud.points = o3d.utility.Vector3dVector(original[:, :3, 3].numpy())
        torch.cuda.empty_cache()
        CONSOLE.print(f'[bold green]:white_check_mark: Generated {cloud}')
        CONSOLE.print('Saving Point Cloud...')
        tensor_cloud = o3d.t.geometry.PointCloud.from_legacy(cloud)
        tensor_cloud.point.colors = (tensor_cloud.point.colors * 255).to(o3d.core.Dtype.UInt8)
        o3d.t.io.write_point_cloud(str(self.output_dir / 'point_cloud.ply'), tensor_cloud)
        _done('Saving Point Cloud')


@dataclass
class ExportTSDFMesh(Exporter):
    downscale_factor: int = 2
    depth_output_name: str = 'depth'
    rgb_output_name: str = 'rgb'
    resolution: Union[int, List[int]] = field(default_factory=lambda: [128, 128, 128])
    batch_size: int = 10
    use_bounding_box: bool = True
    bounding_box_min: Tuple[float, float, float] = (-1, -1, -1)
    bounding_box_max: Tuple[float, float, float] = (1, 1, 1)
    texture_method: Literal['tsdf', 'nerf'] = 'nerf'
    px_per_uv_triangle: int = 4
    unwrap_method: Literal['xatlas', 'custom'] = 'xatlas'
    num_pixels_per_side: int = 2048
    target_num_faces: Optional[int] = 50000
    refine_mesh_using_initial_aabb_estimate: bool = False
    refinement_epsilon: float = 1e-2

    def main(self) -> None:
        pipeline = self._pipeline()
        tsdf_utils.export_tsdf_mesh(pipeline, self.output_dir, self.downscale_factor, self.depth_output_name, self.rgb_output_name, self.resolution, self.batch_size, use_bounding_box=self.use_bounding_box, bounding_box_min=self.bounding_box_min, bounding_box_max=self.bounding_box_max, refine_mesh_using_initial_aabb_estimate=self.refine_mesh_using_initial_aabb_estimate, refinement_epsilon=self.refinement_epsilon)
        if self.texture_method == 'nerf':
            _texture(self, pipeline, self.output_dir / 'tsdf_mesh.ply')


@dataclass
class ExportPoissonMesh(Exporter):
    num_points: int = 1000000
    remove_outliers: bool = True
    reorient_normals: bool = True
    depth_output_name: str = 'depth'
    rgb_output_name: str = 'rgb'
    normal_method: Literal['open3d', 'model_output'] = 'model_output'
    normal_output_name: str = 'normals'
    save_point_cloud: bool = False
    obb_center: Optional[Tuple[float, float, float]] = None
    obb_rotation: Optional[Tuple[float, float, float]] = None
    obb_scale: Optional[Tuple[float, float, float]] = None
    num_rays_per_batch: int = 32768
    texture_method: Literal['point_cloud', 'nerf'] = 'nerf'
    px_per_uv_triangle: int = 4
    unwrap_method: Literal['xatlas', 'custom'] = 'xatlas'
    num_pixels_per_side: int = 2048
    target_num_faces: Optional[int] = 50000
    std_ratio: float = 10.0

    def main(self) -> None:
        pipeline = self._pipeline()
        cloud = _point_cloud(self, pipeline)
        torch.cuda.empty_cache()
        CONSOLE.print(f'[bold green]:white_check_mark: Generated {cloud}')
        if self.save_point_cloud:
            CONSOLE.print('Saving Point Cloud...')
            o3d.io.write_point_cloud(str(self.output_dir / 'point_cloud.ply'), cloud)
            _done('Saving Point Cloud')
        CONSOLE.print('Computing Mesh... this may take a while.')
        mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(cloud, depth=9)
        mesh.remove_vertices_by_mask(densities < np.quantile(densities, 0.1))
        _done('Computing Mesh')
        CONSOLE.print('Saving Mesh...')
        filename = self.output_dir / 'poisson_mesh.ply'
        o3d.io.write_triangle_mesh(str(filename), mesh)
        _done('Saving Mesh')
        if self.texture_method == 'nerf':
            _texture(self, pipeline, filename)


@dataclass
class ExportMarchingCubesMesh(Exporter):
    isosurface_threshold: float = 0.0
    resolution: int = 1024
    simplify_mesh: bool = False
    bounding_box_min: Tuple[float, float, float] = (-1.0, -1.0, -1.0)
    bounding_box_max: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    px_per_uv_triangle: int = 4
    unwrap_method: Literal['xatlas', 'custom'] = 'xatlas'
    num_pixels_per_side: int = 2048
    target_num_faces: Optional[int] = 50000

    def main(self) -> None:
        pipeline = self._pipeline()
        assert hasattr(pipeline.model.config, 'sdf_field'), 'Model must have an SDF field.'
        CONSOLE.print('Extracting mesh with marching cubes... which may take a while')
        assert self.resolution % 512 == 0, f'''resolution must be divisible by 512, got {self.resolution}.
        This is important because the algorithm uses a multi-resolution approach
        to evaluate the SDF where the minimum resolution is 512.'''
        mesh = generate_mesh_with_multires_marching_cubes(geometry_callable_field=lambda points: pipeline.model.field.forward_geonetwork(points)[:, 0].contiguous(), resolution=self.resolution, bounding_box_min=self.bounding_box_min, bounding_box_max=self.bounding_box_max, isosurface_threshold=self.isosurface_threshold, coarse_mask=None)
        filename = self.output_dir / 'sdf_marching_cubes_mesh.ply'
        mesh.export(filename)
        _texture(self, pipeline, filename, 'Texturing mesh with NeRF...')


@dataclass
class ExportCameraPoses(Exporter):
    def main(self) -> None:
        pipeline = self._pipeline()
        assert isinstance(pipeline, VanillaPipeline)
        poses = collect_camera_poses(pipeline)
        for name, frames in zip(('transforms_train.json', 'transforms_eval.json'), poses):
            if not len(frames):
                CONSOLE.print(f'[bold yellow]No frames found for {name}. Skipping.')
                continue
            destination = self.output_dir / name
            destination.write_text(json.dumps(frames, indent=4), encoding='UTF-8')
            CONSOLE.print(f'[bold green]:white_check_mark: Saved poses to {destination}')


@dataclass
class ExportGaussianSplat(Exporter):
    output_filename: str = 'splat.ply'
    obb_center: Optional[Tuple[float, float, float]] = None
    obb_rotation: Optional[Tuple[float, float, float]] = None
    obb_scale: Optional[Tuple[float, float, float]] = None
    ply_color_mode: Literal['sh_coeffs', 'rgb'] = 'sh_coeffs'

    @staticmethod
    def write_ply(filename: str, count: int, map_to_tensors: typing.OrderedDict[str, np.ndarray]):
        if any(array.size != count for array in map_to_tensors.values()):
            raise ValueError('Count does not match the length of all tensors')
        if any(not isinstance(array, np.ndarray) or not (array.dtype.kind == 'f' or array.dtype == np.uint8) or array.size == 0 for array in map_to_tensors.values()):
            raise ValueError('All tensors must be numpy arrays of float or uint8 type and not empty')
        with open(filename, 'wb') as output:
            header = ['ply', 'format binary_little_endian 1.0', f'comment Generated by Nerstudio {version("nerfstudio")}', 'comment Vertical Axis: z', f'element vertex {count}']
            types = []
            for name, array in map_to_tensors.items():
                floating = array.dtype.kind == 'f'
                header.append(f'property {"float" if floating else "uchar"} {name}')
                types.append((name, '<f4' if floating else 'u1'))
            output.write(('\n'.join(header) + '\nend_header\n').encode())
            records = np.empty(count, dtype=types)
            for name, array in map_to_tensors.items():
                records[name] = array.reshape(-1)
            output.write(records.tobytes())

    def main(self) -> None:
        pipeline = self._pipeline(test_mode='inference')
        model = pipeline.model
        assert isinstance(model, SplatfactoModel)
        properties = OrderedDict()
        with torch.no_grad():
            positions = model.means.cpu().numpy()
            count = len(positions)
            for axis, name in enumerate(('x', 'y', 'z')):
                properties[name] = positions[:, axis]
            for name in ('nx', 'ny', 'nz'):
                properties[name] = np.zeros(count, dtype=np.float32)
            if self.ply_color_mode == 'rgb':
                rgb = (model.colors.clone().clamp(0, 1).data.cpu().numpy() * 255).astype(np.uint8)
                for index, name in enumerate(('red', 'green', 'blue')):
                    properties[name] = rgb[:, index]
            elif self.ply_color_mode == 'sh_coeffs':
                dc = model.shs_0.contiguous().cpu().numpy()
                for index in range(dc.shape[1]):
                    properties[f'f_dc_{index}'] = dc[:, index, None]
            if model.config.sh_degree > 0:
                if self.ply_color_mode == 'rgb':
                    CONSOLE.print('Warning: model has higher level of spherical harmonics, ignoring them and only export rgb.')
                elif self.ply_color_mode == 'sh_coeffs':
                    sh = model.shs_rest.transpose(1, 2).contiguous().cpu().numpy().reshape(count, -1)
                    for index in range(sh.shape[1]):
                        properties[f'f_rest_{index}'] = sh[:, index, None]
            properties['opacity'] = model.opacities.data.cpu().numpy()
            for prefix, values, size in [('scale', model.scales, 3), ('rot', model.quats, 4)]:
                array = values.data.cpu().numpy()
                for index in range(size):
                    properties[f'{prefix}_{index}'] = array[:, index, None]
            box = _crop(self)
            if box is not None:
                keep = box.within(torch.from_numpy(positions)).numpy()
                properties = OrderedDict((name, array[keep]) for name, array in properties.items())
                count = len(properties['x'])
        keep = np.ones(count, dtype=bool)
        for name, array in properties.items():
            before = keep.sum()
            keep &= np.isfinite(array).all(axis=-1)
            removed = before - keep.sum()
            if removed > 0:
                CONSOLE.print(f'{removed} NaN/Inf elements in {name}')
        nan_count = keep.sum() - count
        low = properties['opacity'].squeeze(axis=-1) < -5.5373
        keep[low] = False
        if keep.sum() < count:
            CONSOLE.print(f'{nan_count} Gaussians have NaN/Inf and {low.sum()} have low opacity, only export {keep.sum()}/{count}')
            properties = OrderedDict((name, array[keep]) for name, array in properties.items())
            count = keep.sum()
        ExportGaussianSplat.write_ply(str(self.output_dir / self.output_filename), count, properties)


Commands = tyro.conf.FlagConversionOff[Union[
    Annotated[ExportPointCloud, tyro.conf.subcommand(name='pointcloud')],
    Annotated[ExportTSDFMesh, tyro.conf.subcommand(name='tsdf')],
    Annotated[ExportPoissonMesh, tyro.conf.subcommand(name='poisson')],
    Annotated[ExportMarchingCubesMesh, tyro.conf.subcommand(name='marching-cubes')],
    Annotated[ExportCameraPoses, tyro.conf.subcommand(name='cameras')],
    Annotated[ExportGaussianSplat, tyro.conf.subcommand(name='gaussian-splat')]]]


def entrypoint():
    tyro.extras.set_accent_color('bright_yellow')
    tyro.cli(Commands).main()


def get_parser_fn():
    return tyro.extras.get_parser(Commands)


if __name__ == '__main__':
    entrypoint()
