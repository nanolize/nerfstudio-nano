from __future__ import annotations
import sys
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple
import numpy as np
import pymeshlab
import torch
from torch import Tensor
from jaxtyping import Float
from rich.progress import BarColumn, Progress, TaskProgressColumn, TextColumn, TimeRemainingColumn
from nerfstudio.cameras.camera_optimizers import CameraOptimizer
from nerfstudio.cameras.cameras import Cameras
from nerfstudio.cameras.rays import RayBundle
from nerfstudio.data.datasets.base_dataset import InputDataset
from nerfstudio.data.scene_box import OrientedBox
from nerfstudio.pipelines.base_pipeline import Pipeline, VanillaPipeline
from nerfstudio.utils.rich_utils import CONSOLE, ItersPerSecColumn
if TYPE_CHECKING:
    import open3d as o3d


@dataclass
class Mesh:
    vertices: Float[Tensor, 'num_verts 3']
    faces: Float[Tensor, 'num_faces 3']
    normals: Float[Tensor, 'num_verts 3']
    colors: Optional[Float[Tensor, 'num_verts 3']] = None


def get_mesh_from_pymeshlab_mesh(mesh: pymeshlab.Mesh) -> Mesh:
    arrays = [mesh.vertex_matrix(), mesh.face_matrix(), mesh.vertex_normal_matrix().copy(), mesh.vertex_color_matrix()]
    tensors = [torch.from_numpy(array).to(dtype) for array, dtype in zip(arrays, (torch.float32, torch.long, torch.float32, torch.float32))]
    return Mesh(*tensors)


def get_mesh_from_filename(filename: str, target_num_faces: Optional[int] = None) -> Mesh:
    meshes = pymeshlab.MeshSet()
    meshes.load_new_mesh(filename)
    if target_num_faces is not None:
        CONSOLE.print('Running meshing decimation with quadric edge collapse')
        meshes.meshing_decimation_quadric_edge_collapse(targetfacenum=target_num_faces)
    return get_mesh_from_pymeshlab_mesh(meshes.current_mesh())


def _require_output(outputs, name, option):
    if name not in outputs:
        CONSOLE.rule('Error', style='red')
        CONSOLE.print(f'Could not find {name} in the model outputs', justify='center')
        CONSOLE.print(f'Please set --{option}_output_name to one of: {outputs.keys()}', justify='center')
        sys.exit(1)


def generate_point_cloud(pipeline: Pipeline, num_points: int = 1000000, remove_outliers: bool = True, estimate_normals: bool = False, reorient_normals: bool = False, rgb_output_name: str = 'rgb', depth_output_name: str = 'depth', normal_output_name: Optional[str] = None, crop_obb: Optional[OrientedBox] = None, std_ratio: float = 10.0) -> o3d.geometry.PointCloud:
    collected = {key: [] for key in ('positions', 'colors', 'directions', 'normals')}
    progress = Progress(TextColumn(':cloud: Computing Point Cloud :cloud:'), BarColumn(), TaskProgressColumn(show_speed=True), TimeRemainingColumn(elapsed_when_finished=True, compact=True), console=CONSOLE)
    with progress:
        task = progress.add_task('Generating Point Cloud', total=num_points)
        while not progress.finished:
            with torch.no_grad():
                rays, _ = pipeline.datamanager.next_train(0)
                assert isinstance(rays, RayBundle)
                outputs = pipeline.model(rays)
            _require_output(outputs, rgb_output_name, 'rgb')
            _require_output(outputs, depth_output_name, 'depth')
            rgba = pipeline.model.get_rgba_image(outputs, rgb_output_name)
            normal = None
            if normal_output_name is not None:
                _require_output(outputs, normal_output_name, 'normal')
                normal = outputs[normal_output_name]
                assert normal.min() >= 0 and normal.max() <= 1, 'Normal values from method output must be in [0, 1]'
                normal = 2 * normal - 1
            positions = rays.origins + rays.directions * outputs[depth_output_name]
            keep = rgba[..., -1] > 0.5
            positions, rgb, directions = positions[keep], rgba[keep][..., :3], rays.directions[keep]
            normal = None if normal is None else normal[keep]
            if crop_obb is not None:
                keep = crop_obb.within(positions)
                positions, rgb, directions = positions[keep], rgb[keep], directions[keep]
                normal = None if normal is None else normal[keep]
            for name, values in [('positions', positions), ('colors', rgb), ('directions', directions), ('normals', normal)]:
                if values is not None:
                    collected[name].append(values)
            progress.advance(task, len(positions))
    import open3d as o3d
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(torch.cat(collected['positions']).double().cpu().numpy())
    cloud.colors = o3d.utility.Vector3dVector(torch.cat(collected['colors']).double().cpu().numpy())
    directions = torch.cat(collected['directions']).cpu()
    indices = None
    if remove_outliers:
        CONSOLE.print('Cleaning Point Cloud')
        cloud, indices = cloud.remove_statistical_outlier(nb_neighbors=20, std_ratio=std_ratio)
        print('\033[A\033[A')
        CONSOLE.print('[bold green]:white_check_mark: Cleaning Point Cloud')
        if indices is not None:
            directions = directions[indices]
    if estimate_normals:
        if normal_output_name is not None:
            CONSOLE.rule('Error', style='red')
            CONSOLE.print('Cannot estimate normals and use normal_output_name at the same time', justify='center')
            sys.exit(1)
        CONSOLE.print('Estimating Point Cloud Normals')
        cloud.estimate_normals()
        print('\033[A\033[A')
        CONSOLE.print('[bold green]:white_check_mark: Estimating Point Cloud Normals')
    elif normal_output_name is not None:
        normals = torch.cat(collected['normals'])
        if indices is not None:
            normals = normals[indices]
        cloud.normals = o3d.utility.Vector3dVector(normals.double().cpu().numpy())
    if reorient_normals:
        normals = torch.from_numpy(np.array(cloud.normals)).float()
        normals[(directions * normals).sum(-1) > 0] *= -1
        cloud.normals = o3d.utility.Vector3dVector(normals.double().numpy())
    return cloud


def render_trajectory(pipeline: Pipeline, cameras: Cameras, rgb_output_name: str, depth_output_name: str, rendered_resolution_scaling_factor: float = 1.0, disable_distortion: bool = False, return_rgba_images: bool = False) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    cameras.rescale_output_resolution(rendered_resolution_scaling_factor)
    images, depths = [], []
    with Progress(TextColumn(':cloud: Computing rgb and depth images :cloud:'), BarColumn(), TaskProgressColumn(show_speed=True), ItersPerSecColumn(suffix='fps'), TimeRemainingColumn(elapsed_when_finished=True, compact=True)) as progress:
        for index in progress.track(range(cameras.size), description=''):
            rays = cameras.generate_rays(camera_indices=index, disable_distortion=disable_distortion).to(pipeline.device)
            with torch.no_grad():
                output = pipeline.model.get_outputs_for_camera_ray_bundle(rays)
            _require_output(output, rgb_output_name, 'rgb')
            _require_output(output, depth_output_name, 'depth')
            rgb = pipeline.model.get_rgba_image(output, rgb_output_name) if return_rgba_images else output[rgb_output_name]
            images.append(rgb.cpu().numpy())
            depths.append(output[depth_output_name].cpu().numpy())
    return images, depths


def collect_camera_poses_for_dataset(dataset: Optional[InputDataset], camera_optimizer: Optional[CameraOptimizer] = None) -> List[Dict[str, Any]]:
    frames = []
    if dataset is not None:
        for index in range(len(dataset.cameras)):
            if camera_optimizer is not None:
                camera = dataset.cameras[index:index + 1]
                assert camera.metadata is not None
                camera.metadata['cam_idx'] = index
                pose = camera_optimizer.apply_to_camera(camera).tolist()[0]
            else:
                pose = dataset.cameras.camera_to_worlds[index].tolist()
            frames.append(dict(file_path=str(dataset.image_filenames[index]), transform=pose))
    return frames


def collect_camera_poses(pipeline: VanillaPipeline) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    manager = pipeline.datamanager
    assert isinstance(manager.train_dataset, InputDataset)
    assert isinstance(manager.eval_dataset, InputDataset)
    optimizer = getattr(pipeline.model, 'camera_optimizer', None)
    if hasattr(pipeline.model, 'camera_optimizer'):
        assert isinstance(optimizer, CameraOptimizer)
    return collect_camera_poses_for_dataset(manager.train_dataset, optimizer), collect_camera_poses_for_dataset(manager.eval_dataset)
