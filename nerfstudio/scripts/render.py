from __future__ import annotations
import gzip
import json
import os
import shutil
import struct
import sys
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Union
import mediapy as media
import numpy as np
import torch
import tyro
import viser.transforms as tf
from jaxtyping import Float
from rich import box, style
from rich.panel import Panel
from rich.progress import BarColumn, Progress, TaskProgressColumn, TextColumn, TimeElapsedColumn, TimeRemainingColumn
from rich.table import Table
from torch import Tensor
from typing_extensions import Annotated
from nerfstudio.cameras.camera_paths import get_interpolated_camera_path, get_path_from_json, get_spiral_path
from nerfstudio.cameras.cameras import Cameras, CameraType
from nerfstudio.cameras.rays import RayBundle
from nerfstudio.data.datamanagers.base_datamanager import VanillaDataManager, VanillaDataManagerConfig
from nerfstudio.data.datamanagers.full_images_datamanager import FullImageDatamanagerConfig
from nerfstudio.data.datamanagers.parallel_datamanager import ParallelDataManager
from nerfstudio.data.datamanagers.random_cameras_datamanager import RandomCamerasDataManager
from nerfstudio.data.utils.dataloaders import FixedIndicesEvalDataloader
from nerfstudio.engine.trainer import TrainerConfig
from nerfstudio.model_components import renderers
from nerfstudio.pipelines.base_pipeline import Pipeline
from nerfstudio.utils import colormaps, install_checks
from nerfstudio.utils.eval_utils import eval_setup
from nerfstudio.utils.rich_utils import CONSOLE, ItersPerSecColumn
from nerfstudio.utils.scripts import run_command


def _progress(title):
    return Progress(TextColumn(title), BarColumn(), TaskProgressColumn(text_format='[progress.percentage]{task.completed}/{task.total:>.0f}({task.percentage:>3.1f}%)', show_speed=True), ItersPerSecColumn(suffix='fps'), TimeRemainingColumn(elapsed_when_finished=False, compact=False), TimeElapsedColumn())


def _summary(title, rows):
    table = Table(title=None, show_header=False, box=box.MINIMAL, title_style=style.Style(bold=True))
    for label, path in rows:
        table.add_row(label, str(path))
    CONSOLE.print(Panel(table, title=title, expand=False))


def _missing(name, choices, option):
    CONSOLE.rule('Error', style='red')
    CONSOLE.print(f'Could not find {name} in the model outputs', justify='center')
    CONSOLE.print(f'Please set --{option} to one of: {choices}', justify='center')
    sys.exit(1)


def _color(image, name, outputs, near, far, options):
    if 'depth' in name:
        result = colormaps.apply_depth_colormap(image, accumulation=outputs['accumulation'], near_plane=near, far_plane=far, colormap_options=options)
    elif name == 'rgba':
        result = image.detach()
    else:
        result = colormaps.apply_colormap(image=image, colormap_options=options)
    return result.cpu().numpy()


def _save_image(path, image, image_format, quality):
    if image_format == 'png':
        media.write_image(path.with_suffix('.png'), image, fmt='png')
    elif image_format == 'jpeg':
        media.write_image(path.with_suffix('.jpg'), image, fmt='jpeg', quality=quality)


def _nearest_camera(pipeline, camera, training_cameras, check_occlusions):
    position = camera.camera_to_worlds[:, 3].cpu()
    rotation = tf.SO3.from_matrix(camera.camera_to_worlds[:3, :3].numpy(force=True)).wxyz
    closest, visible = -1, -1
    closest_distance, visible_distance = None, None
    for index in range(len(training_cameras)):
        other = training_cameras[index]
        other_position = other.camera_to_worlds[:, 3].cpu()
        delta = position - other_position
        rays = RayBundle(origins=position.reshape(1, 3), directions=(delta / delta.norm()).reshape(1, 3), pixel_area=torch.tensor([[1]]), nears=torch.tensor([[0.05]]), fars=torch.tensor([[100]]), camera_indices=torch.tensor([[0]]), metadata={}).to(pipeline.device)
        output = pipeline.model.get_outputs(rays)
        other_rotation = tf.SO3.from_matrix(other.camera_to_worlds[:3, :3].numpy(force=True)).wxyz
        distance = 0.3 * (1 - np.dot(rotation, other_rotation)**2) + 0.7 * delta.norm()
        if closest_distance is None or distance < closest_distance:
            closest_distance, closest = distance, index
        if output['depth'][0] < delta.norm().item():
            continue
        if check_occlusions and (visible_distance is None or distance < visible_distance):
            visible_distance, visible = distance, index
    return closest if visible == -1 else visible


def _render_trajectory_video(pipeline: Pipeline, cameras: Cameras, output_filename: Path, rendered_output_names: List[str], crop_data: Optional[CropData] = None, rendered_resolution_scaling_factor: float = 1.0, seconds: float = 5.0, output_format: Literal['images', 'video'] = 'video', image_format: Literal['jpeg', 'png'] = 'jpeg', jpeg_quality: int = 100, depth_near_plane: Optional[float] = None, depth_far_plane: Optional[float] = None, colormap_options: colormaps.ColormapOptions = colormaps.ColormapOptions(), render_nearest_camera=False, check_occlusions: bool = False) -> None:
    CONSOLE.print('[bold green]Creating trajectory ' + output_format)
    cameras.rescale_output_resolution(rendered_resolution_scaling_factor)
    cameras = cameras.to(pipeline.device)
    fps = len(cameras) / seconds
    image_dir = output_filename.parent / output_filename.stem
    if output_format in ('images', 'video'):
        (image_dir if output_format == 'images' else output_filename.parent).mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        writer = None
        if render_nearest_camera:
            dataset = pipeline.datamanager.train_dataset
            assert dataset is not None
            training_cameras = dataset.cameras.to(pipeline.device)
        with _progress(':movie_camera: Rendering :movie_camera:') as progress:
            for index in progress.track(range(cameras.size), description=''):
                nearest = _nearest_camera(pipeline, cameras[index], training_cameras, check_occlusions) if render_nearest_camera else None
                with ExitStack() as frame_stack:
                    if crop_data is not None:
                        frame_stack.enter_context(renderers.background_color_override_context(crop_data.background_color.to(pipeline.device)))
                    frame_stack.enter_context(torch.no_grad())
                    outputs = pipeline.model.get_outputs_for_camera(cameras[index:index + 1], obb_box=None if crop_data is None else crop_data.obb)
                    if crop_data is None and rendered_output_names is not None and 'rgba' in rendered_output_names:
                        outputs['rgba'] = pipeline.model.get_rgba_image(outputs=outputs, output_name='rgb')
                panels = []
                for name in rendered_output_names:
                    if name not in outputs:
                        _missing(name, outputs.keys(), 'rendered_output_name')
                    panels.append(_color(outputs[name], name, outputs, depth_near_plane, depth_far_plane, colormap_options))
                if render_nearest_camera:
                    image = dataset.get_image_float32(nearest)
                    height = cameras.image_height[0]
                    width = int(image.shape[1] * (height / image.shape[0]))
                    image = torch.nn.functional.interpolate(image.permute(2, 0, 1)[None], size=(int(height), width))[0].permute(1, 2, 0)
                    panels.append(colormaps.apply_colormap(image=image, colormap_options=colormap_options).cpu().numpy())
                frame = np.concatenate(panels, axis=1)
                if output_format == 'images':
                    _save_image(image_dir / f'{index:05d}', frame, image_format, jpeg_quality)
                elif output_format == 'video':
                    if writer is None:
                        writer = stack.enter_context(media.VideoWriter(path=output_filename, shape=tuple(map(int, frame.shape[:2])), fps=fps))
                    writer.add_image(frame)
    if output_format == 'video':
        if cameras.camera_type[0] == CameraType.EQUIRECTANGULAR.value:
            CONSOLE.print('Adding spherical camera data')
            insert_spherical_metadata_into_file(output_filename)
        row = ('Video', output_filename)
    else:
        row = ('Images', image_dir)
    _summary('[bold][green]:tada: Render Complete :tada:[/bold]', [row])


def insert_spherical_metadata_into_file(output_filename: Path) -> None:
    metadata = """<rdf:SphericalVideo
xmlns:rdf='http://www.w3.org/1999/02/22-rdf-syntax-ns#'
xmlns:GSpherical='http://ns.google.com/videos/1.0/spherical/'>
<GSpherical:ProjectionType>equirectangular</GSpherical:ProjectionType>
<GSpherical:Spherical>True</GSpherical:Spherical>
<GSpherical:Stitched>True</GSpherical:Stitched>
<GSpherical:StitchingSoftware>nerfstudio</GSpherical:StitchingSoftware>
</rdf:SphericalVideo>""".encode('utf-8')
    identifier = bytes.fromhex('ffcc8263f8554a938814587a02521fdd')
    addition = struct.pack('>I4s16s', len(metadata) + 24, b'uuid', identifier) + metadata
    with output_filename.open('r+b') as stream:
        def find_atom(tag):
            while True:
                start = stream.tell()
                size, found = struct.unpack('>I4s', stream.read(8))
                if found == tag:
                    return start, size
                stream.seek(start + size)
        start, size = find_atom(b'moov')
        end = os.stat(output_filename).st_size
        if start + size != end:
            raise Exception('moov container not at end of file')
        stream.seek(start)
        stream.write(struct.pack('>I', size + len(addition)))
        stream.seek(start + 8)
        track_start, track_size = find_atom(b'trak')
        stream.seek(track_start)
        stream.write(struct.pack('>I', track_size + len(addition)))
        stream.seek(track_start + track_size)
        remainder = stream.read(end - track_start - track_size)
        stream.seek(track_start + track_size)
        stream.write(addition + remainder)


@dataclass
class CropData:
    background_color: Float[Tensor, '3'] = torch.Tensor([0.0, 0.0, 0.0])
    obb: OrientedBox = field(default_factory=lambda: OrientedBox(R=torch.eye(3), T=torch.zeros(3), S=torch.ones(3) * 2))

    @property
    def center(self):
        return self.obb.T

    @property
    def scale(self):
        return self.obb.S


def get_crop_from_json(camera_json: Dict[str, Any]) -> Optional[CropData]:
    crop = camera_json.get('crop')
    if crop is None:
        return None
    center, scale, rotation = crop['crop_center'], crop['crop_scale'], tuple(crop.get('crop_rot', (0.0, 0.0, 0.0)))
    assert len(center) == 3
    assert len(scale) == 3
    assert len(rotation) == 3
    color = torch.Tensor([crop['crop_bg_color'][channel] / 255.0 for channel in ('r', 'g', 'b')])
    return CropData(color, OrientedBox.from_params(center, rotation, scale))


@dataclass
class BaseRender:
    load_config: Path
    output_path: Path = Path('renders/output.mp4')
    image_format: Literal['jpeg', 'png'] = 'jpeg'
    jpeg_quality: int = 100
    downscale_factor: float = 1.0
    eval_num_rays_per_chunk: Optional[int] = None
    rendered_output_names: List[str] = field(default_factory=lambda: ['rgb'])
    depth_near_plane: Optional[float] = None
    depth_far_plane: Optional[float] = None
    colormap_options: colormaps.ColormapOptions = field(default_factory=colormaps.ColormapOptions)
    render_nearest_camera: bool = False
    check_occlusions: bool = False
    camera_idx: Optional[int] = None

    def _setup(self, mode):
        pipeline = eval_setup(self.load_config, eval_num_rays_per_chunk=self.eval_num_rays_per_chunk, test_mode=mode)[1]
        install_checks.check_ffmpeg_installed()
        return pipeline

    def _render(self, pipeline, cameras, seconds, **kwargs):
        _render_trajectory_video(pipeline, cameras, output_filename=self.output_path, rendered_output_names=self.rendered_output_names, rendered_resolution_scaling_factor=1 / self.downscale_factor, seconds=seconds, output_format=self.output_format, image_format=self.image_format, depth_near_plane=self.depth_near_plane, depth_far_plane=self.depth_far_plane, colormap_options=self.colormap_options, render_nearest_camera=self.render_nearest_camera, check_occlusions=self.check_occlusions, **kwargs)

    def _camera_metadata(self, cameras):
        if self.camera_idx is not None:
            cameras.metadata = {'cam_idx': self.camera_idx}


@dataclass
class RenderCameraPath(BaseRender):
    camera_path_filename: Path = Path('camera_path.json')
    output_format: Literal['images', 'video'] = 'video'

    def main(self) -> None:
        pipeline = self._setup('inference')
        data = json.loads(self.camera_path_filename.read_text(encoding='utf-8'))
        seconds, crop = data['seconds'], get_crop_from_json(data)
        cameras = get_path_from_json(data)
        kind = cameras.camera_type[0]
        ods = kind == CameraType.OMNIDIRECTIONALSTEREO_L.value
        stereo = ods or kind == CameraType.VR180_L.value
        if stereo:
            temporary = self.output_path.parent / (self.output_path.stem + '_temp')
            temporary.mkdir(parents=True, exist_ok=True)
            self.output_path = temporary / 'render_left.mp4'
            CONSOLE.print('[bold green]:goggles: Omni-directional Stereo VR :goggles:' if ods else '[bold green]:goggles: VR180 :goggles:')
            CONSOLE.print('Rendering left eye view')
        if self.output_format == 'video' and not self.output_path.suffix:
            self.output_path = self.output_path.with_suffix('.mp4')
        self._camera_metadata(cameras)
        self._render(pipeline, cameras, seconds, crop_data=crop, jpeg_quality=self.jpeg_quality)
        if not stereo:
            return
        left = self.output_path
        right = left.parent / 'render_right.mp4'
        self.output_path = right
        cameras.camera_type[0] = CameraType.OMNIDIRECTIONALSTEREO_R.value if ods else CameraType.VR180_R.value
        CONSOLE.print('Rendering right eye view')
        self._render(pipeline, cameras, seconds, crop_data=crop, jpeg_quality=self.jpeg_quality)
        destination = str(left.parent)[:-5]
        self.output_path = Path(destination + '.mp4')
        if self.output_format == 'video':
            if ods:
                command = f'ffmpeg -y -i "{left}" -i "{right}" -filter_complex "[0:v]pad=iw:2*ih[int];[int][1:v]overlay=0:h" -c:v libx264 -crf 23 -preset veryfast "{self.output_path}"'
            else:
                command = f'ffmpeg -y -i "{right}" -i "{left}" -filter_complex "[1:v]hstack=inputs=2" -c:a copy "{self.output_path}"'
            run_command(command, verbose=False)
        elif self.output_format == 'images':
            self.output_path = Path(destination)
            self.output_path.mkdir(parents=True, exist_ok=True)
            extension = 'png' if self.image_format == 'png' else 'jpg'
            filter_name = 'vstack' if ods else 'hstack'
            command = f'ffmpeg -y -pattern_type glob -i "{left.with_suffix("") / ("*." + extension)}"  -pattern_type glob -i "{right.with_suffix("") / ("*." + extension)}" -filter_complex {filter_name} -start_number 0 "{self.output_path}//%05d.{extension}"'
            run_command(command, verbose=False)
        if str(left.parent).endswith('_temp'):
            shutil.rmtree(left.parent, ignore_errors=True)
        CONSOLE.print('[bold green]Final ODS Render Complete' if ods else '[bold green]Final VR180 Render Complete')


@dataclass
class RenderInterpolated(BaseRender):
    pose_source: Literal['eval', 'train'] = 'eval'
    interpolation_steps: int = 10
    order_poses: bool = False
    frame_rate: int = 24
    output_format: Literal['images', 'video'] = 'video'

    def main(self) -> None:
        pipeline = self._setup('test')
        dataset = pipeline.datamanager.eval_dataset if self.pose_source == 'eval' else pipeline.datamanager.train_dataset
        assert dataset is not None
        cameras = dataset.cameras
        duration = self.interpolation_steps * len(cameras) / self.frame_rate
        path = get_interpolated_camera_path(cameras=cameras, steps=self.interpolation_steps, order_poses=self.order_poses)
        self._camera_metadata(path)
        self._render(pipeline, path, duration)


@dataclass
class SpiralRender(BaseRender):
    seconds: float = 3.0
    output_format: Literal['images', 'video'] = 'video'
    frame_rate: int = 24
    radius: float = 0.1

    def main(self) -> None:
        pipeline = self._setup('test')
        assert isinstance(pipeline.datamanager, (VanillaDataManager, ParallelDataManager, RandomCamerasDataManager))
        start, _ = pipeline.datamanager.eval_dataloader.get_camera(image_idx=0)
        path = get_spiral_path(start, steps=int(self.frame_rate * self.seconds), radius=self.radius)
        self._camera_metadata(path)
        self._render(pipeline, path, self.seconds)


@contextmanager
def _disable_datamanager_setup(cls):
    names = ('setup_train', 'setup_eval')
    previous = [getattr(cls, name) for name in names]
    for name in names:
        setattr(cls, name, lambda *args, **kwargs: None)
    yield cls
    for name, method in zip(names, previous):
        setattr(cls, name, method)


@dataclass
class DatasetRender(BaseRender):
    output_path: Path = Path('renders')
    data: Optional[Path] = None
    downscale_factor: Optional[float] = None
    split: Literal['train', 'val', 'test', 'train+test'] = 'test'
    rendered_output_names: Optional[List[str]] = field(default_factory=lambda: None)

    def main(self):
        def update_config(config: TrainerConfig) -> TrainerConfig:
            manager = config.pipeline.datamanager
            assert isinstance(manager, (VanillaDataManagerConfig, FullImageDatamanagerConfig))
            manager.eval_num_images_to_sample_from = manager.eval_num_times_to_repeat_images = -1
            if isinstance(manager, VanillaDataManagerConfig):
                manager.train_num_images_to_sample_from = manager.train_num_times_to_repeat_images = -1
            if self.data is not None:
                manager.data = self.data
            if self.downscale_factor is not None:
                assert hasattr(manager.dataparser, 'downscale_factor')
                manager.dataparser.downscale_factor = self.downscale_factor
            return config
        config, pipeline, _, _ = eval_setup(self.load_config, eval_num_rays_per_chunk=self.eval_num_rays_per_chunk, test_mode='inference', update_config_callback=update_config)
        manager_config = config.pipeline.datamanager
        assert isinstance(manager_config, (VanillaDataManagerConfig, FullImageDatamanagerConfig))
        for split in self.split.split('+'):
            with _disable_datamanager_setup(manager_config._target):
                manager = manager_config.setup(test_mode='test' if split == 'train' else split, device=pipeline.device)
            dataset = manager.train_dataset if split == 'train' else manager.eval_dataset
            if split == 'train':
                data = getattr(dataset, '_dataparser_outputs', manager.train_dataparser_outputs)
            else:
                data = getattr(dataset, '_dataparser_outputs', None)
                if data is None:
                    data = manager.dataparser.get_dataparser_outputs(split=manager.test_split)
            loader = FixedIndicesEvalDataloader(input_dataset=dataset, device=manager.device, num_workers=manager.world_size * 4)
            root = Path(os.path.commonpath(data.image_filenames))
            with _progress(f':movie_camera: Rendering split {split} :movie_camera:') as progress:
                for index, (camera, batch) in enumerate(progress.track(loader, total=len(dataset))):
                    with torch.no_grad():
                        outputs = pipeline.model.get_outputs_for_camera(camera)
                        if self.rendered_output_names is not None and 'rgba' in self.rendered_output_names:
                            outputs['rgba'] = pipeline.model.get_rgba_image(outputs=outputs, output_name='rgb')
                    ground_truth = dict(batch)
                    ground_truth['rgb'] = ground_truth.pop('image')
                    available = list(outputs) + ['raw-' + name for name in outputs] + ['gt-' + name for name in ground_truth] + ['raw-gt-' + name for name in ground_truth]
                    names = ['gt-rgb'] + list(outputs) if self.rendered_output_names is None else self.rendered_output_names
                    for name in names:
                        if name not in available:
                            _missing(name, available, 'rendered-output-name')
                        destination = self.output_path / split / name / data.image_filenames[index].relative_to(root)
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        raw = name.startswith('raw-')
                        key = name[4:] if raw else name
                        gt = key.startswith('gt-')
                        key = key[3:] if gt else key
                        image = (ground_truth if gt else outputs)[key]
                        if raw and not gt and 'depth' in name:
                            image.div_(data.dataparser_scale)
                        if raw:
                            pixels = image.cpu().numpy()
                            with gzip.open(destination.with_suffix('.npy.gz'), 'wb') as stream:
                                np.save(stream, pixels)
                        else:
                            pixels = _color(image, key, outputs, self.depth_near_plane, self.depth_far_plane, self.colormap_options)
                            if self.image_format not in ('png', 'jpeg'):
                                raise ValueError(f'Unknown image format {self.image_format}')
                            _save_image(destination, pixels, self.image_format, self.jpeg_quality)
        _summary('[bold][green]:tada: Render on split {} Complete :tada:[/bold]', [(f'Outputs {split}', self.output_path / split) for split in self.split.split('+')])


Commands = tyro.conf.FlagConversionOff[Union[
    Annotated[RenderCameraPath, tyro.conf.subcommand(name='camera-path')],
    Annotated[RenderInterpolated, tyro.conf.subcommand(name='interpolate')],
    Annotated[SpiralRender, tyro.conf.subcommand(name='spiral')],
    Annotated[DatasetRender, tyro.conf.subcommand(name='dataset')]]]


def entrypoint():
    tyro.extras.set_accent_color('bright_yellow')
    tyro.cli(Commands).main()


def get_parser_fn():
    return tyro.extras.get_parser(Commands)


if __name__ == '__main__':
    entrypoint()
