import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union
import numpy as np
import tyro
from typing_extensions import Annotated
from nerfstudio.process_data import metashape_utils, odm_utils, polycam_utils, process_data_utils, realitycapture_utils, record3d_utils
from nerfstudio.process_data.base_converter_to_nerfstudio_dataset import BaseConverterToNerfstudioDataset
from nerfstudio.process_data.images_to_nerfstudio_dataset import ImagesToNerfstudioDataset
from nerfstudio.process_data.video_to_nerfstudio_dataset import VideoToNerfstudioDataset
from nerfstudio.process_data.capture_io import sampling_summary
from nerfstudio.utils.rich_utils import CONSOLE


def _finish(messages):
    CONSOLE.rule('[bold green]:tada: :tada: :tada: All DONE :tada: :tada: :tada:')
    for message in messages:
        CONSOLE.print(message, justify='center')
    CONSOLE.rule()


def _validate_file(path, extension, label):
    if path.suffix != extension:
        raise ValueError(f'{label} file {path} must have a {extension} extension')
    if not path.exists():
        raise ValueError(f"{label} file {path} doesn't exist")


def _copy_capture(command, directory):
    originals, total = process_data_utils.get_image_filenames(directory, command.max_dataset_size)
    copies = process_data_utils.copy_images_list(originals, image_dir=command.image_dir,
        verbose=command.verbose, num_downscales=command.num_downscales)
    messages = sampling_summary(len(copies), total, command.max_dataset_size, markup=True)
    if not copies:
        CONSOLE.print('[bold red]No images found, exiting')
        raise SystemExit(1)
    return {a.stem: Path('images') / b.name for a, b in zip(originals, copies)}, messages


@dataclass
class ProcessRecord3D(BaseConverterToNerfstudioDataset):
    ply_dir: Optional[Path] = None
    voxel_size: Optional[float] = 0.8
    num_downscales: int = 3
    max_dataset_size: int = 300

    def main(self) -> None:
        folder = self.data / 'rgb'
        if not folder.exists():
            raise ValueError(f"Image directory {folder} doesn't exist")
        sources = sorted((p for p in folder.iterdir() if p.stem.isdigit() and p.suffix.lower() in ('.jpg', '.jpeg', '.png', '.tif', '.tiff')), key=lambda p: int(p.stem))
        total = len(sources)
        indices = np.arange(total)
        if self.max_dataset_size != -1 and total > self.max_dataset_size:
            indices = np.linspace(0, total - 1, self.max_dataset_size).round().astype(int)
        selected = [sources[i] for i in indices]
        copies = process_data_utils.copy_images_list(selected, image_dir=self.image_dir, verbose=self.verbose, num_downscales=self.num_downscales)
        messages = [f'Used {len(copies)} images out of {total} total']
        if self.max_dataset_size > 0:
            messages.append(f'To change the size of the dataset add the argument [yellow]--max_dataset_size[/yellow] to larger than the current value ({self.max_dataset_size}), or -1 to use all images.')
        record3d_utils.record3d_to_json([Path('images') / p.name for p in copies], self.data / 'metadata.json',
            self.output_dir, indices=indices, ply_dirname=self.ply_dir, voxel_size=self.voxel_size)
        _finish(messages)


@dataclass
class ProcessPolycam(BaseConverterToNerfstudioDataset):
    num_downscales: int = 3
    use_uncorrected_images: bool = False
    max_dataset_size: int = 600
    min_blur_score: float = 25
    crop_border_pixels: int = 15
    use_depth: bool = False

    def main(self) -> None:
        if self.data.suffix == '.zip':
            with zipfile.ZipFile(self.data) as archive:
                archive.extractall(self.output_dir)
                self.data = self.output_dir / archive.namelist()[0].split('/')[0]
            if not (self.data / 'keyframes').exists():
                self.data = self.output_dir
        root = self.data / 'keyframes'
        corrected = (root / 'corrected_images').exists() and not self.use_uncorrected_images
        images = root / ('corrected_images' if corrected else 'images')
        cameras = root / ('corrected_cameras' if corrected else 'cameras')
        if not corrected and not self.use_uncorrected_images:
            CONSOLE.print('[bold yellow]Corrected images not found, using raw images.')
        if not images.exists():
            raise ValueError(f"Image directory {images} doesn't exist")
        if not (root / 'depth').exists():
            raise ValueError(f"Depth map directory {root / 'depth'} doesn't exist")
        options = dict(crop_border_pixels=self.crop_border_pixels, max_dataset_size=self.max_dataset_size,
                       num_downscales=self.num_downscales, verbose=self.verbose)
        messages, names = polycam_utils.process_images(images, self.image_dir, **options)
        depths = []
        if self.use_depth:
            (self.output_dir / 'depth').mkdir(parents=True, exist_ok=True)
            extra, depths = polycam_utils.process_depth_maps(root / 'depth', self.output_dir / 'depth', num_processed_images=len(names), **options)
            messages.extend(extra)
        mesh = self.data / 'raw.glb'
        messages.extend(polycam_utils.polycam_to_json(image_filenames=names, depth_filenames=depths,
            glb_filename=mesh if mesh.exists() else None, cameras_dir=cameras, output_dir=self.output_dir,
            min_blur_score=self.min_blur_score, crop_border_pixels=self.crop_border_pixels))
        _finish(messages)


@dataclass
class _NoDefaultProcessMetashape:
    xml: Path


@dataclass
class ProcessMetashape(BaseConverterToNerfstudioDataset, _NoDefaultProcessMetashape):
    ply: Optional[Path] = None
    num_downscales: int = 3
    max_dataset_size: int = 600

    def main(self) -> None:
        _validate_file(self.xml, '.xml', 'XML')
        if self.eval_data is not None:
            raise ValueError('Cannot use eval_data since cameras were already aligned with Metashape.')
        if self.ply is not None:
            _validate_file(self.ply, '.ply', 'PLY')
        mapping, messages = _copy_capture(self, self.data)
        messages.extend(metashape_utils.metashape_to_json(image_filename_map=mapping, xml_filename=self.xml,
            output_dir=self.output_dir, ply_filename=self.ply, verbose=self.verbose))
        _finish(messages)


@dataclass
class _NoDefaultProcessRealityCapture:
    csv: Path


@dataclass
class ProcessRealityCapture(BaseConverterToNerfstudioDataset, _NoDefaultProcessRealityCapture):
    ply: Optional[Path] = None
    num_downscales: int = 3
    max_dataset_size: int = 600

    def main(self) -> None:
        _validate_file(self.csv, '.csv', 'CSV')
        if self.eval_data is not None:
            raise ValueError('Cannot use eval_data since cameras were already aligned with RealityCapture.')
        if self.ply is not None:
            _validate_file(self.ply, '.ply', 'PLY')
        mapping, messages = _copy_capture(self, self.data)
        messages.extend(realitycapture_utils.realitycapture_to_json(image_filename_map=mapping,
            csv_filename=self.csv, ply_filename=self.ply, output_dir=self.output_dir, verbose=self.verbose))
        _finish(messages)


@dataclass
class ProcessODM(BaseConverterToNerfstudioDataset):
    num_downscales: int = 3
    max_dataset_size: int = 600

    def main(self) -> None:
        shots, images = self.data / 'odm_report/shots.geojson', self.data / 'images'
        if not shots.exists():
            raise ValueError(f"shots file {shots} doesn't exist")
        if not images.exists():
            raise ValueError(f"Images dir {images} doesn't exist")
        if self.eval_data is not None:
            raise ValueError('Cannot use eval_data since cameras were already aligned with ODM.')
        mapping, messages = _copy_capture(self, images)
        messages.extend(odm_utils.cameras2nerfds(image_filename_map=mapping, cameras_file=self.data / 'cameras.json',
            shots_file=shots, reconstruction_file=self.data / 'opensfm/reconstruction.json',
            output_dir=self.output_dir, verbose=self.verbose))
        _finish(messages)


@dataclass
class NotInstalled:
    def main(self) -> None:
        pass


Commands = Union[
    Annotated[ImagesToNerfstudioDataset, tyro.conf.subcommand(name='images')],
    Annotated[VideoToNerfstudioDataset, tyro.conf.subcommand(name='video')],
    Annotated[ProcessPolycam, tyro.conf.subcommand(name='polycam')],
    Annotated[ProcessMetashape, tyro.conf.subcommand(name='metashape')],
    Annotated[ProcessRealityCapture, tyro.conf.subcommand(name='realitycapture')],
    Annotated[ProcessRecord3D, tyro.conf.subcommand(name='record3d')],
    Annotated[ProcessODM, tyro.conf.subcommand(name='odm')],
]
try:
    import projectaria_tools
except ImportError:
    projectaria_tools = None
if projectaria_tools is None:
    Commands = Union[Commands, Annotated[NotInstalled, tyro.conf.subcommand(name='aria', description="**Not installed.** Processing Project Aria data requires `pip install projectaria_tools'[all]'`.")]]
else:
    from nerfstudio.scripts.datasets.process_project_aria import ProcessProjectAria
    Commands = Union[Commands, Annotated[ProcessProjectAria, tyro.conf.subcommand(name='aria')]]


def entrypoint():
    tyro.extras.set_accent_color('bright_yellow')
    try:
        tyro.cli(Commands).main()
    except (RuntimeError, ValueError) as error:
        CONSOLE.log('[bold red]' + error.args[0])


def get_parser_fn():
    return tyro.extras.get_parser(Commands)


if __name__ == '__main__':
    entrypoint()
