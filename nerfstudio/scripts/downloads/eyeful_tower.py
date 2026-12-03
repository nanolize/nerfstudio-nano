import copy
import json
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple
import numpy as np
import tyro
try:
    import awscli.clidriver
except ImportError:
    print('awscli is required for EyefulTower download. Please install it with `pip install awscli`.')
    raise SystemExit(1)
from nerfstudio.scripts.downloads.utils import DatasetDownload
from nerfstudio.utils.rich_utils import CONSOLE


eyefultower_downloads = ['all', 'apartment', 'kitchen', 'office1a', 'office1b', 'office2', 'office_view1', 'office_view2', 'riverview', 'seating_area', 'table', 'workshop', 'raf_emptyroom', 'raf_furnishedroom']
eyefultower_fisheye_radii = dict(office1a=.43, office2=.45, seating_area=.375, table=.45, workshop=.45)


@dataclass
class EyefulTowerResolutionMetadata:
    folder_name: str
    width: int
    height: int
    extension: str


eyefultower_resolutions = {'all': None}
for name, folder, width, height, extension in (
    ('jpeg_1k', 'images-jpeg-1k', 684, 1024, 'jpg'), ('jpeg_2k', 'images-jpeg-2k', 1368, 2048, 'jpg'),
    ('jpeg_4k', 'images-jpeg-4k', 2736, 4096, 'jpg'), ('jpeg_8k', 'images-jpeg', 5784, 8660, 'jpg'),
    ('exr_1k', 'images-1k', 684, 1024, 'exr'), ('exr_2k', 'images-2k', 1368, 2048, 'exr')):
    eyefultower_resolutions[name] = EyefulTowerResolutionMetadata(folder, width, height, extension)
EyefulTowerCaptureName = tyro.extras.literal_type_from_choices(eyefultower_downloads)
EyefulTowerResolution = tyro.extras.literal_type_from_choices(eyefultower_resolutions.keys())


def _oriented_size(original_width, original_height, width, height):
    low, high = sorted((width, height))
    return (high, low) if original_width > original_height else (low, high)


def _expand_all(names, choices):
    return sorted(set(choices) - {'all'} if 'all' in names else set(names))


@dataclass
class EyefulTowerDownload(DatasetDownload):
    capture_name: Tuple[EyefulTowerCaptureName, ...] = ()
    resolution_name: Tuple[EyefulTowerResolution, ...] = ()

    @staticmethod
    def scale_metashape_transform(xml_tree: ET.ElementTree, target_width: int, target_height: int) -> ET.ElementTree:
        result = copy.deepcopy(xml_tree)
        root = result.getroot()
        assert len(root) == 1
        sensors = root[0].find('sensors')
        assert sensors is not None
        for sensor in sensors:
            resolution = sensor.find('resolution')
            assert resolution is not None, 'Resolution not found in EyefulTower camera.xml'
            ow, oh = int(resolution.get('width')), int(resolution.get('height'))
            width, height = _oriented_size(ow, oh, target_width, target_height)
            calib = sensor.find('calibration')
            assert calib is not None, 'Calibration not found in EyefulTower sensor'
            inner = calib.find('resolution')
            assert inner is not None
            for element in (resolution, inner):
                element.set('width', str(width))
                element.set('height', str(height))
            sx, sy = width/ow, height/oh
            for key, factor in (('f', (sx+sy)/2), ('cx', sx), ('cy', sy)):
                item = calib.find(key)
                assert item is not None and item.text is not None, f'{key} not found in calib'
                item.text = str(float(item.text) * factor)
        return result

    @staticmethod
    def convert_cameras_to_nerfstudio_transforms(capture_name: str, cameras: dict, splits: dict,
                                                target_width: int, target_height: int, extension: str) -> dict:
        models = {c['distortionModel'] for c in cameras['KRT']}
        assert len(models) == 1
        model = models.pop()
        if model == 'RadialAndTangential':
            result = dict(camera_model='OPENCV')
        elif model == 'Fisheye':
            result = dict(camera_model='OPENCV_FISHEYE', fisheye_crop_radius=eyefultower_fisheye_radii[capture_name])
        else:
            raise NotImplementedError(f'Camera model {model} not implemented')
        split_ids = {key: set(values) for key, values in splits.items()}
        split_files = {key: [] for key in splits}
        frames = []
        for camera in cameras['KRT']:
            filename = camera['cameraId'] + '.' + extension
            for key, ids in split_ids.items():
                if camera['cameraId'] in ids:
                    split_files[key].append(filename)
            width, height = _oriented_size(camera['width'], camera['height'], target_width, target_height)
            sx, sy = width / camera['width'], height / camera['height']
            intrinsic = np.asarray(camera['K']).T
            frame = dict(file_path=filename, w=width, h=height, fl_x=intrinsic[0, 0]*sx,
                         fl_y=intrinsic[1, 1]*sy, cx=intrinsic[0, 2]*sx, cy=intrinsic[1, 2]*sy)
            d = camera['distortion']
            if model == 'RadialAndTangential':
                frame.update(k1=d[0], k2=d[1], k3=d[4], k4=0., p1=d[2], p2=d[3])
            else:
                frame.update(k1=d[0], k2=d[1], k3=d[2], p1=d[6], p2=d[7])
            pose = np.linalg.inv(np.asarray(camera['T']).T)[[2, 0, 1, 3]] @ np.diag([1, -1, -1, 1])
            frame['transform_matrix'] = pose.tolist()
            frames.append(frame)
        result.update(frames=sorted(frames, key=lambda frame: frame['file_path']),
                      train_filenames=split_files.get('train', []), val_filenames=split_files.get('test', []), test_filenames=[])
        return result

    @staticmethod
    def subsample_nerfstudio_transforms(transforms: dict, n: int):
        count = len(transforms['frames'])
        indices = np.linspace(0, count - 1, min(count, n)).round().astype(int)
        result = copy.deepcopy(transforms)
        result['frames'] = [transforms['frames'][i] for i in indices]
        kept = {f['file_path'] for f in result['frames']}
        for split in ('train_filenames', 'val_filenames'):
            result[split] = sorted(kept.intersection(transforms[split]))
        return result

    def download(self, save_dir: Path) -> None:
        if not self.capture_name:
            self.capture_name = ('riverview',)
            CONSOLE.print(f'No capture specified, using {self.capture_name} by default.', 'Add `--help` to this command to see all available captures.')
        if not self.resolution_name:
            self.resolution_name = ('jpeg_2k',)
            CONSOLE.print(f'No resolution specified, using {self.resolution_name} by default.', 'Add `--help` to this command to see all available resolutions.')
        captures = _expand_all(self.capture_name, eyefultower_downloads)
        resolutions = _expand_all(self.resolution_name, eyefultower_resolutions)
        if not captures:
            CONSOLE.print('[bold yellow]WARNING: No EyefulTower captures specified. Nothing will be downloaded.')
        if not resolutions:
            CONSOLE.print('[bold yellow]WARNING: No EyefulTower resolutions specified. Nothing will be downloaded.')
        driver = awscli.clidriver.create_clidriver()
        for index, capture in enumerate(captures, 1):
            directory = save_dir / 'eyefultower' / capture
            command = ['s3', 'sync', '--no-sign-request', '--only-show-errors', '--exclude', 'images*/*']
            for res in resolutions:
                command.extend(['--include', eyefultower_resolutions[res].folder_name + '/*'])
            command.extend([f's3://fb-baas-f32eacb9-8abb-11eb-b2b8-4857dd089e15/EyefulTower/{capture}/', str(directory)])
            CONSOLE.print(f"[EyefulTower Capture {index: >2d}/{len(captures)}]: '{capture}'")
            print(f'\tDownloading resolutions {resolutions}', f"to '{directory.resolve()}' with command `aws {' '.join(command)}` ...", end=' ', flush=True)
            driver.main(command)
            print('done!')
            tree = ET.parse(directory / 'cameras.xml')
            for res in resolutions:
                meta = eyefultower_resolutions[res]
                dest = directory / meta.folder_name / 'cameras.xml'
                print(f"\tGenerating cameras.xml for '{res}' to '{dest.resolve()}' ... ", end=' ', flush=True)
                self.scale_metashape_transform(tree, meta.width, meta.height).write(dest)
                print('done!')
            with (directory / 'cameras.json').open() as stream:
                cameras = json.load(stream)
            with (directory / 'splits.json').open() as stream:
                splits = json.load(stream)
            for res in resolutions:
                meta = eyefultower_resolutions[res]
                dest = directory / meta.folder_name / 'transforms.json'
                print(f"\tGenerating transforms.json for '{res}' to '{dest.resolve()}' ... ", end=' ', flush=True)
                transforms = self.convert_cameras_to_nerfstudio_transforms(capture, cameras, splits, meta.width, meta.height, meta.extension)
                with dest.open('w', encoding='utf8') as stream:
                    json.dump(transforms, stream, indent=4)
                for count, name in ((300, 'transforms_300.json'), (len(cameras['KRT'])//2, 'transforms_half.json')):
                    with dest.with_name(name).open('w', encoding='utf8') as stream:
                        json.dump(self.subsample_nerfstudio_transforms(transforms, count), stream, indent=4)
                print('done!')
