from __future__ import annotations
import json
import os
import shutil
import subprocess
import tarfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Union
import gdown
import torch
import tyro
from typing_extensions import Annotated
from nerfstudio.process_data import process_data_utils
from nerfstudio.scripts.downloads.utils import DatasetDownload
from nerfstudio.utils import install_checks
from nerfstudio.utils.scripts import run_command


def grab_file_id(zip_url: str) -> str:
    return zip_url.partition('/d/')[2].split('/')[0] if '/d/' in zip_url else zip_url.split('/d/')[1]


nerfstudio_dataset = ['Egypt', 'person', 'kitchen', 'plane', 'dozer', 'floating-tree', 'aspen', 'stump', 'sculpture', 'Giannini-Hall']
nerfstudio_file_ids = {
    'bww_entrance': '1ylkRHtfB3n3IRLf2wplpfxzPTq7nES9I',
    'campanile': '13aOfGJRRH05pOOk9ikYGTwqFc2L1xskU',
    'desolation': '14IzOOQm9KBJ3kPbunQbUTHPnXnmZus-f',
    'library': '1Hjbh_-BuaWETQExn2x2qGD74UwrFugHx',
    'poster': '1FceQ5DX7bbTbHeL26t0x6ku56cwsRs6t',
    'redwoods2': '1rg-4NoXT8p6vkmbWxMOY6PSG4j3rfcJ8',
    'storefront': '16b792AguPZWDA_YC4igKCwXJqW0Tb21o',
    'vegetation': '1wBhLQ2odycrtU39y2akVurXEAt9SsVI3',
    'Egypt': '1YktD85afw7uitC3nPamusk0vcBdAfjlF',
    'person': '1HsGMwkPu-R7oU7ySMdoo6Eppq8pKhHF3',
    'kitchen': '1IRmNyNZSNFidyj93Tt5DtaEU9h6eJdi1',
    'plane': '1tnv2NC2Iwz4XRYNtziUWvLJjObkZNo2D',
    'dozer': '1jQJPz5PhzTH--LOcCxvfzV_SDLEp1de3',
    'floating-tree': '1mVEHcO2ep13WPx92IPDvdQg66vLQwFSy',
    'aspen': '1X1PQcji_QpxGfMxbETKMeK8aOnWCkuSB',
    'stump': '1yZFAAEvtw2hs4MXrrkvhVAzEliLLXPB7',
    'sculpture': '1CUU_k0Et2gysuBn_R5qenDMfYXEhNsd1',
    'Giannini-Hall': '1UkjWXLN4qybq_a-j81FsTKghiXw39O8E',
    'all': None, 'nerfstudio-dataset': nerfstudio_dataset,
}
record3d_file_ids = {'bear': '1WRZohWMRj0nNlYFIEBwkddDoGPvLTzkR'}
phototourism_downloads = {name: 'https://www.cs.ubc.ca/research/kmyi_data/imw2020/TrainingData/' + archive + '.tar.gz' for name, archive in (
    ('brandenburg-gate', 'brandenburg_gate'), ('buckingham-palace', 'buckingham_palace'),
    ('colosseum-exterior', 'colosseum_exterior'), ('grand-palace-brussels', 'grand_place_brussels'),
    ('notre-dame-facade', 'notre_dame_front_facade'), ('westminster-palace', 'palace_of_westminster'),
    ('pantheon-exterior', 'pantheon_exterior'), ('taj-mahal', 'taj_mahal'), ('temple-nara', 'temple_nara_japan'),
    ('trevi-fountain', 'trevi_fountain'))}
phototourism_downloads['all'] = None
sdfstudio_downloads = {name: 'https://s3.eu-central-1.amazonaws.com/avg-projects/monosdf/data/' + archive + '.tar' for name, archive in (
    ('sdfstudio-demo-data', 'sdfstudio-demo-data'), ('dtu', 'DTU'), ('replica', 'Replica'), ('scannet', 'scannet'),
    ('tanks-and-temple', 'tnt_advanced'), ('tanks-and-temple-highres', 'highresTNT'), ('heritage', 'Heritage-Recon'))}
sdfstudio_downloads.update({'neural-rgbd-data': 'http://kaldir.vc.in.tum.de/neural_rgbd/neural_rgbd_data.zip', 'all': None})
nerfosr_downloads = {name: f'https://nextcloud.mpi-klsb.mpg.de/index.php/s/mGXYKpD8raQ8nMk/download?path=%2FData&files={name}&downloadStartSecret={secret}' for name, secret in (
    ('europa', '0k2r95c1fdej'), ('lk2', 'w8kuvjzmchc'), ('lwp', 'gtnc4vmkcjq'), ('rathaus', '7372aewy6rr'),
    ('schloss', 'y8t00nqx0h'), ('st', 'kl9ptuxe8v'), ('stjacob', 'sntsim6ebvm'), ('stjohann', 'g80ug1fsbmh'), ('trevi', 'ot1483bigjm'))}
nerfosr_downloads['all'] = None
mill19_downloads = {name: f'https://storage.cmusatyalab.org/mega-nerf-data/{name}-pixsfm.tgz' for name in ('building', 'rubble')}
mill19_downloads['all'] = None
NerfstudioCaptureName = tyro.extras.literal_type_from_choices(nerfstudio_file_ids.keys())
Record3dCaptureName = tyro.extras.literal_type_from_choices(record3d_file_ids.keys())
PhototourismCaptureName = tyro.extras.literal_type_from_choices(phototourism_downloads.keys())
SDFstudioCaptureName = tyro.extras.literal_type_from_choices(sdfstudio_downloads.keys())
NeRFOSRCaptureName = tyro.extras.literal_type_from_choices(nerfosr_downloads.keys())
Mill19CaptureName = tyro.extras.literal_type_from_choices(mill19_downloads.keys())


def _unzip(archive, destination):
    with zipfile.ZipFile(archive, 'r') as zipped:
        zipped.extractall(str(destination))


def _staging(save_dir, dataset, capture, suffix):
    target = save_dir / dataset / capture
    temp = target.with_name('.temp_' + capture)
    target.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(temp, ignore_errors=True)
    temp.mkdir(parents=True, exist_ok=True)
    return target, temp, Path(str(target) + suffix)


def _move_download(target, temp, archive, ignore_macos=False, rename=False):
    names = list(temp.iterdir()) if rename else os.listdir(temp)
    if ignore_macos:
        names = [name for name in names if name != '__MACOSX']
    assert len(names) == 1, f'There is more than one folder inside this zip file: {names}'
    folder = names[0] if rename else temp / names[0]
    shutil.rmtree(target)
    if rename:
        folder.rename(target)
    else:
        shutil.move(str(folder), str(target))
    shutil.rmtree(temp)
    archive.unlink()


def download_capture_name(save_dir: Path, dataset_name: str, capture_name: str, capture_name_to_file_id: dict):
    source = capture_name_to_file_id[capture_name]
    target, temp, archive = _staging(save_dir, dataset_name, capture_name, '.zip')
    try:
        archive.unlink()
    except OSError:
        pass
    if source.endswith('.zip'):
        run_command(f'wget {source} -O {archive}', verbose=True)
    else:
        gdown.download('https://drive.google.com/uc?id=' + source, output=str(archive))
    _unzip(archive, temp)
    _move_download(target, temp, archive, ignore_macos=True)


@dataclass
class BlenderDownload(DatasetDownload):
    def download(self, save_dir: Path):
        target = save_dir / 'blender'
        if target.exists():
            shutil.rmtree(target)
        archive = save_dir / 'blender_data.zip'
        gdown.download('https://drive.google.com/uc?id=18JxhpWD-4ZmuFKLzKlAw-w5PpzZxXOcG', output=str(archive))
        _unzip(archive, save_dir)
        (save_dir / 'nerf_synthetic').rename(target)
        archive.unlink(missing_ok=True)


@dataclass
class Sitcoms3DDownload(DatasetDownload):
    def download(self, save_dir: Path):
        archive = save_dir / 'sitcoms3d.zip'
        gdown.download('https://drive.google.com/uc?id=1sgKr0ZO7BQC0FYinAnRSxobIWNucAST5', output=str(archive))
        _unzip(archive, save_dir)
        archive.unlink()
        if (save_dir / 'friends').exists():
            (save_dir / 'friends').rename(save_dir / 'sitcoms3d')


@dataclass
class NerfstudioDownload(DatasetDownload):
    capture_name: NerfstudioCaptureName = 'bww_entrance'

    def download(self, save_dir: Path):
        if self.capture_name == 'all':
            names = [key for key in nerfstudio_file_ids if key not in ('all', 'nerfstudio-dataset')]
        elif self.capture_name == 'nerfstudio-dataset':
            names = nerfstudio_dataset
        else:
            names = [self.capture_name]
        for name in names:
            download_capture_name(save_dir, 'nerfstudio', name, nerfstudio_file_ids)


@dataclass
class Record3dDownload(DatasetDownload):
    capture_name: Record3dCaptureName = 'bear'

    def download(self, save_dir: Path):
        download_capture_name(save_dir, 'record3d', self.capture_name, record3d_file_ids)


@dataclass
class DNerfDownload(DatasetDownload):
    def download(self, save_dir: Path):
        install_checks.check_curl_installed()
        target, archive = save_dir / 'dnerf', save_dir / 'dnerf_data.zip'
        if target.exists():
            shutil.rmtree(target)
        subprocess.run(['curl', '-L', 'https://www.dropbox.com/s/raw/0bf6fl0ye2vz3vr/data.zip', '-o', archive], check=True)
        _unzip(archive, save_dir)
        (save_dir / 'data').rename(target)
        archive.unlink(missing_ok=True)


def _curl_capture(save_dir, dataset, name, urls, suffix, zip_to_target=False, rename=False):
    assert name in urls, f'Capture name {name} not found in {urls.keys()}'
    target, temp, archive = _staging(save_dir, dataset, name, suffix)
    subprocess.run(['curl', '-L', urls[name], '-o', archive], check=True)
    if suffix == '.zip':
        _unzip(archive, target if zip_to_target else temp)
        if zip_to_target:
            return target
    elif suffix in ('.tar', '.tar.gz', '.tgz'):
        with tarfile.open(archive, 'r' if suffix == '.tar' else 'r:gz') as packed:
            packed.extractall(str(temp))
    else:
        raise NotImplementedError()
    _move_download(target, temp, archive, rename=rename)
    return target


@dataclass
class PhototourismDownload(DatasetDownload):
    capture_name: PhototourismCaptureName = 'brandenburg-gate'

    def download(self, save_dir: Path):
        install_checks.check_curl_installed()
        if self.capture_name == 'all':
            for name in phototourism_downloads:
                if name != 'all':
                    PhototourismDownload(capture_name=name).download(save_dir)
        else:
            _curl_capture(save_dir, 'phototourism', self.capture_name, phototourism_downloads, '.tar.gz')


@dataclass
class SDFstudioDemoDownload(DatasetDownload):
    dataset_name: SDFstudioCaptureName = 'sdfstudio-demo-data'

    def download(self, save_dir: Path):
        if self.dataset_name == 'all':
            for name in sdfstudio_downloads:
                if name != 'all':
                    SDFstudioDemoDownload(dataset_name=name).download(save_dir)
        else:
            assert self.dataset_name in sdfstudio_downloads, f'Capture name {self.dataset_name} not found in {sdfstudio_downloads.keys()}'
            _curl_capture(save_dir, 'sdfstudio', self.dataset_name, sdfstudio_downloads,
                          sdfstudio_downloads[self.dataset_name][-4:], zip_to_target=True)


@dataclass
class NeRFOSRDownload(DatasetDownload):
    capture_name: NeRFOSRCaptureName = 'europa'

    def download(self, save_dir: Path):
        if self.capture_name == 'all':
            for name in nerfosr_downloads:
                if name != 'all':
                    NeRFOSRDownload(capture_name=name).download(save_dir)
        else:
            _curl_capture(save_dir, 'nerfosr', self.capture_name, nerfosr_downloads, '.zip')


@dataclass
class Mill19Download(DatasetDownload):
    capture_name: Mill19CaptureName = 'building'

    def download(self, save_dir: Path) -> None:
        install_checks.check_curl_installed()
        if self.capture_name == 'all':
            for name in mill19_downloads:
                if name != 'all':
                    Mill19Download(capture_name=name).download(save_dir)
            return
        directory = _curl_capture(save_dir, 'mill19', self.capture_name, mill19_downloads, '.tgz', rename=True)
        document = {'frames': []}
        for split, prefix in (('train', 'train_'), ('val', 'eval_')):
            mapping = process_data_utils.copy_images(directory / split / 'rgbs', image_dir=directory / 'images',
                image_prefix=prefix, num_downscales=3, verbose=True, keep_image_dir=True)
            filenames = []
            for source, destination in mapping.items():
                meta = torch.load(source.parent.parent / 'metadata' / (source.stem + '.pt'), map_location='cpu')
                pose = torch.eye(4)
                pose[:3, :] = meta['c2w']
                name = str(Path('images') / destination.name)
                frame = dict(zip(('fl_x', 'fl_y', 'cx', 'cy'), [v.item() for v in meta['intrinsics'][:4]]))
                frame.update(file_path=name, w=meta['W'], h=meta['H'], transform_matrix=pose.tolist())
                document['frames'].append(frame)
                filenames.append(name)
            document[split + '_filenames'] = filenames
        with (directory / 'transforms.json').open('w') as stream:
            json.dump(document, stream, indent=4)
        for split in ('train', 'val'):
            shutil.rmtree(directory / split)


@dataclass
class NotInstalled(DatasetDownload):
    def main(self) -> None:
        pass


Commands = Union[
    Annotated[BlenderDownload, tyro.conf.subcommand(name='blender')],
    Annotated[Sitcoms3DDownload, tyro.conf.subcommand(name='sitcoms3d')],
    Annotated[NerfstudioDownload, tyro.conf.subcommand(name='nerfstudio')],
    Annotated[Record3dDownload, tyro.conf.subcommand(name='record3d')],
    Annotated[DNerfDownload, tyro.conf.subcommand(name='dnerf')],
    Annotated[PhototourismDownload, tyro.conf.subcommand(name='phototourism')],
    Annotated[SDFstudioDemoDownload, tyro.conf.subcommand(name='sdfstudio')],
    Annotated[NeRFOSRDownload, tyro.conf.subcommand(name='nerfosr')],
    Annotated[Mill19Download, tyro.conf.subcommand(name='mill19')],
]
try:
    import awscli
except ImportError:
    awscli = None
if awscli is None:
    Commands = Union[Commands, Annotated[NotInstalled, tyro.conf.subcommand(name='eyefultower', description='**Not installed.** Downloading EyefulTower data requires `pip install awscli`.')]]
else:
    from nerfstudio.scripts.downloads.eyeful_tower import EyefulTowerDownload
    Commands = Union[Commands, Annotated[EyefulTowerDownload, tyro.conf.subcommand(name='eyefultower')]]


def main(dataset: DatasetDownload):
    dataset.save_dir.mkdir(parents=True, exist_ok=True)
    dataset.download(dataset.save_dir)


def entrypoint():
    tyro.extras.set_accent_color('bright_yellow')
    main(tyro.cli(Commands))


def get_parser_fn():
    return tyro.extras.get_parser(Commands)


if __name__ == '__main__':
    entrypoint()
