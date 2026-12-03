from dataclasses import dataclass, field
from pathlib import Path
from typing import Type
import numpy as np
import torch
from nerfstudio.cameras.cameras import Cameras
from nerfstudio.data.dataparsers.base_dataparser import DataParser, DataParserConfig, DataparserOutputs, Semantics
from nerfstudio.data.scene_box import SceneBox


@dataclass
class MinimalDataParserConfig(DataParserConfig):
    _target: Type = field(default_factory=lambda: MinimalDataParser)
    data: Path = Path('/home/nikhil/nerfstudio-main/tests/data/lego_test/minimal_parser')


@dataclass
class MinimalDataParser(DataParser):
    config: MinimalDataParserConfig
    def _generate_dataparser_outputs(self, split='train'):
        with np.load(self.config.data / f'{split}.npz', allow_pickle=True) as archive:
            def paths(key):
                return [self.config.data / p for p in archive[key].tolist()]
            spec = archive['cameras'].item()
            camera = {k: torch.from_numpy(spec[k]) for k in ('fx', 'fy', 'cx', 'cy', 'height', 'width', 'camera_type')}
            camera.update(camera_to_worlds=torch.from_numpy(spec['camera_to_worlds'])[:, :3, :4])
            for k in ('times', 'distortion_params'):
                camera[k] = torch.from_numpy(spec[k]) if k in spec else None
            metadata = {}
            if 'semantics' in archive:
                labels = archive['semantics'].item()
                metadata['semantics'] = Semantics([self.config.data / p for p in labels['filenames'].tolist()], labels['classes'].tolist(), torch.from_numpy(labels['colors']), labels['mask_classes'].tolist())
            transform = archive['applied_transform'].astype(np.float32) if 'applied_transform' in archive else torch.eye(4)[:3]
            assert transform.shape == (3, 4)
            return DataparserOutputs(paths('image_filenames'), Cameras(**camera), scene_box=SceneBox(torch.from_numpy(archive['scene_box'])), mask_filenames=paths('mask_filenames') if 'mask_filenames' in archive else None, metadata=metadata, dataparser_scale=float(archive['applied_scale']) if 'applied_scale' in archive else 1.0, dataparser_transform=transform)
