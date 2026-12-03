from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Optional, Tuple, Type
import numpy as np
import pyquaternion
import torch
from nerfstudio.cameras.cameras import Cameras, CameraType
from nerfstudio.data.dataparsers.base_dataparser import DataParser, DataParserConfig, DataparserOutputs
from nerfstudio.data.scene_box import SceneBox
from nerfstudio.data.utils.dataparsers_utils import get_train_eval_split_fraction


def rotation_translation_to_pose(r_quat, t_vec):
    result = np.eye(4)
    result[:3, :3] = pyquaternion.Quaternion(r_quat).rotation_matrix
    result[:3, 3] = np.asarray(t_vec)
    return result


@dataclass
class NuScenesDataParserConfig(DataParserConfig):
    _target: Type = field(default_factory=lambda: NuScenes)
    data: Path = Path('scene-0103')
    data_dir: Path = Path('/mnt/local/NuScenes')
    version: Literal['v1.0-mini', 'v1.0-trainval'] = 'v1.0-mini'
    cameras: Tuple[Literal['FRONT', 'FRONT_LEFT', 'FRONT_RIGHT', 'BACK', 'BACK_LEFT', 'BACK_RIGHT'], ...] = ('FRONT',)
    mask_dir: Optional[Path] = None
    train_split_fraction: float = 0.9
    verbose: bool = False


@dataclass
class NuScenes(DataParser):
    config: NuScenesDataParserConfig
    def _generate_dataparser_outputs(self, split='train'):
        from nuscenes.nuscenes import NuScenes as NuScenesDatabase
        cfg = self.config
        db = NuScenesDatabase(version=cfg.version, dataroot=str(cfg.data_dir.absolute()), verbose=cfg.verbose)
        channels = ['CAM_' + name for name in cfg.cameras]
        assert len(channels) == 1, 'waiting on multiple camera support'
        samples = sorted((s for s in db.sample if db.get('scene', s['scene_token'])['name'] == str(cfg.data)), key=lambda s: (s['scene_token'], s['timestamp']))
        images, masks, intrinsics, poses = [], [], [], []
        for sample in samples:
            for channel in channels:
                image = db.get('sample_data', sample['data'][channel])
                sensor = db.get('calibrated_sensor', image['calibrated_sensor_token'])
                ego = db.get('ego_pose', image['ego_pose_token'])
                pose = rotation_translation_to_pose(ego['rotation'], ego['translation']) @ rotation_translation_to_pose(sensor['rotation'], sensor['translation'])
                # NuScenes world axes map to (-x,-y,z), and camera y,z reverse.
                pose[:2] *= -1
                pose[:3, 1:3] *= -1
                poses.append(pose)
                intrinsics.append(sensor['camera_intrinsic'])
                images.append(cfg.data_dir / image['filename'])
                masks.append((cfg.mask_dir or Path('')) / 'masks' / channel / Path(image['filename']).name.replace('jpg', 'png'))
        pose = torch.tensor(np.stack(poses), dtype=torch.float32)
        intrinsic = torch.tensor(np.array(intrinsics), dtype=torch.float32)
        pose[:, :3, 3] -= pose[:, :3, 3].mean(0)
        pose[:, :3, 3] /= pose[:, :3, 3].abs().max()
        if split not in ('train', 'val', 'test'):
            raise ValueError(f'Unknown dataparser split {split}')
        indices = get_train_eval_split_fraction(samples, cfg.train_split_fraction)[split != 'train']
        intrinsic = intrinsic[indices]
        cameras = Cameras(camera_to_worlds=pose[indices, :3, :4], fx=intrinsic[:, 0, 0].clone(), fy=intrinsic[:, 1, 1].clone(), cx=intrinsic[:, 0, 2].clone(), cy=intrinsic[:, 1, 2].clone(), height=900, width=1600, camera_type=CameraType.PERSPECTIVE)
        return DataparserOutputs([images[i] for i in indices], cameras, scene_box=SceneBox(torch.tensor([[-1.]*3, [1.]*3])), mask_filenames=[masks[i] for i in indices] if cfg.mask_dir is not None else None)
