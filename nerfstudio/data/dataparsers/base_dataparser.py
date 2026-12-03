from __future__ import annotations
import json
from abc import abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Type
import torch
from torch import Tensor
from jaxtyping import Float
from nerfstudio.configs import base_config as cfg
from nerfstudio.cameras.cameras import Cameras
from nerfstudio.data.scene_box import SceneBox


@dataclass
class Semantics:
    filenames: List[Path]
    classes: List[str]
    colors: Tensor
    mask_classes: List[str] = field(default_factory=list)


@dataclass
class DataparserOutputs:
    image_filenames: List[Path]
    cameras: Cameras
    alpha_color: Optional[Float[Tensor, '3']] = None
    scene_box: SceneBox = field(default_factory=lambda: SceneBox(torch.tensor([[-1]*3, [1]*3])))
    mask_filenames: Optional[List[Path]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    dataparser_transform: Float[Tensor, '3 4'] = field(default_factory=lambda: torch.eye(4)[:3])
    dataparser_scale: float = 1.0

    def as_dict(self) -> dict:
        return self.__dict__

    def save_dataparser_transform(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(dict(transform=self.dataparser_transform.tolist(), scale=float(self.dataparser_scale)), indent=4), encoding='UTF-8')

    def transform_poses_to_original_space(self, poses: Float[Tensor, 'num_poses 3 4'], camera_convention: Literal['opengl', 'opencv'] = 'opencv') -> Float[Tensor, 'num_poses 3 4']:
        return transform_poses_to_original_space(poses, self.dataparser_transform, self.dataparser_scale, camera_convention)


@dataclass
class DataParserConfig(cfg.InstantiateConfig):
    _target: Type = field(default_factory=lambda: DataParser)
    data: Path = Path()


@dataclass
class DataParser:
    config: DataParserConfig
    includes_time: bool = False

    def __init__(self, config: DataParserConfig):
        self.config = config

    @abstractmethod
    def _generate_dataparser_outputs(self, split: str = 'train', **kwargs: Optional[Dict]) -> DataparserOutputs:
        pass

    def get_dataparser_outputs(self, split: str = 'train', **kwargs: Optional[Dict]) -> DataparserOutputs:
        return self._generate_dataparser_outputs(split, **kwargs)


def transform_poses_to_original_space(poses: Float[Tensor, 'num_poses 3 4'], applied_transform: Float[Tensor, '3 4'], applied_scale: float, camera_convention: Literal['opengl', 'opencv'] = 'opencv') -> Float[Tensor, 'num_poses 3 4']:
    homogeneous = torch.eye(4, dtype=poses.dtype, device=poses.device).repeat(len(poses), 1, 1)
    homogeneous[:, :3] = poses
    homogeneous[:, :3, 3] /= applied_scale
    transform = torch.eye(4, dtype=applied_transform.dtype, device=applied_transform.device)
    transform[:3] = applied_transform
    result = (transform.inverse() @ homogeneous)[:, :3]
    if camera_convention not in ('opengl', 'opencv'):
        raise ValueError(f'Camera convention {camera_convention} is not supported.')
    if camera_convention == 'opencv':
        result[:, :, 1:3] = -result[:, :, 1:3]
    return result
