from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Type

import numpy as np
import torch

from nerfstudio.cameras import camera_utils
from nerfstudio.cameras.cameras import Cameras, CameraType
from nerfstudio.data.dataparsers.base_dataparser import DataParser, DataParserConfig, DataparserOutputs
from nerfstudio.data.scene_box import SceneBox
from nerfstudio.data.utils.colmap_parsing_utils import read_cameras_binary, read_images_binary
from nerfstudio.utils.rich_utils import CONSOLE


def _split_indices(count, fraction, split):
    training_count = math.ceil(fraction * count)
    train = np.linspace(0, count - 1, training_count, dtype=int)
    evaluation = np.setdiff1d(np.arange(count), train)
    assert evaluation.size == count - training_count
    if split not in ("train", "val", "test"):
        raise ValueError(f"Unknown dataparser split {split}")
    return train if split == "train" else evaluation


def _normalize_poses(poses, config, method):
    oriented, transform = camera_utils.auto_orient_and_center_poses(
        poses, method=method, center_method=config.center_method
    )
    factor = 1.0
    if config.auto_scale_poses:
        factor = factor / float(oriented[:, :3, 3].abs().max())
    factor *= config.scale_factor
    oriented[:, :3, 3] *= factor
    return oriented, transform, factor


def _cube(radius):
    return SceneBox(aabb=torch.tensor([-1.0, 1.0], dtype=torch.float32)[:, None].repeat(1, 3) * radius)


@dataclass
class PhototourismDataParserConfig(DataParserConfig):
    _target: Type = field(default_factory=lambda: Phototourism)
    data: Path = Path("data/phototourism/brandenburg-gate")
    scale_factor: float = 3.0
    alpha_color: str = "white"
    train_split_fraction: float = 0.9
    scene_scale: float = 1.0
    orientation_method: Literal["pca", "up", "vertical", "none"] = "up"
    center_method: Literal["poses", "focus", "none"] = "poses"
    auto_scale_poses: bool = True


@dataclass
class Phototourism(DataParser):
    config: PhototourismDataParserConfig

    def __init__(self, config: PhototourismDataParserConfig):
        super().__init__(config=config)
        self.data: Path = config.data

    def _generate_dataparser_outputs(self, split="train"):
        with CONSOLE.status(f"[bold green]Reading phototourism images and poses for {split} split..."):
            calibration = read_cameras_binary(self.data / "dense/sparse/cameras.bin")
            images = read_images_binary(self.data / "dense/sparse/images.bin")
        matrices, intrinsics, filenames = [], [], []
        for identifier, camera in calibration.items():
            assert camera.model == "PINHOLE", "Only pinhole (perspective) camera model is supported at the moment"
            image = images[identifier]
            extrinsic = torch.eye(4, dtype=torch.float64)
            extrinsic[:3, :3] = torch.as_tensor(image.qvec2rotmat())
            extrinsic[:3, 3] = torch.as_tensor(image.tvec).reshape(3)
            matrices.append(torch.linalg.inv(extrinsic))
            intrinsics.append(camera.params[:4])
            filenames.append(self.data / "dense/images" / image.name)
        poses = torch.stack(matrices).float()
        poses[..., 1:3] = -poses[..., 1:3]
        params = torch.tensor(np.array(intrinsics), dtype=torch.float32)
        indices = torch.as_tensor(_split_indices(len(filenames), self.config.train_split_fraction, split), dtype=torch.long)
        poses, transform, factor = _normalize_poses(poses, self.config, self.config.orientation_method)
        cameras = Cameras(camera_to_worlds=poses[:, :3, :4], fx=params[:, 0], fy=params[:, 1],
                          cx=params[:, 2], cy=params[:, 3], camera_type=CameraType.PERSPECTIVE)[indices]
        filenames = [filenames[i] for i in indices]
        assert len(cameras) == len(filenames)
        return DataparserOutputs(
            image_filenames=filenames, cameras=cameras, scene_box=_cube(self.config.scene_scale),
            dataparser_transform=transform, dataparser_scale=factor,
        )
