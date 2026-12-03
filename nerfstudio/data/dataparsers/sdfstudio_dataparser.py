from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Type

import torch

from nerfstudio.cameras import camera_utils
from nerfstudio.cameras.cameras import Cameras, CameraType
from nerfstudio.data.dataparsers.base_dataparser import DataParser, DataParserConfig, DataparserOutputs
from nerfstudio.data.scene_box import SceneBox
from nerfstudio.utils.io import load_from_json


@dataclass
class SDFStudioDataParserConfig(DataParserConfig):
    _target: Type = field(default_factory=lambda: SDFStudio)
    data: Path = Path("data/DTU/scan65")
    include_mono_prior: bool = False
    depth_unit_scale_factor: float = 1e-3
    include_foreground_mask: bool = False
    downscale_factor: int = 1
    scene_scale: float = 2.0
    skip_every_for_val_split: int = 1
    auto_orient: bool = True


@dataclass
class SDFStudio(DataParser):
    config: SDFStudioDataParserConfig

    def _generate_dataparser_outputs(self, split="train"):
        cfg = self.config
        meta = load_from_json(cfg.data / "meta_data.json")
        frames = meta["frames"]
        if split != "train" and cfg.skip_every_for_val_split >= 1:
            frames = frames[::cfg.skip_every_for_val_split]
        calibration = torch.stack([torch.tensor(f["intrinsics"]) for f in frames])
        original_poses = torch.stack([torch.tensor(f["camtoworld"]) for f in frames])
        poses = original_poses.clone()
        poses[:, :3, 1:3] = -poses[:, :3, 1:3]
        transform = None
        if cfg.auto_orient:
            poses, transform = camera_utils.auto_orient_and_center_poses(poses, method="up", center_method="none")
        prior_frames = [f for f in frames if f.get("mono_depth_path") is not None and f.get("mono_normal_path") is not None]
        cameras = Cameras(
            camera_to_worlds=poses[:, :3, :4], fx=calibration[:, 0, 0], fy=calibration[:, 1, 1],
            cx=calibration[:, 0, 2], cy=calibration[:, 1, 2], height=meta["height"], width=meta["width"],
            camera_type=CameraType.PERSPECTIVE,
        )
        if cfg.include_mono_prior:
            assert meta["has_mono_prior"], f"no mono prior in {cfg.data}"
        # Prior normals use the unconverted OpenCV camera matrices.
        metadata = dict(
            depth_filenames=[cfg.data / f["mono_depth_path"] for f in prior_frames] or None,
            normal_filenames=[cfg.data / f["mono_normal_path"] for f in prior_frames] or None,
            camera_to_worlds=original_poses if len(original_poses) else None, transform=transform,
            include_mono_prior=cfg.include_mono_prior, depth_unit_scale_factor=cfg.depth_unit_scale_factor,
        )
        return DataparserOutputs(
            image_filenames=[cfg.data / f["rgb_path"] for f in frames], cameras=cameras,
            scene_box=SceneBox(aabb=torch.tensor(meta["scene_box"]["aabb"], dtype=torch.float32)), metadata=metadata,
        )
