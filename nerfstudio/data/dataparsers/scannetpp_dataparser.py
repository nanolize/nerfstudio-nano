from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Type

import numpy as np
import torch

from nerfstudio.cameras import camera_utils
from nerfstudio.cameras.cameras import CAMERA_MODEL_TO_TYPE, Cameras, CameraType
from nerfstudio.data.dataparsers.base_dataparser import DataParser, DataParserConfig, DataparserOutputs
from nerfstudio.data.dataparsers.phototourism_dataparser import _cube, _normalize_poses
from nerfstudio.utils.io import load_from_json
from nerfstudio.utils.rich_utils import CONSOLE


@dataclass
class ScanNetppDataParserConfig(DataParserConfig):
    _target: Type = field(default_factory=lambda: ScanNetpp)
    data: Path = Path("scannetpp/410c470782")
    scale_factor: float = 1.0
    scene_scale: float = 1.5
    orientation_method: Literal["pca", "up", "vertical", "none"] = "up"
    center_method: Literal["poses", "focus", "none"] = "poses"
    auto_scale_poses: bool = True
    images_dir: Path = Path("dslr/resized_images")
    masks_dir: Path = Path("dslr/resized_anon_masks")
    transforms_path: Path = Path("dslr/nerfstudio/transforms.json")


@dataclass
class ScanNetpp(DataParser):
    config: ScanNetppDataParserConfig

    def _generate_dataparser_outputs(self, split="train"):
        cfg = self.config
        assert cfg.data.exists(), f"Data directory {cfg.data} does not exist."
        meta = load_from_json(cfg.data / cfg.transforms_path)
        frames = sorted(meta["frames"] + meta["test_frames"], key=lambda f: f["file_path"])
        held_out = {f["file_path"] for f in meta["test_frames"]}
        images = [cfg.data / cfg.images_dir / f["file_path"] for f in frames]
        masks = [cfg.data / cfg.masks_dir / f["mask_path"] for f in frames
                 if meta.get("has_mask", True) and "mask_path" in f]
        assert not masks or len(masks) == len(images), """
        Different number of image and mask filenames.
        You should check that mask_path is specified for every frame (or zero frames) in transforms.json.
        """
        if split not in ("train", "val", "test"):
            raise ValueError(f"Unknown dataparser split {split}")
        selected = [i for i, f in enumerate(frames) if (f["file_path"] not in held_out) == (split == "train")]
        method = meta.get("orientation_override", cfg.orientation_method)
        if "orientation_override" in meta:
            CONSOLE.log(f"[yellow] Dataset is overriding orientation method to {method}")
        raw = torch.tensor(np.array([f["transform_matrix"] for f in frames]), dtype=torch.float32)
        poses, transform, factor = _normalize_poses(raw, cfg, method)
        poses = poses[torch.tensor(selected, dtype=torch.long)]
        radius = cfg.scene_scale
        if not cfg.auto_scale_poses:
            radius *= float(poses[:, :3, 3].abs().max())
        distortion = camera_utils.get_distortion_params(
            **{name: float(meta.get(name, 0)) for name in ("k1", "k2", "k3", "k4", "p1", "p2")}
        )
        cameras = Cameras(
            camera_to_worlds=poses[:, :3, :4], fx=float(meta["fl_x"]), fy=float(meta["fl_y"]),
            cx=float(meta["cx"]), cy=float(meta["cy"]), height=int(meta["h"]), width=int(meta["w"]),
            distortion_params=distortion,
            camera_type=CAMERA_MODEL_TO_TYPE[meta["camera_model"]] if "camera_model" in meta else CameraType.PERSPECTIVE,
        )
        return DataparserOutputs(
            image_filenames=[images[i] for i in selected],
            mask_filenames=([masks[i] for i in selected] or None) if masks else None,
            cameras=cameras, scene_box=_cube(radius), metadata={},
            dataparser_scale=factor, dataparser_transform=transform,
        )
