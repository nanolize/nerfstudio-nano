from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Type

import torch

from nerfstudio.cameras.cameras import Cameras, CameraType
from nerfstudio.data.dataparsers.base_dataparser import DataParser, DataParserConfig, DataparserOutputs, Semantics
from nerfstudio.data.scene_box import SceneBox
from nerfstudio.utils.io import load_from_json


@dataclass
class Sitcoms3DDataParserConfig(DataParserConfig):
    _target: Type = field(default_factory=lambda: Sitcoms3D)
    data: Path = Path("data/sitcoms3d/TBBT-big_living_room")
    include_semantics: bool = True
    downscale_factor: int = 4
    scene_scale: float = 2.0


@dataclass
class Sitcoms3D(DataParser):
    config: Sitcoms3DDataParserConfig

    def _generate_dataparser_outputs(self, split="train"):
        cfg = self.config
        meta = load_from_json(cfg.data / "cameras.json")
        frames = meta["frames"]
        suffix = "" if cfg.downscale_factor == 1 else f"_{cfg.downscale_factor}"
        image_folder, label_folder = "images" + suffix, "segmentations" + suffix
        filenames = [cfg.data / image_folder / frame["image_name"] for frame in frames]
        intrinsics = torch.stack([torch.tensor(f["intrinsics"]) for f in frames])
        poses = torch.stack([torch.tensor(f["camtoworld"])[:3] for f in frames])
        rotation = torch.tensor([[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]])
        poses[:, :3] = rotation @ poses[:, :3]
        box = SceneBox(aabb=(rotation @ torch.tensor(meta["bbox"]).T).T)
        center = box.get_center()
        box.aabb -= center
        poses[..., 3] -= center
        factor = cfg.scene_scale / (box.aabb[1] - box.aabb[0]).max().item()
        box.aabb = box.aabb * factor
        poses[..., 3] *= factor
        metadata = {}
        if cfg.include_semantics:
            labels = [Path(str(p).replace(image_folder, str(Path(label_folder) / "thing")).replace(".jpg", ".png"))
                      for p in filenames]
            palette = load_from_json(cfg.data / "panoptic_classes.json")
            metadata["semantics"] = Semantics(
                filenames=labels, classes=palette["thing"], mask_classes=["person"],
                colors=torch.tensor(palette["thing_colors"], dtype=torch.float32) / 255,
            )
        cx, cy = intrinsics[:, 0, 2], intrinsics[:, 1, 2]
        assert (cx == cx[0]).all(), "Not all cameras have the same cx. Our Cameras class does not support this."
        assert (cy == cy[0]).all(), "Not all cameras have the same cy. Our Cameras class does not support this."
        cameras = Cameras(camera_to_worlds=poses, fx=intrinsics[:, 0, 0], fy=intrinsics[:, 1, 1],
                          cx=float(cx[0]), cy=float(cy[0]), camera_type=CameraType.PERSPECTIVE)
        cameras.rescale_output_resolution(scaling_factor=1.0 / cfg.downscale_factor)
        return DataparserOutputs(image_filenames=filenames, cameras=cameras, scene_box=box,
                                 metadata=metadata, dataparser_scale=factor)
