from pathlib import Path
from typing import Dict

import numpy as np
import torch
from torch import Tensor

from nerfstudio.data.dataparsers.base_dataparser import DataparserOutputs
from nerfstudio.data.datasets.base_dataset import InputDataset


class SDFDataset(InputDataset):
    exclude_batch_keys_from_device = [*InputDataset.exclude_batch_keys_from_device, "depth", "normal"]

    def __init__(self, dataparser_outputs: DataparserOutputs, scale_factor: float = 1.0):
        super().__init__(dataparser_outputs, scale_factor=scale_factor)
        for key in ("depth_filenames", "normal_filenames", "camera_to_worlds", "transform", "include_mono_prior"):
            setattr(self, key, self.metadata[key])

    def get_metadata(self, data: Dict) -> Dict:
        if not self.include_mono_prior:
            return {}
        index = data["image_idx"]
        depth, normal = self.get_depths_and_normals(
            self.depth_filenames[index], self.normal_filenames[index], self.camera_to_worlds[index]
        )
        return dict(depth=depth, normal=normal)

    def get_depths_and_normals(self, depth_filepath: Path, normal_filename: Path, camtoworld: Tensor):
        depth = torch.as_tensor(np.load(depth_filepath), dtype=torch.float32)
        values = torch.as_tensor(np.load(normal_filename) * 2.0 - 1.0, dtype=torch.float32)
        # Omnidata normals are CHW in [0, 1]; return unit world normals in HWC.
        flat = torch.nn.functional.normalize(values.flatten(1), dim=0)
        world = (camtoworld[:3, :3] @ flat).T.reshape(*values.shape[1:], 3)
        if self.transform is not None:
            world = (self.transform[:3, :3] @ world.reshape(-1, 3).T).T.reshape(world.shape)
        return depth, world
