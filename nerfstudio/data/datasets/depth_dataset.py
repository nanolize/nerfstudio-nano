import json
from pathlib import Path
from typing import Dict, Union

import numpy as np
import torch
from PIL import Image
from rich.progress import track

from nerfstudio.data.dataparsers.base_dataparser import DataparserOutputs
from nerfstudio.data.datasets.base_dataset import InputDataset
from nerfstudio.data.utils.data_utils import get_depth_image_from_path
from nerfstudio.model_components import losses
from nerfstudio.utils.misc import torch_compile
from nerfstudio.utils.rich_utils import CONSOLE


class DepthDataset(InputDataset):
    exclude_batch_keys_from_device = [*InputDataset.exclude_batch_keys_from_device, "depth_image"]

    def __init__(self, dataparser_outputs: DataparserOutputs, scale_factor: float = 1.0,
                 cache_compressed_images: bool = False):
        # The depth dataset historically leaves compressed-image caching disabled.
        super().__init__(dataparser_outputs, scale_factor=scale_factor)
        paths = dataparser_outputs.image_filenames
        if paths and dataparser_outputs.metadata.get("depth_filenames") is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            CONSOLE.print("[bold yellow] No depth data found! Generating pseudodepth...")
            losses.FORCE_PSEUDODEPTH_LOSS = True
            CONSOLE.print("[bold red] Using psueodepth: forcing depth loss to be ranking loss.")
            cache_path = paths[0].parent / "depths.npy"
            if cache_path.exists():
                CONSOLE.print("[bold yellow] Loading pseudodata depth from cache!")
                self.depths = torch.as_tensor(np.load(cache_path), device=device)
            else:
                manifest = self._find_transform(paths[0])
                if manifest is not None:
                    with manifest.open() as stream:
                        frames = json.load(stream)["frames"]
                    paths = [paths[0].parent / f["file_path"].split("/")[-1] for f in frames]
                estimator = torch_compile(torch.hub.load("isl-org/ZoeDepth", "ZoeD_NK", pretrained=True).to(device))
                predictions = []
                for position in track(range(len(paths)), description="Generating depth images"):
                    with Image.open(paths[position]) as source:
                        pixels = np.array(source, dtype=np.uint8)
                    if pixels.ndim == 2:
                        pixels = np.repeat(pixels[..., None], 3, axis=-1)
                    tensor = torch.from_numpy(pixels.astype(np.float32) / 255.0)
                    with torch.no_grad():
                        tensor = tensor.movedim(-1, 0)[None].to(device)
                        if tensor.shape[1] == 4:
                            tensor = tensor[:, :3]
                        predictions.append(estimator.infer(tensor).squeeze()[..., None])
                self.depths = torch.stack(predictions, dim=0)
                np.save(cache_path, self.depths.cpu().numpy())
            for metadata in (self.metadata, dataparser_outputs.metadata):
                metadata.update(depth_filenames=None, depth_unit_scale_factor=1.0)
        self.depth_filenames = self.metadata["depth_filenames"]
        self.depth_unit_scale_factor = self.metadata["depth_unit_scale_factor"]

    def get_metadata(self, data: Dict) -> Dict:
        index = data["image_idx"]
        if self.depth_filenames is not None:
            outputs = self._dataparser_outputs
            value = get_depth_image_from_path(
                filepath=self.depth_filenames[index],
                height=int(outputs.cameras.height[index]), width=int(outputs.cameras.width[index]),
                scale_factor=outputs.dataparser_scale * self.depth_unit_scale_factor,
            )
        else:
            value = self.depths[index]
        return {"depth_image": value}

    def _find_transform(self, image_path: Path) -> Union[Path, None]:
        for directory in image_path.parents:
            candidate = directory / "transforms.json"
            if candidate.exists():
                return candidate
        return None
