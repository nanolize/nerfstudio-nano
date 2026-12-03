from pathlib import Path
from typing import IO, List, Tuple, Union
import cv2
import numpy as np
import torch
from PIL import Image
from PIL.Image import Image as PILImage


def pil_to_numpy(im: PILImage) -> np.ndarray:
    return np.array(im, copy=True)


def _read_resized(filepath, scale_factor):
    im = Image.open(filepath)
    if scale_factor != 1:
        im = im.resize(tuple(int(d * scale_factor) for d in im.size), Image.Resampling.NEAREST)
    return im


def get_image_mask_tensor_from_path(filepath: Union[Path, IO[bytes]], scale_factor: float = 1.0) -> torch.Tensor:
    data = torch.from_numpy(pil_to_numpy(_read_resized(filepath, scale_factor))).bool()[..., None]
    if data.ndim != 3:
        raise ValueError('The mask image should have 1 channel')
    return data


def get_semantics_and_mask_tensors_from_path(filepath: Path, mask_indices: Union[List, torch.Tensor], scale_factor: float = 1.0) -> Tuple[torch.Tensor, torch.Tensor]:
    labels = torch.from_numpy(np.array(_read_resized(filepath, scale_factor), dtype=np.int64))[..., None]
    if isinstance(mask_indices, list):
        mask_indices = torch.tensor(mask_indices, dtype=torch.int64).reshape(1, 1, -1)
    return labels, ~(labels == mask_indices).any(-1, keepdim=True)


def get_depth_image_from_path(filepath: Path, height: int, width: int, scale_factor: float, interpolation: int = cv2.INTER_NEAREST) -> torch.Tensor:
    raw = np.load(filepath) if filepath.suffix == '.npy' else cv2.imread(str(filepath.absolute()), cv2.IMREAD_ANYDEPTH)
    resized = cv2.resize(raw.astype(np.float32) * scale_factor, (width, height), interpolation=interpolation)
    return torch.from_numpy(resized[..., None])


def identity_collate(x):
    return x
