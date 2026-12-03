from __future__ import annotations
import io
from copy import deepcopy
from pathlib import Path
from typing import Dict, List, Literal
import numpy as np
import numpy.typing as npt
import torch
from torch import Tensor
from torch.utils.data import Dataset
from jaxtyping import Float, UInt8
from PIL import Image
from nerfstudio.cameras.cameras import Cameras
from nerfstudio.data.dataparsers.base_dataparser import DataparserOutputs
from nerfstudio.data.utils.data_utils import pil_to_numpy, get_image_mask_tensor_from_path


class InputDataset(Dataset):
    exclude_batch_keys_from_device: List[str] = ['image', 'mask']
    cameras: Cameras

    def __init__(self, dataparser_outputs: DataparserOutputs, scale_factor: float = 1.0, cache_compressed_images: bool = False):
        self._dataparser_outputs = dataparser_outputs
        self.scale_factor, self.cache_compressed_images = scale_factor, cache_compressed_images
        for name in ('scene_box', 'metadata', 'cameras'):
            setattr(self, name, deepcopy(getattr(dataparser_outputs, name)))
        self.cameras.rescale_output_resolution(scaling_factor=scale_factor)
        self.mask_color = self.metadata.get('mask_color')
        if cache_compressed_images:
            self.binary_images = [io.BytesIO(Path(p).read_bytes()) for p in self.image_filenames]
            self.binary_masks = [io.BytesIO(Path(p).read_bytes()) for p in (dataparser_outputs.mask_filenames or [])]

    def __len__(self):
        return len(self.image_filenames)

    def get_numpy_image(self, image_idx: int) -> npt.NDArray[np.uint8]:
        source = self.binary_images if self.cache_compressed_images else self.image_filenames
        im = Image.open(source[image_idx])
        if self.scale_factor != 1:
            im = im.resize(tuple(int(s * self.scale_factor) for s in im.size), Image.Resampling.BILINEAR)
        array = pil_to_numpy(im)
        if array.ndim == 2:
            array = np.repeat(array[..., None], 3, axis=-1)
        assert array.ndim == 3
        assert array.dtype == np.uint8
        assert array.shape[-1] in (3, 4), f'Image shape of {array.shape} is incorrect.'
        return array

    def _image_tensor(self, image_idx, byte):
        pixels = torch.from_numpy(self.get_numpy_image(image_idx))
        if not byte:
            pixels = pixels.to(torch.float32) / 255
        background = self._dataparser_outputs.alpha_color
        if background is not None and pixels.shape[-1] == 4:
            assert ((background >= 0) & (background <= 1)).all(), 'alpha color given is out of range between [0, 1].'
            alpha = pixels[..., 3:] / 255.0 if byte else pixels[..., 3:]
            pixels = pixels[..., :3] * alpha + background * (255.0 if byte else 1.0) * (1 - alpha)
            if byte:
                pixels = pixels.clamp(0, 255).to(torch.uint8)
        return pixels

    def get_image_float32(self, image_idx: int) -> Float[Tensor, 'image_height image_width num_channels']:
        return self._image_tensor(image_idx, False)

    def get_image_uint8(self, image_idx: int) -> UInt8[Tensor, 'image_height image_width num_channels']:
        return self._image_tensor(image_idx, True)

    def get_data(self, image_idx: int, image_type: Literal['uint8', 'float32'] = 'float32') -> Dict:
        if image_type not in ('uint8', 'float32'):
            raise NotImplementedError(f'image_type (={image_type}) getter was not implemented, use uint8 or float32')
        pixels = self.get_image_uint8(image_idx) if image_type == 'uint8' else self.get_image_float32(image_idx)
        data = dict(image_idx=image_idx, image=pixels)
        if self._dataparser_outputs.mask_filenames is not None:
            sources = self.binary_masks if self.cache_compressed_images else self._dataparser_outputs.mask_filenames
            data['mask'] = get_image_mask_tensor_from_path(sources[image_idx], self.scale_factor)
            assert data['mask'].shape[:2] == pixels.shape[:2], f"Mask and image have different shapes. Got {data['mask'].shape[:2]} and {pixels.shape[:2]}"
        if self.mask_color:
            data['image'] = torch.where(data['mask'] == 1, pixels, torch.ones_like(pixels) * torch.tensor(self.mask_color))
        data.update(self.get_metadata(data))
        return data

    def get_metadata(self, data: Dict) -> Dict:
        return {}

    def __getitem__(self, image_idx: int) -> Dict:
        return self.get_data(image_idx)

    @property
    def image_filenames(self) -> List[Path]:
        return self._dataparser_outputs.image_filenames
