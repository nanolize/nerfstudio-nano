import random
import warnings
from dataclasses import dataclass, field
from typing import Dict, Optional, Type, Union
import torch
from torch import Tensor
from jaxtyping import Int
from nerfstudio.configs.base_config import InstantiateConfig
from nerfstudio.data.utils.pixel_sampling_utils import divide_rays_per_image, erode_mask


@dataclass
class PixelSamplerConfig(InstantiateConfig):
    _target: Type = field(default_factory=lambda: PixelSampler)
    num_rays_per_batch: int = 4096
    keep_full_image: bool = False
    is_equirectangular: bool = False
    ignore_mask: bool = False
    fisheye_crop_radius: Optional[float] = None
    rejection_sample_mask: bool = True
    max_num_iterations: int = 100


class PixelSampler:
    def __init__(self, config: PixelSamplerConfig, **kwargs) -> None:
        self.config, self.kwargs = config, kwargs
        for key in ('num_rays_per_batch', 'keep_full_image', 'is_equirectangular', 'fisheye_crop_radius'):
            if key in kwargs:
                setattr(config, key, kwargs[key])
        self.set_num_rays_per_batch(config.num_rays_per_batch)

    def set_num_rays_per_batch(self, num_rays_per_batch: int):
        self.num_rays_per_batch = num_rays_per_batch

    @staticmethod
    def _uniform(count, shape, device):
        return (torch.rand(count, 3, device=device) * torch.tensor(shape, device=device)).long()

    def rejection_sample_mask(self, mask: Tensor, num_samples: int, num_images: int, image_height: int, image_width: int, device: Union[torch.device, str]) -> Int[Tensor, 'batch_size 3']:
        dimensions = (num_images, image_height, image_width)
        picked = self._uniform(num_samples, dimensions, device)
        num_valid = 0
        for _ in range(self.config.max_num_iterations):
            valid = mask.squeeze(-1)[tuple(picked.T)].bool()
            num_valid = int(valid.sum())
            if num_valid == num_samples:
                break
            picked[~valid] = self._uniform(num_samples - num_valid, dimensions, device)
        if num_valid != num_samples:
            warnings.warn('''
                Masked sampling failed, mask is either empty or mostly empty.
                Reverting behavior to non-rejection sampling. Consider setting
                pipeline.datamanager.pixel-sampler.rejection-sample-mask to False
                or increasing pipeline.datamanager.pixel-sampler.max-num-iterations
                ''')
            self.config.rejection_sample_mask = False
            choices = mask.squeeze().nonzero().to(device)
            picked = choices[random.sample(range(len(choices)), num_samples)]
        return picked

    def sample_method(self, batch_size: int, num_images: int, image_height: int, image_width: int, mask: Optional[Tensor] = None, device: Union[torch.device, str] = 'cpu') -> Int[Tensor, 'batch_size 3']:
        if isinstance(mask, Tensor) and not self.config.ignore_mask:
            if self.config.rejection_sample_mask:
                return self.rejection_sample_mask(mask, batch_size, num_images, image_height, image_width, device)
            candidates = mask[..., 0].nonzero()
            return candidates[random.sample(range(len(candidates)), batch_size)]
        return self._uniform(batch_size, (num_images, image_height, image_width), device)

    def sample_method_equirectangular(self, batch_size: int, num_images: int, image_height: int, image_width: int, mask: Optional[Tensor] = None, device: Union[torch.device, str] = 'cpu') -> Int[Tensor, 'batch_size 3']:
        if isinstance(mask, Tensor) and not self.config.ignore_mask:
            return self.sample_method(batch_size, num_images, image_height, image_width, mask, device)
        camera = torch.rand(batch_size, device=device)
        latitude = (1 - 2 * torch.rand(batch_size, device=device)).acos() / torch.pi
        longitude = torch.rand(batch_size, device=device)
        return (torch.stack([camera * num_images, latitude * image_height, longitude * image_width], -1)).floor().long()

    def sample_method_fisheye(self, batch_size: int, num_images: int, image_height: int, image_width: int, mask: Optional[Tensor] = None, device: Union[torch.device, str] = 'cpu') -> Int[Tensor, 'batch_size 3']:
        if isinstance(mask, Tensor) and not self.config.ignore_mask:
            return self.sample_method(batch_size, num_images, image_height, image_width, mask, device)
        result = torch.empty(batch_size, 3, dtype=torch.long, device=device)
        missing = torch.ones(batch_size, dtype=torch.bool, device=device)
        while missing.any():
            count = int(missing.sum())
            draws = torch.rand(count, 2, device=device)
            assert self.config.fisheye_crop_radius is not None
            radius = draws[:, 0].sqrt() * self.config.fisheye_crop_radius
            angle = draws[:, 1] * (2 * torch.pi)
            xy = torch.stack((radius * angle.sin() + image_height // 2, radius * angle.cos() + image_width // 2), -1).long()
            result[missing] = torch.cat((torch.randint(num_images, (count, 1), device=device), xy), -1)
            missing = (result[:, 1] < 0) | (result[:, 1] >= image_height) | (result[:, 2] < 0) | (result[:, 2] >= image_width)
        return result

    def collate_image_dataset_batch(self, batch: Dict, num_rays_per_batch: int, keep_full_image: bool = False):
        images = batch['image']
        sampler = self.sample_method
        if self.config.is_equirectangular:
            sampler = self.sample_method_equirectangular
        elif self.config.fisheye_crop_radius is not None:
            sampler = self.sample_method_fisheye
        indices = sampler(num_rays_per_batch, *images.shape[:3], mask=batch.get('mask'), device=images.device)
        camera, y, x = indices.T.cpu()
        output = {k: v[camera, y, x] for k, v in batch.items() if k != 'image_idx' and v is not None}
        assert len(output['image']) == num_rays_per_batch
        indices[:, 0] = batch['image_idx'][camera]
        output['indices'] = indices
        if keep_full_image:
            output['full_image'] = images
        return output

    def collate_image_dataset_batch_list(self, batch: Dict, num_rays_per_batch: int, keep_full_image: bool = False):
        assert num_rays_per_batch % 2 == 0, 'num_rays_per_batch must be divisible by 2'
        values = {key: [] for key in batch if key not in ('image_idx', 'mask')}
        chunks = []
        for i, count in enumerate(divide_rays_per_image(num_rays_per_batch, len(batch['image']))):
            im = batch['image'][i]
            sampler = self.sample_method
            mask = None
            if 'mask' in batch:
                mask = batch['mask'][i][None]
            elif self.config.is_equirectangular:
                sampler = self.sample_method_equirectangular
            idx = sampler(count, 1, *im.shape[:2], mask=mask, device=im.device)
            idx[:, 0] = i
            chunks.append(idx)
            for key in values:
                values[key].append(batch[key][i][idx[:, 1], idx[:, 2]])
        output = {k: torch.cat(v) for k, v in values.items()}
        assert len(output['image']) == num_rays_per_batch
        indices = torch.cat(chunks)
        indices[:, 0] = batch['image_idx'][indices[:, 0]]
        output['indices'] = indices
        if keep_full_image:
            output['full_image'] = batch['image']
        return output

    def sample(self, image_batch: Dict):
        images = image_batch['image']
        if isinstance(images, list):
            collate = self.collate_image_dataset_batch_list
        elif isinstance(images, Tensor):
            collate = self.collate_image_dataset_batch
        else:
            raise ValueError("image_batch['image'] must be a list or torch.Tensor")
        return collate(image_batch, self.num_rays_per_batch, self.config.keep_full_image)


@dataclass
class PatchPixelSamplerConfig(PixelSamplerConfig):
    _target: Type = field(default_factory=lambda: PatchPixelSampler)
    patch_size: int = 32


class PatchPixelSampler(PixelSampler):
    def __init__(self, config: PatchPixelSamplerConfig, **kwargs) -> None:
        super().__init__(config, **kwargs)
        config.patch_size = kwargs.get('patch_size', config.patch_size)

    def set_num_rays_per_batch(self, num_rays_per_batch: int):
        area = self.config.patch_size ** 2
        self.num_rays_per_batch = num_rays_per_batch // area * area

    def sample_method(self, batch_size: int, num_images: int, image_height: int, image_width: int, mask: Optional[Tensor] = None, device: Union[torch.device, str] = 'cpu') -> Int[Tensor, 'batch_size 3']:
        side = self.config.patch_size
        count = batch_size // side ** 2
        offset = 0
        if isinstance(mask, Tensor) and not self.config.ignore_mask:
            offset = side // 2
            eroded = erode_mask(mask.permute(0, 3, 1, 2).float(), offset)
            if self.config.rejection_sample_mask:
                anchors = self.rejection_sample_mask(eroded, count, num_images, image_height, image_width, device)
            else:
                valid = eroded[:, 0].nonzero().to(device)
                anchors = valid[random.sample(range(len(valid)), count)]
        else:
            anchors = torch.rand(count, 3, device=device) * torch.tensor([num_images, image_height - side, image_width - side], device=device)
        grid = torch.cartesian_prod(torch.arange(side, device=device), torch.arange(side, device=device)) - offset
        patches = anchors[:, None, :].expand(-1, side ** 2, -1).clone()
        patches[..., 1:] += grid
        return patches.floor().long().reshape(-1, 3)


@dataclass
class PairPixelSamplerConfig(PixelSamplerConfig):
    _target: Type = field(default_factory=lambda: PairPixelSampler)
    radius: int = 2


class PairPixelSampler(PixelSampler):
    def __init__(self, config: PairPixelSamplerConfig, **kwargs) -> None:
        super().__init__(config, **kwargs)
        self.radius = config.radius
        self.rays_to_sample = config.num_rays_per_batch // 2

    def sample_method(self, batch_size: Optional[int], num_images: int, image_height: int, image_width: int, mask: Optional[Tensor] = None, device: Union[torch.device, str] = 'cpu') -> Int[Tensor, 'batch_size 3']:
        count = self.rays_to_sample
        if batch_size is not None:
            assert int(batch_size) % 2 == 0, f'PairPixelSampler can only return batch sizes in multiples of two (got {batch_size})'
            count = batch_size // 2
        r = self.radius
        if isinstance(mask, Tensor) and not self.config.ignore_mask:
            eroded = erode_mask(mask.permute(0, 3, 1, 2).float(), r)
            if self.config.rejection_sample_mask:
                centers = self.rejection_sample_mask(eroded, count, num_images, image_height, image_width, device)
            else:
                valid = eroded[:, 0].nonzero().to(device)
                centers = valid[random.sample(range(len(valid)), count)]
        else:
            centers = torch.cat([torch.randint(a, b, (count, 1), device=device) for a, b in ((0, num_images), (r, image_height-r), (r, image_width-r))], -1)
        neighbours = centers.clone()
        neighbours[:, 1:] += torch.randint(-r, r, (count, 2), device=device)
        return torch.stack((centers, neighbours), 1).reshape(-1, 3)
