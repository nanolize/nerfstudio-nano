import math
from typing import List
import torch
from torch import Tensor
from jaxtyping import Float


def dilate(tensor: Float[Tensor, 'bs 1 H W'], kernel_size=3) -> Float[Tensor, 'bs 1 H W']:
    if tensor.dtype != torch.float32 or not ((tensor == 0) | (tensor == 1)).all():
        raise ValueError('Input tensor should contain only values 0 and 1, and should have dtype torch.float32.')
    return torch.nn.functional.max_pool2d(tensor, kernel_size, 1, (kernel_size - 1) // 2)


def erode(tensor: Float[Tensor, 'bs 1 H W'], kernel_size=3) -> Float[Tensor, 'bs 1 H W']:
    if tensor.dtype != torch.float32 or not ((tensor == 0) | (tensor == 1)).all():
        raise ValueError('Input tensor should contain only values 0 and 1, and should have dtype torch.float32.')
    result = 1 - dilate(1 - tensor, kernel_size)
    border = (kernel_size - 1) // 2
    return torch.nn.functional.pad(result[..., border:-border, border:-border], [border] * 4)


def erode_mask(tensor: Float[Tensor, 'bs 1 H W'], pixel_radius: int = 1) -> Float[Tensor, 'bs 1 H W']:
    return erode(tensor, 2 * pixel_radius + 1)


def divide_rays_per_image(num_rays_per_batch: int, num_images: int) -> List[int]:
    low = int(num_rays_per_batch / num_images // 2) * 2
    above = num_images - math.ceil(num_images * (1 - (num_rays_per_batch / num_images % 2) / 2))
    counts = [low] * (num_images - above) + [low + 2] * above
    counts[-1] += num_rays_per_batch - sum(counts)
    return counts
