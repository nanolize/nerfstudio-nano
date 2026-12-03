import contextlib
import math
from typing import Generator, Literal, Optional, Tuple, Union
import nerfacc
import torch
from torch import Tensor, nn
from jaxtyping import Float, Int
from nerfstudio.cameras.rays import RaySamples
from nerfstudio.utils import colors
from nerfstudio.utils.math import safe_normalize
from nerfstudio.utils.spherical_harmonics import components_from_spherical_harmonics

BackgroundColor = Union[Literal['random', 'last_sample', 'black', 'white'], Float[Tensor, '3'], Float[Tensor, '*bs 3']]
BACKGROUND_COLOR_OVERRIDE: Optional[Float[Tensor, '3']] = None


@contextlib.contextmanager
def background_color_override_context(mode: Float[Tensor, '3']) -> Generator[None, None, None]:
    global BACKGROUND_COLOR_OVERRIDE
    previous, BACKGROUND_COLOR_OVERRIDE = BACKGROUND_COLOR_OVERRIDE, mode
    try:
        yield
    finally:
        BACKGROUND_COLOR_OVERRIDE = previous


def _integrate(weights, values=None, ray_indices=None, num_rays=None):
    if ray_indices is None or num_rays is None:
        return (weights if values is None else weights * values).sum(-2)
    return nerfacc.accumulate_along_rays(weights.squeeze(-1), values=values, ray_indices=ray_indices, n_rays=num_rays)


class RGBRenderer(nn.Module):
    def __init__(self, background_color: BackgroundColor = 'random') -> None:
        super().__init__()
        self.background_color = background_color

    @classmethod
    def combine_rgb(cls, rgb: Float[Tensor, '*bs num_samples 3'], weights: Float[Tensor, '*bs num_samples 1'],
                    background_color: BackgroundColor = 'random', ray_indices: Optional[Int[Tensor, 'num_samples']] = None,
                    num_rays: Optional[int] = None) -> Float[Tensor, '*bs 3']:
        if ray_indices is not None and num_rays is not None and isinstance(background_color, str) and background_color == 'last_sample':
            raise NotImplementedError("Background color 'last_sample' not implemented for packed samples.")
        integrated = _integrate(weights, rgb, ray_indices, num_rays)
        opacity = _integrate(weights, None, ray_indices, num_rays)
        mode = background_color if BACKGROUND_COLOR_OVERRIDE is None else BACKGROUND_COLOR_OVERRIDE
        if isinstance(mode, str):
            if mode == 'random':
                return integrated
            if mode == 'last_sample':
                mode = rgb[..., -1, :]
        bg = cls.get_background_color(mode, integrated.shape, integrated.device)
        return integrated + (1 - opacity) * bg

    @classmethod
    def get_background_color(cls, background_color: BackgroundColor, shape: Tuple[int, ...], device: torch.device) -> Union[Float[Tensor, '3'], Float[Tensor, '*bs 3']]:
        assert not isinstance(background_color, str) or background_color not in ('last_sample', 'random')
        assert shape[-1] == 3, 'Background color must be RGB.'
        value = background_color if BACKGROUND_COLOR_OVERRIDE is None else BACKGROUND_COLOR_OVERRIDE
        if isinstance(value, str):
            value = colors.COLORS_DICT.get(value, value)
        assert isinstance(value, Tensor)
        return value.expand(shape).to(device=device)

    def blend_background(self, image: Tensor, background_color: Optional[BackgroundColor] = None) -> Float[Tensor, '*bs 3']:
        if image.shape[-1] < 4:
            return image
        mode = background_color
        if mode is None:
            mode = self.background_color
            if isinstance(mode, str) and mode in ('last_sample', 'random'):
                mode = 'black'
        rgb, alpha = image[..., :3], image[..., 3:]
        bg = self.get_background_color(mode, rgb.shape, rgb.device)
        return alpha * rgb + (1 - alpha) * bg

    def blend_background_for_loss_computation(self, pred_image: Tensor, pred_accumulation: Tensor, gt_image: Tensor) -> Tuple[Tensor, Tensor]:
        mode = self.background_color
        if isinstance(mode, str):
            if mode == 'last_sample':
                mode = 'black'
            elif mode == 'random':
                mode = torch.rand_like(pred_image)
                pred_image = pred_image + (1 - pred_accumulation) * mode
        return pred_image, self.blend_background(gt_image, mode)

    def forward(self, rgb: Float[Tensor, '*bs num_samples 3'], weights: Float[Tensor, '*bs num_samples 1'],
                ray_indices: Optional[Int[Tensor, 'num_samples']] = None, num_rays: Optional[int] = None,
                background_color: Optional[BackgroundColor] = None) -> Float[Tensor, '*bs 3']:
        mode = self.background_color if background_color is None else background_color
        result = self.combine_rgb(rgb if self.training else rgb.nan_to_num(), weights, mode, ray_indices, num_rays)
        return result if self.training else result.clamp_(0, 1)


class SHRenderer(nn.Module):
    def __init__(self, background_color: BackgroundColor = 'random', activation: Optional[nn.Module] = nn.Sigmoid()) -> None:
        super().__init__()
        self.background_color, self.activation = background_color, activation

    def forward(self, sh: Float[Tensor, '*batch num_samples coeffs'], directions: Float[Tensor, '*batch num_samples 3'],
                weights: Float[Tensor, '*batch num_samples 1']) -> Float[Tensor, '*batch 3']:
        count = sh.shape[-1] // 3
        basis = components_from_spherical_harmonics(int(math.sqrt(count)) - 1, directions)
        color = (sh.reshape(*sh.shape[:-1], 3, count) * basis.unsqueeze(-2)).sum(-1)
        if self.activation is not None:
            color = self.activation(color)
        if not self.training:
            color = color.nan_to_num()
        result = RGBRenderer.combine_rgb(color, weights, self.background_color)
        return result if self.training else result.clamp_(0, 1)


class AccumulationRenderer(nn.Module):
    @classmethod
    def forward(cls, weights: Float[Tensor, '*bs num_samples 1'], ray_indices: Optional[Int[Tensor, 'num_samples']] = None,
                num_rays: Optional[int] = None) -> Float[Tensor, '*bs 1']:
        return _integrate(weights, ray_indices=ray_indices, num_rays=num_rays)


class DepthRenderer(nn.Module):
    def __init__(self, method: Literal['median', 'expected'] = 'median') -> None:
        super().__init__()
        self.method = method

    def forward(self, weights: Float[Tensor, '*batch num_samples 1'], ray_samples: RaySamples,
                ray_indices: Optional[Int[Tensor, 'num_samples']] = None, num_rays: Optional[int] = None) -> Float[Tensor, '*batch 1']:
        if self.method not in ('median', 'expected'):
            raise NotImplementedError(f'Method {self.method} not implemented')
        mid = (ray_samples.frustums.starts + ray_samples.frustums.ends) * .5
        if self.method == 'expected':
            numerator = _integrate(weights, mid, ray_indices, num_rays)
            denominator = _integrate(weights, None, ray_indices, num_rays)
            return (numerator / (denominator + 1e-10)).clamp(mid.min(), mid.max())
        if ray_indices is not None and num_rays is not None:
            raise NotImplementedError('Median depth calculation is not implemented for packed samples.')
        target = torch.full((*weights.shape[:-2], 1), .5, device=weights.device)
        index = torch.searchsorted(weights[..., 0].cumsum(-1), target, right=False).clamp(0, mid.shape[-2] - 1)
        return mid[..., 0].gather(-1, index)


class UncertaintyRenderer(nn.Module):
    @classmethod
    def forward(cls, betas: Float[Tensor, '*bs num_samples 1'], weights: Float[Tensor, '*bs num_samples 1']) -> Float[Tensor, '*bs 1']:
        return _integrate(weights, betas)


class SemanticRenderer(nn.Module):
    @classmethod
    def forward(cls, semantics: Float[Tensor, '*bs num_samples num_classes'], weights: Float[Tensor, '*bs num_samples 1'],
                ray_indices: Optional[Int[Tensor, 'num_samples']] = None, num_rays: Optional[int] = None) -> Float[Tensor, '*bs num_classes']:
        return _integrate(weights, semantics, ray_indices, num_rays)


class NormalsRenderer(nn.Module):
    @classmethod
    def forward(cls, normals: Float[Tensor, '*bs num_samples 3'], weights: Float[Tensor, '*bs num_samples 1'], normalize: bool = True) -> Float[Tensor, '*bs 3']:
        result = _integrate(weights, normals)
        return safe_normalize(result) if normalize else result
