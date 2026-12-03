from enum import Enum
from typing import Dict, Literal, Optional, Tuple, cast
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from jaxtyping import Bool, Float
from nerfstudio.cameras.rays import RaySamples
from nerfstudio.field_components.field_heads import FieldHeadNames
from nerfstudio.utils.math import masked_reduction, normalized_depth_scale_and_shift

L1Loss, MSELoss = nn.L1Loss, nn.MSELoss
LOSSES = {'L1': L1Loss, 'MSE': MSELoss}
EPS = 1e-7
URF_SIGMA_SCALE_FACTOR = 3.


class DepthLossType(Enum):
    DS_NERF = 1
    URF = 2
    SPARSENERF_RANKING = 3


FORCE_PSEUDODEPTH_LOSS = False
PSEUDODEPTH_COMPATIBLE_LOSSES = (DepthLossType.SPARSENERF_RANKING,)


def outer(t0_starts: Float[Tensor, '*batch num_samples_0'], t0_ends: Float[Tensor, '*batch num_samples_0'],
          t1_starts: Float[Tensor, '*batch num_samples_1'], t1_ends: Float[Tensor, '*batch num_samples_1'],
          y1: Float[Tensor, '*batch num_samples_1']) -> Float[Tensor, '*batch num_samples_0']:
    prefix = F.pad(y1.cumsum(-1), (1, 0))
    left = (torch.searchsorted(t1_starts.contiguous(), t0_starts.contiguous(), right=True) - 1).clamp(0, y1.shape[-1] - 1)
    right = torch.searchsorted(t1_ends.contiguous(), t0_ends.contiguous(), right=True).clamp(0, y1.shape[-1] - 1)
    return prefix[..., 1:].gather(-1, right) - prefix[..., :-1].gather(-1, left)


def lossfun_outer(t: Float[Tensor, '*batch num_samples_1'], w: Float[Tensor, '*batch num_samples'],
                  t_env: Float[Tensor, '*batch num_samples_1'], w_env: Float[Tensor, '*batch num_samples']):
    bound = outer(t[..., :-1], t[..., 1:], t_env[..., :-1], t_env[..., 1:], w_env)
    return (w - bound).clamp_min(0).square() / (w + EPS)


def ray_samples_to_sdist(ray_samples):
    return torch.cat((ray_samples.spacing_starts[..., 0], ray_samples.spacing_ends[..., -1:, 0]), -1)


def interlevel_loss(weights_list, ray_samples_list) -> torch.Tensor:
    final_edges = ray_samples_to_sdist(ray_samples_list[-1]).detach()
    final_mass = weights_list[-1][..., 0].detach()
    assert len(ray_samples_list) > 0
    value = sum(lossfun_outer(final_edges, final_mass, ray_samples_to_sdist(s), w[..., 0]).mean()
                for s, w in zip(ray_samples_list[:-1], weights_list[:-1]))
    assert isinstance(value, Tensor)
    return value


def lossfun_distortion(t, w):
    centers = (t[..., :-1] + t[..., 1:]) * .5
    separations = (centers.unsqueeze(-1) - centers.unsqueeze(-2)).abs()
    between = (w.unsqueeze(-1) * w.unsqueeze(-2) * separations).sum((-1, -2))
    within = (w.square() * t.diff(dim=-1)).sum(-1) / 3
    return between + within


def distortion_loss(weights_list, ray_samples_list):
    return lossfun_distortion(ray_samples_to_sdist(ray_samples_list[-1]), weights_list[-1][..., 0]).mean()


def nerfstudio_distortion_loss(ray_samples: RaySamples, densities: Optional[Float[Tensor, '*bs num_samples 1']] = None,
                              weights: Optional[Float[Tensor, '*bs num_samples 1']] = None) -> Float[Tensor, '*bs 1']:
    if torch.is_tensor(densities):
        assert not torch.is_tensor(weights), 'Cannot use both densities and weights'
        weights = ray_samples.get_weights(densities)
    if torch.is_tensor(weights):
        assert not torch.is_tensor(densities), 'Cannot use both densities and weights'
    assert weights is not None
    starts, ends = ray_samples.spacing_starts, ray_samples.spacing_ends
    assert starts is not None and ends is not None, 'Ray samples must have spacing starts and ends'
    centers = ((starts + ends) * .5)[..., 0]
    mass = weights[..., 0]
    between = (mass.unsqueeze(-1) * mass.unsqueeze(-2) * (centers.unsqueeze(-1) - centers.unsqueeze(-2)).abs()).sum((-1, -2))
    return between[..., None] + (weights.square() * (ends - starts)).sum(-2) / 3


def orientation_loss(weights: Float[Tensor, '*bs num_samples 1'], normals: Float[Tensor, '*bs num_samples 3'], viewdirs: Float[Tensor, '*bs 3']):
    dot = -(normals * viewdirs.unsqueeze(-2)).sum(-1)
    return (weights[..., 0] * torch.fmin(dot, torch.zeros_like(dot)).square()).sum(-1)


def pred_normal_loss(weights: Float[Tensor, '*bs num_samples 1'], normals: Float[Tensor, '*bs num_samples 3'], pred_normals: Float[Tensor, '*bs num_samples 3']):
    return ((1 - (normals * pred_normals).sum(-1)) * weights[..., 0]).sum(-1)


def ds_nerf_depth_loss(weights: Float[Tensor, '*batch num_samples 1'], termination_depth: Float[Tensor, '*batch 1'],
                       steps: Float[Tensor, '*batch num_samples 1'], lengths: Float[Tensor, '*batch num_samples 1'],
                       sigma: Float[Tensor, '0']) -> Float[Tensor, '*batch 1']:
    likelihood = (-(steps - termination_depth[:, None]).square() / (2 * sigma)).exp()
    per_ray = (-(weights + EPS).log() * likelihood * lengths).sum(-2)
    return (per_ray * (termination_depth > 0)).mean()


def urban_radiance_field_depth_loss(weights: Float[Tensor, '*batch num_samples 1'], termination_depth: Float[Tensor, '*batch 1'],
                                    predicted_depth: Float[Tensor, '*batch 1'], steps: Float[Tensor, '*batch num_samples 1'],
                                    sigma: Float[Tensor, '0']) -> Float[Tensor, '*batch 1']:
    delta = steps - termination_depth[:, None]
    normal = torch.distributions.Normal(0., sigma / URF_SIGMA_SCALE_FACTOR)
    near = ((weights - normal.log_prob(delta).exp()).square() * ((delta <= sigma) & (delta >= -sigma))).sum(-2)
    empty = (weights.square() * (delta < -sigma)).sum(-2)
    return (((termination_depth - predicted_depth).square() + near + empty) * (termination_depth > 0)).mean()


def depth_loss(weights: Float[Tensor, '*batch num_samples 1'], ray_samples: RaySamples, termination_depth: Float[Tensor, '*batch 1'],
               predicted_depth: Float[Tensor, '*batch 1'], sigma: Float[Tensor, '0'], directions_norm: Float[Tensor, '*batch 1'],
               is_euclidean: bool, depth_loss_type: DepthLossType) -> Float[Tensor, '0']:
    depth = termination_depth if is_euclidean else termination_depth * directions_norm
    start, end = ray_samples.frustums.starts, ray_samples.frustums.ends
    if depth_loss_type == DepthLossType.DS_NERF:
        return ds_nerf_depth_loss(weights, depth, (start + end) * .5, end - start, sigma)
    if depth_loss_type == DepthLossType.URF:
        return urban_radiance_field_depth_loss(weights, depth, predicted_depth, (start + end) * .5, sigma)
    raise NotImplementedError('Provided depth loss type not implemented.')


def monosdf_normal_loss(normal_pred: Float[Tensor, 'num_samples 3'], normal_gt: Float[Tensor, 'num_samples 3']) -> Float[Tensor, '0']:
    prediction, target = F.normalize(normal_pred, dim=-1), F.normalize(normal_gt, dim=-1)
    return (prediction - target).abs().sum(-1).mean() + (1 - (prediction * target).sum(-1)).mean()


class MiDaSMSELoss(nn.Module):
    def __init__(self, reduction_type: Literal['image', 'batch'] = 'batch'):
        super().__init__()
        self.reduction_type = reduction_type
        self.mse_loss = MSELoss(reduction='none')

    def forward(self, prediction: Float[Tensor, '1 32 mult'], target: Float[Tensor, '1 32 mult'], mask: Bool[Tensor, '1 32 mult']) -> Float[Tensor, '0']:
        value = (self.mse_loss(prediction, target) * mask).sum((1, 2))
        return masked_reduction(value, mask.sum((1, 2)) * 2, self.reduction_type)


class GradientLoss(nn.Module):
    def __init__(self, scales: int = 4, reduction_type: Literal['image', 'batch'] = 'batch'):
        super().__init__()
        self.__scales, self.reduction_type = scales, reduction_type

    def forward(self, prediction: Float[Tensor, '1 32 mult'], target: Float[Tensor, '1 32 mult'], mask: Bool[Tensor, '1 32 mult']) -> Float[Tensor, '0']:
        assert self.__scales >= 1
        return sum(self.gradient_loss(prediction[:, ::2**s, ::2**s], target[:, ::2**s, ::2**s], mask[:, ::2**s, ::2**s]) for s in range(self.__scales))

    def gradient_loss(self, prediction: Float[Tensor, '1 32 mult'], target: Float[Tensor, '1 32 mult'], mask: Bool[Tensor, '1 32 mult']) -> Float[Tensor, '0']:
        difference = (prediction - target) * mask
        horizontal = difference.diff(dim=2).abs() * mask[:, :, 1:] * mask[:, :, :-1]
        vertical = difference.diff(dim=1).abs() * mask[:, 1:] * mask[:, :-1]
        return masked_reduction(horizontal.sum((1, 2)) + vertical.sum((1, 2)), mask.sum((1, 2)), self.reduction_type)


class ScaleAndShiftInvariantLoss(nn.Module):
    def __init__(self, alpha: float = .5, scales: int = 4, reduction_type: Literal['image', 'batch'] = 'batch'):
        super().__init__()
        self.__data_loss = MiDaSMSELoss(reduction_type)
        self.__regularization_loss = GradientLoss(scales, reduction_type)
        self.__alpha, self.__prediction_ssi = alpha, None

    def forward(self, prediction: Float[Tensor, '1 32 mult'], target: Float[Tensor, '1 32 mult'], mask: Bool[Tensor, '1 32 mult']) -> Float[Tensor, '0']:
        scale, shift = normalized_depth_scale_and_shift(prediction, target, mask)
        aligned = prediction * scale[:, None, None] + shift[:, None, None]
        self.__prediction_ssi = aligned
        value = self.__data_loss(aligned, target, mask)
        return value + self.__alpha * self.__regularization_loss(aligned, target, mask) if self.__alpha > 0 else value

    @property
    def prediction_ssi(self):
        return self.__prediction_ssi


def tv_loss(grids: Float[Tensor, 'grids feature_dim row column']) -> Float[Tensor, '']:
    return 2 * (grids.diff(dim=2).square().mean() + grids.diff(dim=3).square().mean())


class _GradientScaler(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, scaling):
        ctx.save_for_backward(scaling)
        return value, scaling

    @staticmethod
    def backward(ctx, output_grad, grad_scaling):
        return ctx.saved_tensors[0] * output_grad, grad_scaling


def scale_gradients_by_distance_squared(field_outputs: Dict[FieldHeadNames, torch.Tensor], ray_samples: RaySamples) -> Dict[FieldHeadNames, torch.Tensor]:
    scale = ((ray_samples.frustums.starts + ray_samples.frustums.ends) * .5).square().clamp(0, 1)
    return {key: _GradientScaler.apply(value, scale)[0] for key, value in field_outputs.items()}


def depth_ranking_loss(rendered_depth, gt_depth):
    length = rendered_depth.shape[0] // 2 * 2
    predicted = rendered_depth[:length:2] - rendered_depth[1:length:2] + .0001
    target = gt_depth[:length:2] - gt_depth[1:length:2]
    return predicted[torch.sign(predicted) != torch.sign(target)].abs().nanmean()
