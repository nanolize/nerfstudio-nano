from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, Tuple, Type
import numpy as np
import torch
from nerfstudio.cameras.rays import RayBundle
from nerfstudio.model_components import losses
from nerfstudio.model_components.losses import DepthLossType, depth_loss, depth_ranking_loss
from nerfstudio.models.nerfacto import NerfactoModel, NerfactoModelConfig
from nerfstudio.utils import colormaps

@dataclass
class DepthNerfactoModelConfig(NerfactoModelConfig):
    _target: Type = field(default_factory=lambda: DepthNerfactoModel)
    depth_loss_mult: float = .001
    is_euclidean_depth: bool = False
    depth_sigma: float = .01
    should_decay_sigma: bool = False
    starting_depth_sigma: float = .2
    sigma_decay_rate: float = .99985
    depth_loss_type: DepthLossType = DepthLossType.DS_NERF

class DepthNerfactoModel(NerfactoModel):
    config: DepthNerfactoModelConfig

    def populate_modules(self):
        super().populate_modules()
        c = self.config
        self.depth_sigma = torch.tensor([c.starting_depth_sigma if c.should_decay_sigma else c.depth_sigma])

    def get_outputs(self, ray_bundle: RayBundle):
        result = super().get_outputs(ray_bundle)
        if ray_bundle.metadata is not None:
            if 'directions_norm' in ray_bundle.metadata:
                result['directions_norm'] = ray_bundle.metadata['directions_norm']
        return result

    def _get_sigma(self):
        if self.config.should_decay_sigma:
            self.depth_sigma = (self.depth_sigma * self.config.sigma_decay_rate).clamp_min(self.config.depth_sigma)
        return self.depth_sigma

    def get_metrics_dict(self, outputs, batch):
        result = super().get_metrics_dict(outputs, batch)
        if not self.training:
            return result
        c = self.config
        if losses.FORCE_PSEUDODEPTH_LOSS and c.depth_loss_type not in losses.PSEUDODEPTH_COMPATIBLE_LOSSES:
            raise ValueError(f'Forcing pseudodepth loss, but depth loss type ({c.depth_loss_type}) must be one of {losses.PSEUDODEPTH_COMPATIBLE_LOSSES}')
        if c.depth_loss_type in (DepthLossType.DS_NERF, DepthLossType.URF):
            sigma = self._get_sigma().to(self.device)
            target = batch['depth_image'].to(self.device)
            result['depth_loss'] = sum(depth_loss(weights=w, ray_samples=s, termination_depth=target,
                predicted_depth=outputs['expected_depth'], sigma=sigma, directions_norm=outputs['directions_norm'],
                is_euclidean=c.is_euclidean_depth, depth_loss_type=c.depth_loss_type) / len(outputs['weights_list'])
                for w, s in zip(outputs['weights_list'], outputs['ray_samples_list']))
        elif c.depth_loss_type == DepthLossType.SPARSENERF_RANKING:
            result['depth_ranking'] = depth_ranking_loss(outputs['expected_depth'], batch['depth_image'].to(self.device))
        else:
            raise NotImplementedError(f'Unknown depth loss type {c.depth_loss_type}')
        return result

    def get_loss_dict(self, outputs, batch, metrics_dict=None):
        result = super().get_loss_dict(outputs, batch, metrics_dict)
        if self.training:
            assert metrics_dict is not None and ('depth_loss' in metrics_dict or 'depth_ranking' in metrics_dict)
            for name in ('depth_loss', 'depth_ranking'):
                if name in metrics_dict:
                    factor = np.interp(self.step, [0, 2000], [0, .2]) if name == 'depth_ranking' else 1.
                    result[name] = self.config.depth_loss_mult * factor * metrics_dict[name]
        return result

    def get_image_metrics_and_images(self, outputs: Dict[str, torch.Tensor], batch: Dict[str, torch.Tensor]) -> Tuple[Dict[str, float], Dict[str, torch.Tensor]]:
        metrics, images = super().get_image_metrics_and_images(outputs, batch)
        target = batch['depth_image'].to(self.device)
        if not self.config.is_euclidean_depth:
            target = target * outputs['directions_norm']
        images['depth'] = torch.cat((colormaps.apply_depth_colormap(target), colormaps.apply_depth_colormap(
            outputs['depth'], accumulation=outputs['accumulation'], near_plane=float(target.min().cpu()), far_plane=float(target.max().cpu()))), 1)
        valid = target > 0
        metrics['depth_mse'] = float(torch.nn.functional.mse_loss(outputs['depth'][valid], target[valid]).cpu())
        return metrics, images
