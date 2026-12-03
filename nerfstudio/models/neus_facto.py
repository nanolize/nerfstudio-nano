from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Type
import torch
from torch.nn import Parameter
from nerfstudio.cameras.rays import RayBundle
from nerfstudio.engine.callbacks import TrainingCallback, TrainingCallbackAttributes
from nerfstudio.fields.density_fields import HashMLPDensityField
from nerfstudio.model_components.losses import interlevel_loss
from nerfstudio.model_components.ray_samplers import ProposalNetworkSampler, UniformSampler
from nerfstudio.models.neus import NeuSModel, NeuSModelConfig
from nerfstudio.models.nerfacto import NerfactoModel
from nerfstudio.utils import colormaps

@dataclass
class NeuSFactoModelConfig(NeuSModelConfig):
    _target: Type = field(default_factory=lambda: NeuSFactoModel)
    num_proposal_samples_per_ray: Tuple[int, ...] = (256, 96)
    num_neus_samples_per_ray: int = 48
    proposal_update_every: int = 5
    proposal_warmup: int = 5000
    num_proposal_iterations: int = 2
    use_same_proposal_network: bool = False
    proposal_net_args_list: List[Dict] = field(default_factory=lambda: [dict(hidden_dim=16, log2_hashmap_size=17, num_levels=5, max_res=r) for r in (64, 256)])
    interlevel_loss_mult: float = 1.
    use_proposal_weight_anneal: bool = True
    proposal_weights_anneal_slope: float = 10.
    proposal_weights_anneal_max_num_iters: int = 1000
    use_single_jitter: bool = True

class NeuSFactoModel(NeuSModel):
    config: NeuSFactoModelConfig

    def populate_modules(self):
        super().populate_modules()
        c = self.config
        if c.use_same_proposal_network:
            assert len(c.proposal_net_args_list) == 1, 'Only one proposal network is allowed.'
        self.proposal_networks = torch.nn.ModuleList([HashMLPDensityField(self.scene_box.aabb, spatial_distortion=self.scene_contraction,
            **c.proposal_net_args_list[min(i, len(c.proposal_net_args_list) - 1)]) for i in range(1 if c.use_same_proposal_network else c.num_proposal_iterations)])
        self.density_fns = [self.proposal_networks[0 if c.use_same_proposal_network else i].density_fn for i in range(c.num_proposal_iterations)]
        self.proposal_sampler = ProposalNetworkSampler(num_nerf_samples_per_ray=c.num_neus_samples_per_ray,
            num_proposal_samples_per_ray=c.num_proposal_samples_per_ray, num_proposal_network_iterations=c.num_proposal_iterations,
            single_jitter=c.use_single_jitter, update_sched=lambda _: -1, initial_sampler=UniformSampler(single_jitter=c.use_single_jitter))

    def get_param_groups(self) -> Dict[str, List[Parameter]]:
        return dict(super().get_param_groups(), proposal_networks=list(self.proposal_networks.parameters()))

    def get_training_callbacks(self, training_callback_attributes: TrainingCallbackAttributes) -> List[TrainingCallback]:
        return super().get_training_callbacks(training_callback_attributes) + NerfactoModel.get_training_callbacks(self, training_callback_attributes)

    def sample_and_forward_field(self, ray_bundle: RayBundle) -> Dict[str, Any]:
        samples, weights, history = self.proposal_sampler(ray_bundle, density_fns=self.density_fns)
        result = self._evaluate_surface(samples)
        weights.append(result['weights'])
        history.append(samples)
        result.update(weights_list=weights, ray_samples_list=history)
        return result

    def get_loss_dict(self, outputs: Dict[str, Any], batch: Dict[str, Any], metrics_dict: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        result = super().get_loss_dict(outputs, batch, metrics_dict)
        if self.training:
            result['interlevel_loss'] = interlevel_loss(outputs['weights_list'], outputs['ray_samples_list']) * self.config.interlevel_loss_mult
        return result

    def get_image_metrics_and_images(self, outputs: Dict[str, Any], batch: Dict[str, Any]) -> Tuple[Dict[str, float], Dict[str, torch.Tensor]]:
        metrics, images = super().get_image_metrics_and_images(outputs, batch)
        for index in range(self.config.num_proposal_iterations):
            key = f'prop_depth_{index}'
            images[key] = colormaps.apply_depth_colormap(outputs[key], accumulation=outputs['accumulation'])
        return metrics, images
