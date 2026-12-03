from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Type
import torch
from torch.nn import Parameter
from nerfstudio.cameras.rays import RayBundle
from nerfstudio.data.dataparsers.base_dataparser import Semantics
from nerfstudio.engine.callbacks import TrainingCallback, TrainingCallbackAttributes
from nerfstudio.field_components.field_heads import FieldHeadNames as H
from nerfstudio.field_components.spatial_distortions import SceneContraction
from nerfstudio.fields.density_fields import HashMLPDensityField
from nerfstudio.fields.nerfacto_field import NerfactoField
from nerfstudio.model_components.losses import distortion_loss, interlevel_loss
from nerfstudio.model_components.ray_samplers import ProposalNetworkSampler
from nerfstudio.model_components.renderers import SemanticRenderer, UncertaintyRenderer
from nerfstudio.model_components.scene_colliders import NearFarCollider
from nerfstudio.models.base_model import Model
from nerfstudio.models.nerfacto import NerfactoModel, NerfactoModelConfig
from nerfstudio.models._common import rgb_modules, scores
from nerfstudio.utils import colormaps

@dataclass
class SemanticNerfWModelConfig(NerfactoModelConfig):
    _target: Type = field(default_factory=lambda: SemanticNerfWModel)
    use_transient_embedding: bool = False
    semantic_loss_weight: float = 1.
    pass_semantic_gradients: bool = False

class SemanticNerfWModel(Model):
    config: SemanticNerfWModelConfig

    def __init__(self, config: SemanticNerfWModelConfig, metadata: Dict, **kwargs) -> None:
        assert 'semantics' in metadata and isinstance(metadata['semantics'], Semantics)
        self.semantics = metadata['semantics']
        super().__init__(config=config, **kwargs)
        self.colormap = self.semantics.colors.detach().clone().to(self.device)

    def populate_modules(self):
        super().populate_modules()
        c = self.config
        if c.use_transient_embedding:
            raise ValueError('Transient embedding is not fully working for semantic nerf-w.')
        contraction = SceneContraction(order=float('inf'))
        self.field = NerfactoField(self.scene_box.aabb, num_levels=c.num_levels, max_res=c.max_res,
            log2_hashmap_size=c.log2_hashmap_size, spatial_distortion=contraction, num_images=self.num_train_data,
            use_average_appearance_embedding=c.use_average_appearance_embedding, use_transient_embedding=c.use_transient_embedding,
            use_semantics=True, num_semantic_classes=len(self.semantics.classes), pass_semantic_gradients=c.pass_semantic_gradients)
        self.proposal_networks = torch.nn.ModuleList([HashMLPDensityField(self.scene_box.aabb, spatial_distortion=contraction)
            for _ in range(1 if c.use_same_proposal_network else c.num_proposal_iterations)])
        self.density_fns = [self.proposal_networks[0 if c.use_same_proposal_network else i].density_fn for i in range(c.num_proposal_iterations)]
        self.collider = NearFarCollider(near_plane=c.near_plane, far_plane=c.far_plane)
        self.proposal_sampler = ProposalNetworkSampler(num_nerf_samples_per_ray=c.num_nerf_samples_per_ray,
            num_proposal_samples_per_ray=c.num_proposal_samples_per_ray, num_proposal_network_iterations=c.num_proposal_iterations,
            single_jitter=c.use_single_jitter)
        rgb_modules(self)
        self.renderer_uncertainty, self.renderer_semantics = UncertaintyRenderer(), SemanticRenderer()
        self.cross_entropy_loss = torch.nn.CrossEntropyLoss(reduction='mean')

    def get_param_groups(self) -> Dict[str, List[Parameter]]:
        return dict(proposal_networks=list(self.proposal_networks.parameters()), fields=list(self.field.parameters()))

    def get_training_callbacks(self, training_callback_attributes: TrainingCallbackAttributes) -> List[TrainingCallback]:
        return NerfactoModel.get_training_callbacks(self, training_callback_attributes)[:1]

    def get_outputs(self, ray_bundle: RayBundle):
        samples, weights_all, samples_all = self.proposal_sampler(ray_bundle, density_fns=self.density_fns)
        values = self.field(samples)
        static = samples.get_weights(values[H.DENSITY])
        transient = self.training and self.config.use_transient_embedding
        weights = samples.get_weights(values[H.DENSITY] + values[H.TRANSIENT_DENSITY]) if transient else static
        color = self.renderer_rgb(rgb=values[H.RGB], weights=weights)
        if transient:
            color = color + self.renderer_rgb(rgb=values[H.TRANSIENT_RGB], weights=weights)
        weights_all.append(static)
        samples_all.append(samples)
        result = dict(rgb=color, accumulation=self.renderer_accumulation(weights=static),
            depth=self.renderer_depth(weights=static, ray_samples=samples), weights_list=weights_all, ray_samples_list=samples_all)
        for i in range(self.config.num_proposal_iterations):
            result[f'prop_depth_{i}'] = self.renderer_depth(weights=weights_all[i], ray_samples=samples_all[i])
        if transient:
            result['density_transient'] = values[H.TRANSIENT_DENSITY]
            result['uncertainty'] = .03 + self.renderer_uncertainty(values[H.UNCERTAINTY], samples.get_weights(values[H.TRANSIENT_DENSITY]))
        result['semantics'] = self.renderer_semantics(values[H.SEMANTICS], weights=static if self.config.pass_semantic_gradients else static.detach())
        result['semantics_colormap'] = self.colormap.to(self.device)[result['semantics'].softmax(-1).argmax(-1)]
        return result

    def get_metrics_dict(self, outputs, batch):
        return dict(psnr=self.psnr(outputs['rgb'], self.renderer_rgb.blend_background(batch['image'].to(self.device))),
                    distortion=distortion_loss(outputs['weights_list'], outputs['ray_samples_list']))

    def get_loss_dict(self, outputs, batch, metrics_dict=None):
        target = self.renderer_rgb.blend_background(batch['image'].to(self.device))
        result = {'interlevel_loss': interlevel_loss(outputs['weights_list'], outputs['ray_samples_list']) * self.config.interlevel_loss_mult}
        assert metrics_dict is not None and 'distortion' in metrics_dict
        result['distortion_loss'] = metrics_dict['distortion'] * self.config.distortion_loss_mult
        if self.training and self.config.use_transient_embedding:
            beta = outputs['uncertainty']
            result.update(uncertainty_loss=3 + beta.log().mean(), density_loss=.01 * outputs['density_transient'].mean(),
                          rgb_loss=((target - outputs['rgb']).square().sum(-1) / beta[..., 0].square()).mean())
        else:
            result['rgb_loss'] = self.rgb_loss(target, outputs['rgb'])
        result['semantics_loss'] = self.cross_entropy_loss(outputs['semantics'], batch['semantics'][..., 0].long().to(self.device)) * self.config.semantic_loss_weight
        return result

    def get_image_metrics_and_images(self, outputs: Dict[str, torch.Tensor], batch: Dict[str, torch.Tensor]) -> Tuple[Dict[str, float], Dict[str, torch.Tensor]]:
        color, target = self.renderer_rgb.blend_background_for_loss_computation(pred_image=outputs['rgb'],
            pred_accumulation=outputs['accumulation'], gt_image=batch['image'].to(self.device))
        color = color.clamp(0, 1)
        images = dict(img=torch.cat((target, color), 1), accumulation=colormaps.apply_colormap(outputs['accumulation']),
            depth=colormaps.apply_depth_colormap(outputs['depth'], accumulation=outputs['accumulation']),
            semantics_colormap=self.colormap.to(self.device)[outputs['semantics'].softmax(-1).argmax(-1)],
            mask=batch['mask'].repeat(1, 1, 3).to(self.device))
        for i in range(self.config.num_proposal_iterations):
            key = f'prop_depth_{i}'
            images[key] = colormaps.apply_depth_colormap(outputs[key], accumulation=outputs['accumulation'])
        return scores(self, target, color), images
