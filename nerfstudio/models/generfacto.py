from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional, Tuple, Type
import numpy as np
import torch
from torch.nn import Parameter
from nerfstudio.cameras.rays import RayBundle
from nerfstudio.engine.callbacks import TrainingCallback, TrainingCallbackAttributes, TrainingCallbackLocation
from nerfstudio.field_components.field_heads import FieldHeadNames as H
from nerfstudio.fields.density_fields import HashMLPDensityField
from nerfstudio.fields.generfacto_field import GenerfactoField
from nerfstudio.generative.deepfloyd import DeepFloyd
from nerfstudio.generative.positional_text_embeddings import PositionalTextEmbeddings
from nerfstudio.generative.stable_diffusion import StableDiffusion
from nerfstudio.model_components.losses import MSELoss, distortion_loss, interlevel_loss, orientation_loss
from nerfstudio.model_components.ray_samplers import ProposalNetworkSampler, UniformSampler
from nerfstudio.model_components.renderers import AccumulationRenderer, DepthRenderer, NormalsRenderer, RGBRenderer
from nerfstudio.model_components.scene_colliders import AABBBoxCollider, SphereCollider
from nerfstudio.model_components.shaders import LambertianShader, NormalsShader
from nerfstudio.models.base_model import Model, ModelConfig
from nerfstudio.utils import colormaps, math, misc

@dataclass
class GenerfactoModelConfig(ModelConfig):
    _target: Type = field(default_factory=lambda: GenerfactoModel)
    prompt: str = 'a high quality photo of a ripe pineapple'
    background_color: Literal['random', 'last_sample', 'black', 'white'] = 'white'
    orientation_loss_mult: Tuple[float, float] = (.001, 10.)
    orientation_loss_mult_range: Tuple[int, int] = (0, 15000)
    random_light_source: bool = True
    initialize_density: bool = True
    taper_range: Tuple[int, int] = (0, 1000)
    taper_strength: Tuple[float, float] = (1., 0.)
    sphere_collider: bool = True
    random_background: bool = True
    target_transmittance_start: float = .4
    target_transmittance_end: float = .7
    transmittance_end_schedule: int = 1500
    num_proposal_samples_per_ray: Tuple[int, ...] = (256, 96)
    num_nerf_samples_per_ray: int = 48
    proposal_update_every: int = 5
    proposal_warmup: int = 5000
    num_proposal_iterations: int = 2
    use_same_proposal_network: bool = False
    proposal_net_args_list: List[Dict] = field(default_factory=lambda: [dict(hidden_dim=16, log2_hashmap_size=17, num_levels=5, max_res=r) for r in (128, 256)])
    proposal_weights_anneal_slope: float = 10.
    proposal_weights_anneal_max_num_iters: int = 500
    use_single_jitter: bool = True
    interlevel_loss_mult: float = 1.
    distortion_loss_mult: float = 1.
    start_normals_training: int = 1000
    start_lambertian_training: int = 1000
    opacity_penalty: bool = True
    opacity_loss_mult: float = 1
    max_res: int = 256
    location_based_prompting: bool = True
    interpolated_prompting: bool = False
    positional_prompting: Literal['discrete', 'interpolated', 'off'] = 'discrete'
    top_prompt: str = ', overhead view'
    side_prompt: str = ', side view'
    front_prompt: str = ', front view'
    back_prompt: str = ', back view'
    guidance_scale: float = 20
    diffusion_device: Optional[str] = None
    diffusion_model: Literal['stablediffusion', 'deepfloyd'] = 'deepfloyd'
    sd_version: str = '1-5'
    implementation: Literal['tcnn', 'torch'] = 'tcnn'

class GenerfactoModel(Model):
    config: GenerfactoModelConfig

    def __init__(self, config: GenerfactoModelConfig, **kwargs) -> None:
        for name in ('prompt', 'sd_version', 'initialize_density', 'random_background', 'guidance_scale', 'top_prompt', 'side_prompt', 'front_prompt', 'back_prompt'):
            setattr(self, name, getattr(config, name))
        self.cur_prompt = config.prompt
        self.train_normals = self.train_shaded = False
        self.density_strength = 1.
        self.target_transmittance = config.target_transmittance_start
        self.grad_scaler = kwargs['grad_scaler']
        self.diffusion_device = torch.device(kwargs['device'] if config.diffusion_device is None else config.diffusion_device)
        super().__init__(config=config, **kwargs)

    def _prompts(self):
        return dict(base_prompt=self.cur_prompt, **{name + '_prompt': self.cur_prompt + getattr(self, name + '_prompt') for name in ('top', 'side', 'back', 'front')})

    def populate_modules(self):
        super().populate_modules()
        c = self.config
        if c.diffusion_model == 'stablediffusion':
            self._diffusion_model = StableDiffusion(self.diffusion_device, version=self.sd_version)
        elif c.diffusion_model == 'deepfloyd':
            self._diffusion_model = DeepFloyd(self.diffusion_device)
        self.text_embeddings = PositionalTextEmbeddings(**self._prompts(), diffusion_model=self._diffusion_model, positional_prompting=c.positional_prompting)
        self.field = GenerfactoField(self.scene_box.aabb, max_res=c.max_res)
        self.proposal_networks = torch.nn.ModuleList([HashMLPDensityField(self.scene_box.aabb,
            **c.proposal_net_args_list[min(i, len(c.proposal_net_args_list) - 1)], implementation=c.implementation) for i in range(c.num_proposal_iterations)])
        self.density_fns = [network.density_fn for network in self.proposal_networks]
        self.proposal_sampler = ProposalNetworkSampler(num_nerf_samples_per_ray=c.num_nerf_samples_per_ray,
            num_proposal_samples_per_ray=c.num_proposal_samples_per_ray, num_proposal_network_iterations=c.num_proposal_iterations,
            single_jitter=c.use_single_jitter, initial_sampler=UniformSampler(single_jitter=c.use_single_jitter),
            update_sched=lambda step: np.clip(np.interp(step, [0, c.proposal_warmup], [0, c.proposal_update_every]), 1, c.proposal_update_every))
        self.renderer_rgb = RGBRenderer(background_color=c.background_color)
        self.renderer_accumulation, self.renderer_depth, self.renderer_normals = AccumulationRenderer(), DepthRenderer(), NormalsRenderer()
        self.shader_lambertian, self.shader_normals = LambertianShader(), NormalsShader()
        self.rgb_loss = MSELoss()
        self.collider = SphereCollider(torch.Tensor([0, 0, 0]), 1.) if c.sphere_collider else AABBBoxCollider(scene_box=self.scene_box)

    def get_training_callbacks(self, training_callback_attributes: TrainingCallbackAttributes) -> List[TrainingCallback]:
        c = self.config
        def taper(step):
            self.density_strength = np.interp(step, c.taper_range, c.taper_strength)
        def normals(step):
            self.train_normals = True
        def shade(step):
            self.train_shaded = True
        def orientation(step):
            self.orientation_loss_mult = 0 if step <= c.start_normals_training else np.interp(step, c.orientation_loss_mult_range, c.orientation_loss_mult)
        def anneal(step):
            fraction = np.clip(step / c.proposal_weights_anneal_max_num_iters, 0, 1)
            self.proposal_sampler.set_anneal(c.proposal_weights_anneal_slope * fraction / (1 + (c.proposal_weights_anneal_slope - 1) * fraction))
        before, after = TrainingCallbackLocation.BEFORE_TRAIN_ITERATION, TrainingCallbackLocation.AFTER_TRAIN_ITERATION
        return [TrainingCallback(where_to_run=[after], func=taper, update_every_num_iters=1),
                TrainingCallback(where_to_run=[after], func=normals, iters=(c.start_normals_training,)),
                TrainingCallback(where_to_run=[after], func=shade, iters=(c.start_lambertian_training,)),
                TrainingCallback(where_to_run=[after], func=orientation, update_every_num_iters=1),
                TrainingCallback(where_to_run=[after], func=self.proposal_sampler.step_cb, update_every_num_iters=1),
                TrainingCallback(where_to_run=[before], func=anneal, update_every_num_iters=1)]

    def get_param_groups(self) -> Dict[str, List[Parameter]]:
        return dict(proposal_networks=list(self.proposal_networks.parameters()), fields=list(self.field.parameters()))

    def get_outputs(self, ray_bundle: RayBundle):
        sky = self.field.get_background_rgb(ray_bundle)
        samples, history_weights, history_samples = self.proposal_sampler(ray_bundle, density_fns=self.density_fns)
        values = self.field(samples, compute_normals=True)
        density = values[H.DENSITY]
        if self.initialize_density:
            distance = samples.frustums.get_positions().norm(dim=-1)
            tapered = density + self.density_strength * (2 - (distance / .4).exp())[..., None]
            density = torch.maximum(tapered, torch.tensor([0.], device=self.device))
        weights = samples.get_weights(density)
        history_weights.append(weights)
        history_samples.append(samples)
        alpha = self.renderer_accumulation(weights).nan_to_num(nan=0.).clamp(0, 1)
        color = self.renderer_rgb(rgb=values[H.RGB], weights=weights)
        background = (1 - alpha) * sky
        result = dict(rgb_only=color, background_rgb=sky, background=background, accumulation=alpha,
                      depth=self.renderer_depth(weights, samples))
        if self.training:
            result.update(weights_list=history_weights, ray_samples_list=history_samples)
        for i in range(self.config.num_proposal_iterations):
            result[f'prop_depth_{i}'] = self.renderer_depth(weights=history_weights[i], ray_samples=history_samples[i])
        normals = self.renderer_normals(normals=values[H.NORMALS], weights=weights)
        light = ray_bundle.origins[0]
        if self.config.random_light_source:
            light = light + torch.randn(3, dtype=torch.float).to(normals)
        amount = .9 if (self.train_shaded and np.random.random_sample() > .75) or not self.training else 0.
        shaded, albedo = self.shader_lambertian(rgb=color, normals=normals, light_direction=math.safe_normalize(light), shading_weight=amount, detach_normals=False)
        shaded, albedo = alpha * shaded, alpha * albedo
        result.update(normals=self.shader_normals(normals, weights=alpha), shaded=shaded, other_train_output=albedo + background,
                      shaded_albedo=albedo, rgb=alpha * color + background)
        if np.random.random_sample() < .5 and self.random_background and self.training:
            background = torch.ones_like(background) * torch.rand(3, device=self.device) * (1 - alpha)
        if amount > 0:
            result['train_output'] = shaded if np.random.random_sample() > .5 else albedo + background
        else:
            result['train_output'] = alpha * color + background
        result['rendered_orientation_loss'] = orientation_loss(weights.detach(), values[H.NORMALS], ray_bundle.directions)
        assert weights.shape[-1] == 1
        if self.config.opacity_penalty:
            result['opacity_loss'] = (weights.sum(-2).square() + .01).sqrt() * self.config.opacity_loss_mult
        return result

    def get_loss_dict(self, outputs, batch, metrics_dict=None) -> Dict[str, torch.Tensor]:
        result = misc.scale_dict({}, self.config.loss_coefficients)
        result['orientation_loss'] = self.orientation_loss_mult * outputs['rendered_orientation_loss'].mean() if self.train_normals else 0
        if self.config.opacity_penalty:
            result['opacity_loss'] = self.config.opacity_loss_mult * outputs['opacity_loss'].mean()
        if self.prompt != self.cur_prompt:
            self.cur_prompt = self.prompt
            self.text_embeddings.update_prompt(**self._prompts())
        embedding = self.text_embeddings.get_text_embedding(vertical_angle=batch['vertical'], horizontal_angle=batch['central'])
        size = int(outputs['train_output'].shape[0] ** .5)
        image = outputs['train_output'].view(1, size, size, 3).permute(0, 3, 1, 2)
        result['sds_loss'] = self._diffusion_model.sds_loss(embedding.to(self.diffusion_device), image.to(self.diffusion_device),
            guidance_scale=int(self.guidance_scale), grad_scaler=self.grad_scaler).to(self.device)
        if self.training:
            result['distortion_loss'] = distortion_loss(outputs['weights_list'], outputs['ray_samples_list']) * self.config.distortion_loss_mult
            result['interlevel_loss'] = interlevel_loss(outputs['weights_list'], outputs['ray_samples_list']) * self.config.interlevel_loss_mult
        return result

    def get_image_metrics_and_images(self, outputs: Dict[str, torch.Tensor], batch: Dict[str, torch.Tensor]) -> Tuple[Dict[str, float], Dict[str, torch.Tensor]]:
        images = dict(img=outputs['rgb'], accumulation=colormaps.apply_colormap(outputs['accumulation']), normals=outputs['normals'])
        for name in ('depth', 'prop_depth_0', 'prop_depth_1'):
            images[name] = colormaps.apply_depth_colormap(outputs[name], accumulation=outputs['accumulation'])
        return {}, images
