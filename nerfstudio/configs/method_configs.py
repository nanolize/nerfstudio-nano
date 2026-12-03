from __future__ import annotations
from collections import OrderedDict
from typing import Dict, Union
import tyro
from nerfstudio.cameras.camera_optimizers import CameraOptimizerConfig
from nerfstudio.configs.base_config import ViewerConfig
from nerfstudio.configs.external_methods import ExternalMethodDummyTrainerConfig, get_external_methods
from nerfstudio.data.datamanagers.base_datamanager import VanillaDataManager, VanillaDataManagerConfig
from nerfstudio.data.datamanagers.full_images_datamanager import FullImageDatamanagerConfig
from nerfstudio.data.datamanagers.parallel_datamanager import ParallelDataManager, ParallelDataManagerConfig
from nerfstudio.data.datamanagers.random_cameras_datamanager import RandomCamerasDataManagerConfig
from nerfstudio.data.dataparsers.blender_dataparser import BlenderDataParserConfig
from nerfstudio.data.dataparsers.dnerf_dataparser import DNeRFDataParserConfig
from nerfstudio.data.dataparsers.instant_ngp_dataparser import InstantNGPDataParserConfig
from nerfstudio.data.dataparsers.nerfstudio_dataparser import NerfstudioDataParserConfig
from nerfstudio.data.dataparsers.phototourism_dataparser import PhototourismDataParserConfig
from nerfstudio.data.dataparsers.sdfstudio_dataparser import SDFStudioDataParserConfig
from nerfstudio.data.dataparsers.sitcoms3d_dataparser import Sitcoms3DDataParserConfig
from nerfstudio.data.datasets.depth_dataset import DepthDataset
from nerfstudio.data.datasets.sdf_dataset import SDFDataset
from nerfstudio.data.datasets.semantic_dataset import SemanticDataset
from nerfstudio.engine.optimizers import AdamOptimizerConfig, RAdamOptimizerConfig
from nerfstudio.engine.schedulers import CosineDecaySchedulerConfig, ExponentialDecaySchedulerConfig, MultiStepSchedulerConfig
from nerfstudio.engine.trainer import TrainerConfig
from nerfstudio.field_components.temporal_distortions import TemporalDistortionKind
from nerfstudio.fields.sdf_field import SDFFieldConfig
from nerfstudio.models.depth_nerfacto import DepthNerfactoModelConfig
from nerfstudio.models.generfacto import GenerfactoModelConfig
from nerfstudio.models.instant_ngp import InstantNGPModelConfig
from nerfstudio.models.mipnerf import MipNerfModel
from nerfstudio.models.nerfacto import NerfactoModelConfig
from nerfstudio.models.neus import NeuSModelConfig
from nerfstudio.models.neus_facto import NeuSFactoModelConfig
from nerfstudio.models.semantic_nerfw import SemanticNerfWModelConfig
from nerfstudio.models.splatfacto import SplatfactoModelConfig
from nerfstudio.models.tensorf import TensoRFModelConfig
from nerfstudio.models.vanilla_nerf import NeRFModel, VanillaModelConfig
from nerfstudio.pipelines.base_pipeline import VanillaPipelineConfig
from nerfstudio.pipelines.dynamic_batch import DynamicBatchPipelineConfig
from nerfstudio.plugins.registry import discover_methods


def _optimizer(lr=0.01, scheduler=None, radam=False, eps=1e-15):
    cls = RAdamOptimizerConfig if radam else AdamOptimizerConfig
    return dict(optimizer=cls(lr=lr, eps=eps), scheduler=scheduler)


def _decay(final=0.0001, steps=200000, **kwargs):
    return ExponentialDecaySchedulerConfig(lr_final=final, max_steps=steps, **kwargs)


def _trainer(name, manager, model, optimizers, dynamic=False, **kwargs):
    settings = dict(method_name=name, steps_per_save=2000, max_num_iterations=30000, mixed_precision=True, vis='viewer', viewer=ViewerConfig())
    settings.update(kwargs)
    cls = DynamicBatchPipelineConfig if dynamic else VanillaPipelineConfig
    return TrainerConfig(pipeline=cls(datamanager=manager, model=model), optimizers=optimizers, **settings)


def _camera(lr=0.001):
    return _optimizer(lr, _decay(lr / 10, 5000))


method_configs: Dict[str, Union[TrainerConfig, ExternalMethodDummyTrainerConfig]] = {}
for variant, rays in [('', 4096), ('-big', 8192), ('-huge', 16384)]:
    model = NerfactoModelConfig(eval_num_rays_per_chunk=32768, average_init_density=0.01, camera_optimizer=CameraOptimizerConfig(mode='SO3xR3'))
    if variant:
        model.num_nerf_samples_per_ray = 128 if variant == '-big' else 64
        model.num_proposal_samples_per_ray = (512, 256) if variant == '-big' else (512, 512)
        model.hidden_dim = model.hidden_dim_color = 128 if variant == '-big' else 256
        model.appearance_embed_dim = 128 if variant == '-big' else 32
        model.max_res = 4096 if variant == '-big' else 8192
        model.proposal_weights_anneal_max_num_iters = 5000
        model.log2_hashmap_size = 21
        if variant == '-huge':
            model.proposal_net_args_list = [dict(hidden_dim=16, log2_hashmap_size=17, num_levels=levels, max_res=res, use_linear=False) for levels, res in [(5, 512), (7, 2048)]]
    manager = ParallelDataManagerConfig(dataparser=NerfstudioDataParserConfig(), train_num_rays_per_batch=rays, eval_num_rays_per_batch=4096)
    optimizers = dict(proposal_networks=_optimizer(scheduler=None if variant else _decay(), radam=bool(variant)), fields=_optimizer(scheduler=_decay(steps=50000 if variant else 200000), radam=bool(variant)), camera_opt=_camera())
    method_configs['nerfacto' + variant] = _trainer('nerfacto', manager, model, optimizers, max_num_iterations=100000 if variant else 30000)

method_configs['depth-nerfacto'] = _trainer('depth-nerfacto', ParallelDataManagerConfig(_target=ParallelDataManager[DepthDataset], dataparser=NerfstudioDataParserConfig(), train_num_rays_per_batch=4096, eval_num_rays_per_batch=4096), DepthNerfactoModelConfig(eval_num_rays_per_chunk=32768, camera_optimizer=CameraOptimizerConfig(mode='SO3xR3')), dict(proposal_networks=_optimizer(), fields=_optimizer(), camera_opt=_camera()))
for bounded in (False, True):
    name = 'instant-ngp-bounded' if bounded else 'instant-ngp'
    manager = VanillaDataManagerConfig(dataparser=InstantNGPDataParserConfig() if bounded else NerfstudioDataParserConfig(), train_num_rays_per_batch=8192 if bounded else 4096)
    if not bounded:
        manager.eval_num_rays_per_batch = 4096
    model = InstantNGPModelConfig(eval_num_rays_per_chunk=8192)
    if bounded:
        model.grid_levels, model.alpha_thre, model.cone_angle = 1, 0.0, 0.0
        model.disable_scene_contraction, model.near_plane, model.background_color = True, 0.01, 'black'
    method_configs[name] = _trainer(name, manager, model, dict(fields=_optimizer(scheduler=_decay())), dynamic=True, viewer=ViewerConfig(num_rays_per_chunk=4096))

method_configs['mipnerf'] = TrainerConfig(method_name='mipnerf', pipeline=VanillaPipelineConfig(datamanager=VanillaDataManagerConfig(dataparser=NerfstudioDataParserConfig(), train_num_rays_per_batch=1024), model=VanillaModelConfig(_target=MipNerfModel, loss_coefficients=dict(rgb_loss_coarse=0.1, rgb_loss_fine=1.0), num_coarse_samples=128, num_importance_samples=128, eval_num_rays_per_chunk=1024)), optimizers=dict(fields=_optimizer(0.0005, radam=True, eps=1e-8)))
method_configs['semantic-nerfw'] = _trainer('semantic-nerfw', VanillaDataManagerConfig(_target=VanillaDataManager[SemanticDataset], dataparser=Sitcoms3DDataParserConfig(), train_num_rays_per_batch=4096, eval_num_rays_per_batch=8192), SemanticNerfWModelConfig(eval_num_rays_per_chunk=65536), dict(proposal_networks=_optimizer(), fields=_optimizer()), viewer=ViewerConfig(num_rays_per_chunk=65536))
for dynamic in (False, True):
    name = 'dnerf' if dynamic else 'vanilla-nerf'
    parser = DNeRFDataParserConfig() if dynamic else BlenderDataParserConfig()
    model = VanillaModelConfig(_target=NeRFModel)
    if dynamic:
        model.enable_temporal_distortion = True
        model.temporal_distortion_params = dict(kind=TemporalDistortionKind.DNERF)
    method_configs[name] = TrainerConfig(method_name=name, pipeline=VanillaPipelineConfig(datamanager=VanillaDataManagerConfig(dataparser=parser), model=model), optimizers={key: _optimizer(0.0005, radam=True, eps=1e-8) for key in ('fields', 'temporal_distortion')})
method_configs['tensorf'] = _trainer('tensorf', VanillaDataManagerConfig(dataparser=BlenderDataParserConfig(), train_num_rays_per_batch=4096, eval_num_rays_per_batch=4096), TensoRFModelConfig(regularization='tv', camera_optimizer=CameraOptimizerConfig(mode='off')), dict(fields=_optimizer(0.001, _decay(0.0001, 30000), eps=1e-8), encodings=_optimizer(0.02, _decay(0.002, 30000), eps=1e-8), camera_opt=_camera(0.0001)), mixed_precision=False)
method_configs['phototourism'] = _trainer('phototourism', VanillaDataManagerConfig(dataparser=PhototourismDataParserConfig(), train_num_rays_per_batch=4096, eval_num_rays_per_batch=4096, train_num_images_to_sample_from=40, eval_num_images_to_sample_from=40, train_num_times_to_repeat_images=100, eval_num_times_to_repeat_images=100), NerfactoModelConfig(eval_num_rays_per_chunk=32768, camera_optimizer=CameraOptimizerConfig(mode='SO3xR3')), dict(proposal_networks=_optimizer(), fields=_optimizer(), camera_opt=_camera()))
method_configs['generfacto'] = _trainer('generfacto', RandomCamerasDataManagerConfig(horizontal_rotation_warmup=3000), GenerfactoModelConfig(eval_num_rays_per_chunk=32768, distortion_loss_mult=1.0, interlevel_loss_mult=100.0, max_res=256, sphere_collider=True, initialize_density=True, taper_range=(0, 2000), random_background=True, proposal_warmup=2000, proposal_update_every=0, proposal_weights_anneal_max_num_iters=2000, start_lambertian_training=500, start_normals_training=2000, opacity_loss_mult=0.001, positional_prompting='discrete', guidance_scale=25), dict(proposal_networks=_optimizer(0.001), fields=_optimizer(0.0005)), experiment_name='', steps_per_eval_batch=50, steps_per_eval_image=50, steps_per_save=200)
for facto in (False, True):
    name = 'neus-facto' if facto else 'neus'
    rays = 2048 if facto else 1024
    manager = VanillaDataManagerConfig(_target=VanillaDataManager[SDFDataset], dataparser=SDFStudioDataParserConfig(), train_num_rays_per_batch=rays, eval_num_rays_per_batch=rays)
    model = NeuSModelConfig(eval_num_rays_per_chunk=rays) if not facto else NeuSFactoModelConfig(sdf_field=SDFFieldConfig(use_grid_feature=True, num_layers=2, num_layers_color=2, hidden_dim=256, bias=0.5, beta_init=0.8, use_appearance_embedding=False), background_model='none', eval_num_rays_per_chunk=rays)
    opts = {}
    if facto:
        opts['proposal_networks'] = _optimizer(scheduler=MultiStepSchedulerConfig(max_steps=20001, milestones=(10000, 1500, 18000)))
    for key in ('fields', 'field_background'):
        opts[key] = _optimizer(0.0005, CosineDecaySchedulerConfig(warm_up_end=500 if facto else 5000, learning_rate_alpha=0.05, max_steps=20001 if facto else 300000))
    method_configs[name] = _trainer(name, manager, model, opts, mixed_precision=False, steps_per_eval_image=5000 if facto else 500, steps_per_eval_batch=5000, steps_per_save=2000 if facto else 20000, steps_per_eval_all_images=1000000, max_num_iterations=20001 if facto else 100000)
for variant in ('', '-big', '-mcmc'):
    model = SplatfactoModelConfig()
    if variant:
        model.cull_alpha_thresh = 0.005
        if variant == '-big':
            model.densify_grad_thresh = 0.0005
        else:
            model.strategy, model.stop_split_at = 'mcmc', 25000
    opts = {name: _optimizer(lr) for name, lr in [('means', 0.00016), ('features_dc', 0.0025), ('features_rest', 0.0025 / 20), ('opacities', 0.05), ('scales', 0.005), ('quats', 0.001)]}
    opts['means']['scheduler'] = _decay(0.0000016, 30000)
    opts['camera_opt'] = _optimizer(0.0001, _decay(5e-7, 30000, warmup_steps=1000, lr_pre_warmup=0))
    opts['bilateral_grid'] = _optimizer(0.002, _decay(0.0001, 30000, warmup_steps=1000, lr_pre_warmup=0))
    method_configs['splatfacto' + variant] = _trainer('splatfacto', FullImageDatamanagerConfig(dataparser=NerfstudioDataParserConfig(load_3D_points=True), cache_images_type='uint8'), model, opts, mixed_precision=False, steps_per_eval_image=100, steps_per_eval_batch=0, steps_per_eval_all_images=1000)

descriptions = {
    'nerfacto': 'Recommended real-time model tuned for real captures. This model will be continually updated.',
    'nerfacto-huge': 'Larger version of Nerfacto with higher quality.',
    'depth-nerfacto': 'Nerfacto with depth supervision.',
    'instant-ngp': 'Implementation of Instant-NGP. Recommended real-time model for unbounded scenes.',
    'instant-ngp-bounded': 'Implementation of Instant-NGP. Recommended for bounded real and synthetic scenes',
    'mipnerf': 'High quality model for bounded scenes. (slow)',
    'semantic-nerfw': 'Predicts semantic segmentations and filters out transient objects.',
    'vanilla-nerf': 'Original NeRF model. (slow)',
    'tensorf': 'tensorf', 'dnerf': 'Dynamic-NeRF model. (slow)',
    'phototourism': 'Uses the Phototourism data.', 'generfacto': 'Generative Text to NeRF model',
    'neus': 'Implementation of NeuS. (slow)', 'neus-facto': 'Implementation of NeuS-Facto. (slow)',
    'splatfacto': 'Gaussian Splatting model', 'splatfacto-big': 'Larger version of Splatfacto with higher quality.'}


def merge_methods(methods, method_descriptions, new_methods, new_descriptions, overwrite=True):
    result, text = OrderedDict(methods), OrderedDict(method_descriptions)
    additions = {key: value for key, value in new_methods.items() if overwrite or key not in result}
    result.update(additions)
    text.update((key, new_descriptions.get(key, '')) for key in additions)
    return result, text


def sort_methods(methods, method_descriptions):
    return tuple(OrderedDict(sorted(mapping.items())) for mapping in (methods, method_descriptions))


all_methods, all_descriptions = sort_methods(*merge_methods(method_configs, descriptions, *discover_methods()))
all_methods, all_descriptions = merge_methods(all_methods, all_descriptions, *sort_methods(*get_external_methods()), overwrite=False)
AnnotatedBaseConfigUnion = tyro.conf.SuppressFixed[tyro.conf.FlagConversionOff[tyro.extras.subcommand_type_from_defaults(defaults=all_methods, descriptions=all_descriptions)]]
