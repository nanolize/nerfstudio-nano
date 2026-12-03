from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional, Tuple, Type, Union
import torch
from torch.nn import Parameter
from gsplat.strategy import DefaultStrategy, MCMCStrategy
try:
    from gsplat.rendering import rasterization
except ImportError:
    print('Please install gsplat>=1.0.0')
from pytorch_msssim import SSIM
from nerfstudio.cameras.camera_optimizers import CameraOptimizer, CameraOptimizerConfig
from nerfstudio.cameras.cameras import Cameras
from nerfstudio.data.scene_box import OrientedBox
from nerfstudio.engine.callbacks import TrainingCallback, TrainingCallbackAttributes, TrainingCallbackLocation
from nerfstudio.engine.optimizers import Optimizers
from nerfstudio.model_components.lib_bilagrid import BilateralGrid, color_correct, slice, total_variation_loss
from nerfstudio.models.base_model import Model, ModelConfig
from nerfstudio.models._common import nchw, scores
from nerfstudio.utils.colors import get_color
from nerfstudio.utils.math import k_nearest_sklearn, random_quat_tensor
from nerfstudio.utils.misc import torch_compile
from nerfstudio.utils.rich_utils import CONSOLE
from nerfstudio.utils.spherical_harmonics import RGB2SH, SH2RGB, num_sh_bases


def resize_image(image: torch.Tensor, d: int):
    # Non-overlapping area averages discard incomplete blocks at the right and bottom.
    return torch.nn.functional.avg_pool2d(image.float().permute(2, 0, 1), kernel_size=d, stride=d).permute(1, 2, 0)


@torch_compile()
def get_viewmat(optimized_camera_to_world):
    # Camera poses use OpenGL axes; gsplat uses positive camera Y and Z in the opposite directions.
    pose = optimized_camera_to_world
    rotation = (pose[:, :3, :3] * pose.new_tensor([1, -1, -1])).transpose(-1, -2)
    translation = -(rotation @ pose[:, :3, 3:4])
    upper = torch.cat((rotation, translation), dim=-1)
    bottom = pose.new_tensor([0, 0, 0, 1]).expand(pose.shape[0], 1, 4)
    return torch.cat((upper, bottom), dim=1)


@dataclass
class SplatfactoModelConfig(ModelConfig):
    _target: Type = field(default_factory=lambda: SplatfactoModel)
    warmup_length: int = 500
    refine_every: int = 100
    resolution_schedule: int = 3000
    background_color: Literal['random', 'black', 'white'] = 'random'
    num_downscales: int = 2
    cull_alpha_thresh: float = .1
    cull_scale_thresh: float = .5
    reset_alpha_every: int = 30
    densify_grad_thresh: float = .0008
    use_absgrad: bool = True
    densify_size_thresh: float = .01
    n_split_samples: int = 2
    sh_degree_interval: int = 1000
    cull_screen_size: float = .15
    split_screen_size: float = .05
    stop_screen_size_at: int = 4000
    random_init: bool = False
    num_random: int = 50000
    random_scale: float = 10.
    ssim_lambda: float = .2
    stop_split_at: int = 15000
    sh_degree: int = 3
    use_scale_regularization: bool = False
    max_gauss_ratio: float = 10.
    output_depth_during_training: bool = False
    rasterize_mode: Literal['classic', 'antialiased'] = 'classic'
    camera_optimizer: CameraOptimizerConfig = field(default_factory=lambda: CameraOptimizerConfig(mode='off'))
    use_bilateral_grid: bool = False
    grid_shape: Tuple[int, int, int] = (16, 16, 8)
    color_corrected_metrics: bool = False
    strategy: Literal['default', 'mcmc'] = 'default'
    max_gs_num: int = 1000000
    noise_lr: float = 5e5
    mcmc_opacity_reg: float = .01
    mcmc_scale_reg: float = .01


class SplatfactoModel(Model):
    config: SplatfactoModelConfig

    def __init__(self, *args, seed_points: Optional[Tuple[torch.Tensor, torch.Tensor]] = None, **kwargs):
        self.seed_points = seed_points
        super().__init__(*args, **kwargs)

    def populate_modules(self):
        c = self.config
        seeded = self.seed_points is not None and not c.random_init
        positions = self.seed_points[0] if seeded else (torch.rand(c.num_random, 3) - .5) * c.random_scale
        positions = Parameter(positions)
        distance, _ = k_nearest_sklearn(positions.data, 3)
        n = positions.shape[0]
        scales = Parameter(distance.mean(-1, keepdim=True).repeat(1, 3).log())
        rotations = Parameter(random_quat_tensor(n))
        bases = num_sh_bases(c.sh_degree)
        if seeded and self.seed_points[1].shape[0] > 0:
            harmonics = torch.zeros(self.seed_points[1].shape[0], bases, 3, dtype=torch.float32).cuda()
            rgb = self.seed_points[1] / 255
            if c.sh_degree > 0:
                harmonics[:, 0, :3] = RGB2SH(rgb)
            else:
                CONSOLE.log('use color only optimization with sigmoid activation')
                harmonics[:, 0, :3] = torch.logit(rgb, eps=1e-10)
            dc, rest = Parameter(harmonics[:, 0]), Parameter(harmonics[:, 1:])
        else:
            dc, rest = Parameter(torch.rand(n, 3)), Parameter(torch.zeros(n, bases - 1, 3))
        self.gauss_params = torch.nn.ParameterDict(dict(means=positions, scales=scales, quats=rotations,
            features_dc=dc, features_rest=rest, opacities=Parameter(torch.full((n, 1), .1).logit())))
        self.camera_optimizer = c.camera_optimizer.setup(num_cameras=self.num_train_data, device='cpu')
        from torchmetrics.image import PeakSignalNoiseRatio
        from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
        self.psnr = PeakSignalNoiseRatio(data_range=1.)
        self.ssim = SSIM(data_range=1., size_average=True, channel=3)
        self.lpips = LearnedPerceptualImagePatchSimilarity(normalize=True)
        self.step = 0
        self.crop_box = None
        self.background_color = torch.tensor([.1490, .1647, .2157]) if c.background_color == 'random' else get_color(c.background_color)
        if c.use_bilateral_grid:
            self.bil_grids = BilateralGrid(num=self.num_train_data, grid_X=c.grid_shape[0], grid_Y=c.grid_shape[1], grid_W=c.grid_shape[2])
        if c.strategy == 'default':
            self.strategy = DefaultStrategy(prune_opa=c.cull_alpha_thresh, grow_grad2d=c.densify_grad_thresh,
                grow_scale3d=c.densify_size_thresh, grow_scale2d=c.split_screen_size, prune_scale3d=c.cull_scale_thresh,
                prune_scale2d=c.cull_screen_size, refine_scale2d_stop_iter=c.stop_screen_size_at,
                refine_start_iter=c.warmup_length, refine_stop_iter=c.stop_split_at,
                reset_every=c.reset_alpha_every * c.refine_every, refine_every=c.refine_every,
                pause_refine_after_reset=self.num_train_data + c.refine_every, absgrad=c.use_absgrad,
                revised_opacity=False, verbose=True)
            self.strategy_state = self.strategy.initialize_state(scene_scale=1.)
        elif c.strategy == 'mcmc':
            self.strategy = MCMCStrategy(cap_max=c.max_gs_num, noise_lr=c.noise_lr, refine_start_iter=c.warmup_length,
                refine_stop_iter=c.stop_split_at, refine_every=c.refine_every, min_opacity=c.cull_alpha_thresh, verbose=False)
            self.strategy_state = self.strategy.initialize_state()
        else:
            raise ValueError(f'Splatfacto does not support strategy {c.strategy}\n                             Currently, the supported strategies include default and mcmc.')

    @property
    def colors(self):
        return SH2RGB(self.features_dc) if self.config.sh_degree > 0 else self.features_dc.sigmoid()

    @property
    def shs_0(self):
        return self.features_dc if self.config.sh_degree > 0 else RGB2SH(self.features_dc.sigmoid())

    @property
    def shs_rest(self):
        return self.features_rest

    @property
    def num_points(self):
        return len(self.means)

    @property
    def means(self):
        return self.gauss_params['means']

    @property
    def scales(self):
        return self.gauss_params['scales']

    @property
    def quats(self):
        return self.gauss_params['quats']

    @property
    def features_dc(self):
        return self.gauss_params['features_dc']

    @property
    def features_rest(self):
        return self.gauss_params['features_rest']

    @property
    def opacities(self):
        return self.gauss_params['opacities']

    def load_state_dict(self, dict, **kwargs):
        self.step = 30000
        if 'means' in dict:
            for name in ('means', 'scales', 'quats', 'features_dc', 'features_rest', 'opacities'):
                dict['gauss_params.' + name] = dict[name]
        count = dict['gauss_params.means'].shape[0]
        for key, value in self.gauss_params.items():
            self.gauss_params[key] = Parameter(torch.zeros((count, *value.shape[1:]), device=self.device))
        super().load_state_dict(dict, **kwargs)

    def set_crop(self, crop_box: Optional[OrientedBox]):
        self.crop_box = crop_box

    def set_background(self, background_color: torch.Tensor):
        assert background_color.shape == (3,)
        self.background_color = background_color

    def step_post_backward(self, step):
        assert step == self.step
        if isinstance(self.strategy, DefaultStrategy):
            options = {'packed': False}
        elif isinstance(self.strategy, MCMCStrategy):
            options = {'lr': self.schedulers['means'].get_last_lr()[0]}
        else:
            raise ValueError(f'Unknown strategy {self.strategy}')
        self.strategy.step_post_backward(params=self.gauss_params, optimizers=self.optimizers,
            state=self.strategy_state, step=step, info=self.info, **options)

    def get_training_callbacks(self, training_callback_attributes: TrainingCallbackAttributes) -> List[TrainingCallback]:
        return [TrainingCallback([TrainingCallbackLocation.BEFORE_TRAIN_ITERATION], self.step_cb, args=[training_callback_attributes.optimizers]),
                TrainingCallback([TrainingCallbackLocation.AFTER_TRAIN_ITERATION], self.step_post_backward)]

    def step_cb(self, optimizers: Optimizers, step):
        self.step, self.optimizers, self.schedulers = step, optimizers.optimizers, optimizers.schedulers

    def get_gaussian_param_groups(self) -> Dict[str, List[Parameter]]:
        return {key: [self.gauss_params[key]] for key in ('means', 'scales', 'quats', 'features_dc', 'features_rest', 'opacities')}

    def get_param_groups(self) -> Dict[str, List[Parameter]]:
        groups = self.get_gaussian_param_groups()
        if self.config.use_bilateral_grid:
            groups['bilateral_grid'] = list(self.bil_grids.parameters())
        self.camera_optimizer.get_param_groups(param_groups=groups)
        return groups

    def _get_downscale_factor(self):
        return 2 ** max(0, self.config.num_downscales - self.step // self.config.resolution_schedule) if self.training else 1

    def _downscale_if_required(self, image):
        factor = self._get_downscale_factor()
        return image if factor <= 1 else resize_image(image, factor)

    @staticmethod
    def get_empty_outputs(width: int, height: int, background: torch.Tensor) -> Dict[str, Union[torch.Tensor, List]]:
        return dict(rgb=background.repeat(height, width, 1), depth=background.new_full((height, width, 1), 10),
                    accumulation=background.new_zeros(height, width, 1), background=background)

    def _get_background_color(self):
        kind = self.config.background_color
        if kind == 'random':
            return torch.rand(3, device=self.device) if self.training else self.background_color.to(self.device)
        if kind == 'white':
            return torch.ones(3, device=self.device)
        if kind == 'black':
            return torch.zeros(3, device=self.device)
        raise ValueError(f'Unknown background color {kind}')

    def _apply_bilateral_grid(self, rgb: torch.Tensor, cam_idx: int, H: int, W: int) -> torch.Tensor:
        y, x = torch.meshgrid(torch.linspace(0, 1, H, device=self.device), torch.linspace(0, 1, W, device=self.device), indexing='ij')
        return slice(bil_grids=self.bil_grids, rgb=rgb, xy=torch.stack((x, y), -1)[None],
                     grid_idx=torch.tensor(cam_idx, device=self.device, dtype=torch.long))['rgb']

    def get_outputs(self, camera: Cameras) -> Dict[str, Union[torch.Tensor, List]]:
        if not isinstance(camera, Cameras):
            print('Called get_outputs with not a camera')
            return {}
        if self.training:
            assert camera.shape[0] == 1, 'Only one camera at a time'
            pose = self.camera_optimizer.apply_to_camera(camera)
        else:
            pose = camera.camera_to_worlds
        selected = None
        if self.crop_box is not None and not self.training:
            selected = self.crop_box.within(self.means).squeeze()
            if selected.sum() == 0:
                return self.get_empty_outputs(int(camera.width.item()), int(camera.height.item()), self.background_color)
        parameters = {name: value if selected is None else value[selected] for name, value in self.gauss_params.items()}
        harmonics = torch.cat((parameters['features_dc'][:, None, :], parameters['features_rest']), 1)
        factor = self._get_downscale_factor()
        camera.rescale_output_resolution(1 / factor)
        view = get_viewmat(pose)
        intrinsics = camera.get_intrinsics_matrices().cuda()
        width, height = int(camera.width.item()), int(camera.height.item())
        self.last_size = (height, width)
        camera.rescale_output_resolution(factor)
        c = self.config
        if c.rasterize_mode not in ('antialiased', 'classic'):
            raise ValueError('Unknown rasterize_mode: %s', c.rasterize_mode)
        mode = 'RGB+ED' if c.output_depth_during_training or not self.training else 'RGB'
        degree = min(self.step // c.sh_degree_interval, c.sh_degree) if c.sh_degree > 0 else None
        if c.sh_degree <= 0:
            harmonics = harmonics.sigmoid().squeeze(1)
        rendered, alpha, self.info = rasterization(means=parameters['means'], quats=parameters['quats'],
            scales=parameters['scales'].exp(), opacities=parameters['opacities'].sigmoid().squeeze(-1),
            colors=harmonics, viewmats=view, Ks=intrinsics, width=width, height=height, packed=False,
            near_plane=.01, far_plane=1e10, render_mode=mode, sh_degree=degree, sparse_grad=False,
            absgrad=self.strategy.absgrad if isinstance(self.strategy, DefaultStrategy) else False,
            rasterize_mode=c.rasterize_mode)
        if self.training:
            self.strategy.step_pre_backward(self.gauss_params, self.optimizers, self.strategy_state, self.step, self.info)
        background = self._get_background_color()
        color = (rendered[..., :3] + (1 - alpha) * background).clamp(0, 1)
        if c.use_bilateral_grid and self.training and camera.metadata is not None and 'cam_idx' in camera.metadata:
            color = self._apply_bilateral_grid(color, camera.metadata['cam_idx'], height, width)
        depth = None
        if mode == 'RGB+ED':
            depth = rendered[..., 3:4]
            depth = torch.where(alpha > 0, depth, depth.detach().max()).squeeze(0)
        if background.shape[0] == 3 and not self.training:
            background = background.expand(height, width, 3)
        return dict(rgb=color.squeeze(0), depth=depth, accumulation=alpha.squeeze(0), background=background)

    def get_gt_img(self, image: torch.Tensor):
        return self._downscale_if_required(image.float() / 255 if image.dtype == torch.uint8 else image).to(self.device)

    def composite_with_background(self, image, background) -> torch.Tensor:
        if image.shape[2] != 4:
            return image
        alpha = image[..., 3:4]
        return image[..., :3] * alpha + background * (1 - alpha)

    def get_metrics_dict(self, outputs, batch) -> Dict[str, torch.Tensor]:
        target = self.composite_with_background(self.get_gt_img(batch['image']), outputs['background'])
        result = dict(psnr=self.psnr(outputs['rgb'], target))
        if self.config.color_corrected_metrics:
            result['cc_psnr'] = self.psnr(color_correct(outputs['rgb'], target), target)
        result['gaussian_count'] = self.num_points
        self.camera_optimizer.get_metrics_dict(result)
        return result

    def get_loss_dict(self, outputs, batch, metrics_dict=None) -> Dict[str, torch.Tensor]:
        target = self.composite_with_background(self.get_gt_img(batch['image']), outputs['background'])
        prediction = outputs['rgb']
        if 'mask' in batch:
            mask = self._downscale_if_required(batch['mask']).to(self.device)
            assert mask.shape[:2] == target.shape[:2] == prediction.shape[:2]
            target, prediction = target * mask, prediction * mask
        c = self.config
        l1 = (target - prediction).abs().mean()
        ssim_loss = 1 - self.ssim(nchw(target), nchw(prediction))
        regularizer = torch.tensor(0.).to(self.device)
        if c.use_scale_regularization and self.step % 10 == 0:
            sizes = self.scales.exp()
            ratio = sizes.amax(-1) / sizes.amin(-1)
            regularizer = .1 * (torch.maximum(ratio, torch.tensor(c.max_gauss_ratio)) - c.max_gauss_ratio).mean()
        result = dict(main_loss=(1 - c.ssim_lambda) * l1 + c.ssim_lambda * ssim_loss, scale_reg=regularizer)
        if c.strategy == 'mcmc':
            if c.mcmc_opacity_reg > 0:
                result['mcmc_opacity_reg'] = c.mcmc_opacity_reg * self.gauss_params['opacities'].sigmoid().abs().mean()
            if c.mcmc_scale_reg > 0:
                result['mcmc_scale_reg'] = c.mcmc_scale_reg * self.gauss_params['scales'].exp().abs().mean()
        if self.training:
            self.camera_optimizer.get_loss_dict(result)
            if c.use_bilateral_grid:
                result['tv_loss'] = total_variation_loss(self.bil_grids.grids) * 10
        return result

    @torch.no_grad()
    def get_outputs_for_camera(self, camera: Cameras, obb_box: Optional[OrientedBox] = None) -> Dict[str, torch.Tensor]:
        assert camera is not None, 'must provide camera to gaussian model'
        self.set_crop(obb_box)
        return self.get_outputs(camera.to(self.device))

    def get_image_metrics_and_images(self, outputs: Dict[str, torch.Tensor], batch: Dict[str, torch.Tensor]) -> Tuple[Dict[str, float], Dict[str, torch.Tensor]]:
        target = self.composite_with_background(self.get_gt_img(batch['image']), outputs['background'])
        metrics = scores(self, target, outputs['rgb'])
        if self.config.color_corrected_metrics:
            corrected = scores(self, target, color_correct(outputs['rgb'], target))
            metrics.update({'cc_' + key: value for key, value in corrected.items()})
        return metrics, {'img': torch.cat((target, outputs['rgb']), 1)}
