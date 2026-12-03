import contextlib
from abc import abstractmethod
from typing import Any, Callable, List, Optional, Protocol, Tuple, Union
import torch
from torch import Tensor, nn
from jaxtyping import Float
from nerfacc import OccGridEstimator
from nerfstudio.cameras.rays import Frustums, RayBundle, RaySamples


def _from_edges(bundle, edges, to_distance):
    distance = to_distance(edges)
    return bundle.get_ray_samples(bin_starts=distance[..., :-1, None], bin_ends=distance[..., 1:, None],
        spacing_starts=edges[..., :-1, None], spacing_ends=edges[..., 1:, None], spacing_to_euclidean_fn=to_distance)


class Sampler(nn.Module):
    def __init__(self, num_samples: Optional[int] = None) -> None:
        super().__init__()
        self.num_samples = num_samples

    @abstractmethod
    def generate_ray_samples(self) -> Any:
        pass

    def forward(self, *args, **kwargs) -> Any:
        return self.generate_ray_samples(*args, **kwargs)


class SpacedSampler(Sampler):
    def __init__(self, spacing_fn: Callable, spacing_fn_inv: Callable, num_samples: Optional[int] = None,
                 train_stratified=True, single_jitter=False) -> None:
        super().__init__(num_samples)
        self.spacing_fn, self.spacing_fn_inv = spacing_fn, spacing_fn_inv
        self.train_stratified, self.single_jitter = train_stratified, single_jitter

    def generate_ray_samples(self, ray_bundle: Optional[RayBundle] = None, num_samples: Optional[int] = None) -> RaySamples:
        assert ray_bundle is not None and ray_bundle.nears is not None and ray_bundle.fars is not None
        count = num_samples or self.num_samples
        assert count is not None
        edges = torch.linspace(0, 1, count + 1).to(ray_bundle.origins.device)[None]
        if self.training and self.train_stratified:
            noise = torch.rand(ray_bundle.origins.shape[0], 1 if self.single_jitter else count + 1, device=edges.device, dtype=edges.dtype)
            mid = (edges[:, 1:] + edges[:, :-1]) * .5
            low, high = torch.cat((edges[:, :1], mid), -1), torch.cat((mid, edges[:, -1:]), -1)
            edges = low + noise * (high - low)
        near, far = self.spacing_fn(ray_bundle.nears), self.spacing_fn(ray_bundle.fars)
        def to_distance(t):
            return self.spacing_fn_inv(t * far + (1 - t) * near)
        return _from_edges(ray_bundle, edges, to_distance)


class UniformSampler(SpacedSampler):
    def __init__(self, num_samples: Optional[int] = None, train_stratified=True, single_jitter=False) -> None:
        super().__init__(lambda v: v, lambda v: v, num_samples, train_stratified, single_jitter)


class LinearDisparitySampler(SpacedSampler):
    def __init__(self, num_samples: Optional[int] = None, train_stratified=True, single_jitter=False) -> None:
        super().__init__(torch.reciprocal, torch.reciprocal, num_samples, train_stratified, single_jitter)


class SqrtSampler(SpacedSampler):
    def __init__(self, num_samples: Optional[int] = None, train_stratified=True, single_jitter=False) -> None:
        super().__init__(torch.sqrt, torch.square, num_samples, train_stratified, single_jitter)


class LogSampler(SpacedSampler):
    def __init__(self, num_samples: Optional[int] = None, train_stratified=True, single_jitter=False) -> None:
        super().__init__(torch.log, torch.exp, num_samples, train_stratified, single_jitter)


class UniformLinDispPiecewiseSampler(SpacedSampler):
    def __init__(self, num_samples: Optional[int] = None, train_stratified=True, single_jitter=False) -> None:
        def spacing(t):
            return torch.where(t < 1, t * .5, 1 - .5 / t)
        def inverse(t):
            return torch.where(t < .5, t * 2, .5 / (1 - t))
        super().__init__(spacing, inverse, num_samples, train_stratified, single_jitter)


class PDFSampler(Sampler):
    def __init__(self, num_samples: Optional[int] = None, train_stratified: bool = True, single_jitter: bool = False,
                 include_original: bool = True, histogram_padding: float = .01) -> None:
        super().__init__(num_samples)
        self.train_stratified, self.single_jitter = train_stratified, single_jitter
        self.include_original, self.histogram_padding = include_original, histogram_padding

    def generate_ray_samples(self, ray_bundle: Optional[RayBundle] = None, ray_samples: Optional[RaySamples] = None,
                             weights: Optional[Float[Tensor, '*batch num_samples 1']] = None,
                             num_samples: Optional[int] = None, eps: float = 1e-5) -> RaySamples:
        if ray_bundle is None or ray_samples is None:
            raise ValueError('ray_samples and ray_bundle must be provided')
        assert weights is not None, 'weights must be provided'
        count = num_samples or self.num_samples
        assert count is not None
        count += 1
        mass = weights[..., 0] + self.histogram_padding
        total = mass.sum(-1, keepdim=True)
        extra = (eps - total).relu()
        probability = (mass + extra / mass.shape[-1]) / (total + extra)
        cumulative = probability.cumsum(-1).clamp_max(1)
        cumulative = torch.cat((torch.zeros_like(cumulative[..., :1]), cumulative), -1)
        quantiles = torch.linspace(0, 1 - 1 / count, count, device=cumulative.device).expand(*cumulative.shape[:-1], count)
        if self.training and self.train_stratified:
            quantiles = quantiles + torch.rand(*cumulative.shape[:-1], 1 if self.single_jitter else count, device=cumulative.device) / count
        else:
            quantiles = quantiles + .5 / count
        quantiles = quantiles.contiguous()
        assert ray_samples.spacing_starts is not None and ray_samples.spacing_ends is not None, 'ray_sample spacing_starts and spacing_ends must be provided'
        assert ray_samples.spacing_to_euclidean_fn is not None, 'ray_samples.spacing_to_euclidean_fn must be provided'
        old = torch.cat((ray_samples.spacing_starts[..., 0], ray_samples.spacing_ends[..., -1:, 0]), -1)
        upper = torch.searchsorted(cumulative, quantiles, right=True)
        lower = (upper - 1).clamp(0, old.shape[-1] - 1)
        upper = upper.clamp(0, old.shape[-1] - 1)
        c0, c1 = cumulative.gather(-1, lower), cumulative.gather(-1, upper)
        b0, b1 = old.gather(-1, lower), old.gather(-1, upper)
        ratio = ((quantiles - c0) / (c1 - c0)).nan_to_num(nan=0).clamp(0, 1)
        edges = b0 + ratio * (b1 - b0)
        if self.include_original:
            edges = torch.cat((old, edges), -1).sort(-1).values
        return _from_edges(ray_bundle, edges.detach(), ray_samples.spacing_to_euclidean_fn)


class DensityFn(Protocol):
    def __call__(self, positions: Float[Tensor, '*batch 3'], times: Optional[Float[Tensor, '*batch 1']] = None) -> Float[Tensor, '*batch 1']:
        ...


class VolumetricSampler(Sampler):
    def __init__(self, occupancy_grid: OccGridEstimator, density_fn: Optional[DensityFn] = None):
        super().__init__()
        assert occupancy_grid is not None
        self.occupancy_grid, self.density_fn = occupancy_grid, density_fn

    def get_sigma_fn(self, origins, directions, times=None) -> Optional[Callable]:
        if not self.training or self.density_fn is None:
            return None
        density = self.density_fn
        def sigma_fn(t_starts, t_ends, ray_indices):
            points = origins[ray_indices] + directions[ray_indices] * ((t_starts + t_ends) * .5)[:, None]
            result = density(points) if times is None else density(points, times[ray_indices])
            return result.squeeze(-1)
        return sigma_fn

    def generate_ray_samples(self) -> RaySamples:
        raise RuntimeError('The VolumetricSampler fuses sample generation and density check together. Please call forward() directly.')

    def forward(self, ray_bundle: RayBundle, render_step_size: float, near_plane: float = 0., far_plane: Optional[float] = None,
                alpha_thre: float = .01, cone_angle: float = 0.) -> Tuple[RaySamples, Float[Tensor, 'total_samples ']]:
        origin, direction = ray_bundle.origins.contiguous(), ray_bundle.directions.contiguous()
        bounded = ray_bundle.nears is not None and ray_bundle.fars is not None
        indices, starts, ends = self.occupancy_grid.sampling(rays_o=origin, rays_d=direction,
            t_min=ray_bundle.nears.contiguous().reshape(-1) if bounded else None,
            t_max=ray_bundle.fars.contiguous().reshape(-1) if bounded else None,
            sigma_fn=self.get_sigma_fn(origin, direction, ray_bundle.times), render_step_size=render_step_size,
            near_plane=near_plane, far_plane=1e10 if far_plane is None else far_plane,
            stratified=self.training, cone_angle=cone_angle, alpha_thre=alpha_thre)
        if starts.numel() == 0:
            indices = torch.zeros(1, device=origin.device, dtype=torch.long)
            starts, ends = starts.new_ones(1), ends.new_ones(1)
        samples = RaySamples(frustums=Frustums(origins=origin[indices], directions=direction[indices],
            starts=starts[:, None], ends=ends[:, None], pixel_area=ray_bundle[indices].pixel_area),
            camera_indices=None if ray_bundle.camera_indices is None else ray_bundle.camera_indices.contiguous()[indices])
        if ray_bundle.times is not None:
            samples.times = ray_bundle.times[indices]
        return samples, indices


class ProposalNetworkSampler(Sampler):
    def __init__(self, num_proposal_samples_per_ray: Tuple[int, ...] = (64,), num_nerf_samples_per_ray: int = 32,
                 num_proposal_network_iterations: int = 2, single_jitter: bool = False, update_sched: Callable = lambda x: 1,
                 initial_sampler: Optional[Sampler] = None, pdf_sampler: Optional[PDFSampler] = None) -> None:
        super().__init__()
        if num_proposal_network_iterations < 1:
            raise ValueError('num_proposal_network_iterations must be >= 1')
        self.num_proposal_samples_per_ray, self.num_nerf_samples_per_ray = num_proposal_samples_per_ray, num_nerf_samples_per_ray
        self.num_proposal_network_iterations, self.update_sched = num_proposal_network_iterations, update_sched
        self.initial_sampler = initial_sampler if initial_sampler is not None else UniformLinDispPiecewiseSampler(single_jitter=single_jitter)
        self.pdf_sampler = pdf_sampler if pdf_sampler is not None else PDFSampler(include_original=False, single_jitter=single_jitter)
        self._anneal, self._steps_since_update, self._step = 1., 0, 0

    def set_anneal(self, anneal: float) -> None:
        self._anneal = anneal

    def step_cb(self, step):
        self._step, self._steps_since_update = step, self._steps_since_update + 1

    def generate_ray_samples(self, ray_bundle: Optional[RayBundle] = None, density_fns: Optional[List[Callable]] = None) -> Tuple[RaySamples, List, List]:
        assert ray_bundle is not None and density_fns is not None
        update = self._steps_since_update > self.update_sched(self._step) or self._step < 10
        stored_weights, stored_samples = [], []
        samples = None
        for level in range(self.num_proposal_network_iterations + 1):
            proposal = level < self.num_proposal_network_iterations
            count = self.num_proposal_samples_per_ray[level] if proposal else self.num_nerf_samples_per_ray
            samples = self.initial_sampler(ray_bundle, num_samples=count) if level == 0 else self.pdf_sampler(
                ray_bundle, samples, stored_weights[-1].pow(self._anneal), num_samples=count)
            if proposal:
                with contextlib.nullcontext() if update else torch.no_grad():
                    density = density_fns[level](samples.frustums.get_positions())
                stored_weights.append(samples.get_weights(density))
                stored_samples.append(samples)
        if update:
            self._steps_since_update = 0
        return samples, stored_weights, stored_samples


class NeuSSampler(Sampler):
    def __init__(self, num_samples: int = 64, num_samples_importance: int = 64, num_samples_outside: int = 32,
                 num_upsample_steps: int = 4, base_variance: float = 64, single_jitter: bool = True) -> None:
        super().__init__(num_samples)
        self.num_samples_importance, self.num_samples_outside = num_samples_importance, num_samples_outside
        self.num_upsample_steps, self.base_variance, self.single_jitter = num_upsample_steps, base_variance, single_jitter
        self.uniform_sampler = UniformSampler(single_jitter=single_jitter)
        self.pdf_sampler = PDFSampler(single_jitter=single_jitter, include_original=False, histogram_padding=1e-5)
        self.outside_sampler = LinearDisparitySampler()

    def generate_ray_samples(self, ray_bundle: Optional[RayBundle] = None, sdf_fn: Optional[Callable[[RaySamples], torch.Tensor]] = None,
                             ray_samples: Optional[RaySamples] = None) -> Union[Tuple[RaySamples, torch.Tensor], RaySamples]:
        assert ray_bundle is not None and sdf_fn is not None
        merged = self.uniform_sampler(ray_bundle, num_samples=self.num_samples) if ray_samples is None else ray_samples
        fresh, sdf, order = merged, None, None
        for iteration in range(self.num_upsample_steps):
            with torch.no_grad():
                additional_sdf = sdf_fn(fresh)
            sdf = additional_sdf if order is None else torch.cat((sdf.squeeze(-1), additional_sdf.squeeze(-1)), -1).gather(1, order)[..., None]
            alpha = self.rendering_sdf_with_fixed_inv_s(merged, sdf.reshape(merged.shape), self.base_variance * 2 ** iteration)
            weights = merged.get_weights_and_transmittance_from_alphas(alpha[..., None], weights_only=True)
            weights = torch.cat((weights, torch.zeros_like(weights[:, :1])), 1)
            fresh = self.pdf_sampler(ray_bundle, merged, weights, num_samples=self.num_samples_importance // self.num_upsample_steps)
            merged, order = self.merge_ray_samples(ray_bundle, merged, fresh)
        return merged

    @staticmethod
    def rendering_sdf_with_fixed_inv_s(ray_samples: RaySamples, sdf: Float[Tensor, 'num_samples 1'], inv_s: int) -> Float[Tensor, 'num_samples 1']:
        assert ray_samples.deltas is not None
        interval = ray_samples.deltas[:, :-1, 0]
        midpoint = (sdf[:, 1:] + sdf[:, :-1]) * .5
        slope = (sdf[:, 1:] - sdf[:, :-1]) / (interval + 1e-5)
        preceding = torch.cat((torch.zeros((ray_samples.shape[0], 1), device=sdf.device), slope[:, :-1]), -1)
        slope = torch.minimum(slope, preceding).clamp(-1000, 0)
        cdf_start = ((midpoint - slope * interval * .5) * inv_s).sigmoid()
        cdf_end = ((midpoint + slope * interval * .5) * inv_s).sigmoid()
        return (cdf_start - cdf_end + 1e-5) / (cdf_start + 1e-5)

    @staticmethod
    def merge_ray_samples(ray_bundle: RayBundle, ray_samples_1: RaySamples, ray_samples_2: RaySamples):
        for sample in (ray_samples_1, ray_samples_2):
            assert sample.spacing_starts is not None and sample.spacing_ends is not None
        assert ray_samples_1.spacing_to_euclidean_fn is not None
        edges, order = torch.cat((ray_samples_1.spacing_starts[..., 0], ray_samples_2.spacing_starts[..., 0]), -1).sort(-1)
        end = torch.maximum(ray_samples_1.spacing_ends[..., -1:, 0], ray_samples_2.spacing_ends[..., -1:, 0])
        return _from_edges(ray_bundle, torch.cat((edges, end), -1).detach(), ray_samples_1.spacing_to_euclidean_fn), order
