import math
import random
from dataclasses import dataclass, field
from typing import Callable, Dict, Literal, Optional, Tuple, Union, overload
import torch
from torch import Tensor
from jaxtyping import Float, Int, Shaped
from nerfstudio.utils.math import Gaussians, conical_frustum_to_gaussian
from nerfstudio.utils.tensor_dataclass import TensorDataclass

TORCH_DEVICE = Union[str, torch.device]


@dataclass
class Frustums(TensorDataclass):
    origins: Float[Tensor, '*bs 3']
    directions: Float[Tensor, '*bs 3']
    starts: Float[Tensor, '*bs 1']
    ends: Float[Tensor, '*bs 1']
    pixel_area: Float[Tensor, '*bs 1']
    offsets: Optional[Float[Tensor, '*bs 3']] = None

    def get_positions(self) -> Float[Tensor, '*batch 3']:
        center = self.get_start_positions() + self.directions * ((self.ends-self.starts) * .5)
        return center if self.offsets is None else center + self.offsets

    def get_start_positions(self) -> Float[Tensor, '*batch 3']:
        return torch.addcmul(self.origins, self.directions, self.starts)

    def set_offsets(self, offsets):
        self.offsets = offsets

    def get_gaussian_blob(self) -> Gaussians:
        if self.offsets is not None:
            raise NotImplementedError()
        return conical_frustum_to_gaussian(self.origins, self.directions, self.starts, self.ends, self.pixel_area.sqrt() / math.sqrt(math.pi))

    @classmethod
    def get_mock_frustum(cls, device: Optional[TORCH_DEVICE]='cpu') -> 'Frustums':
        return cls(**{key: torch.ones(1, n, device=device) for key, n in [('origins',3),('directions',3),('starts',1),('ends',1),('pixel_area',1)]})


@dataclass
class RaySamples(TensorDataclass):
    frustums: Frustums
    camera_indices: Optional[Int[Tensor, '*bs 1']] = None
    deltas: Optional[Float[Tensor, '*bs 1']] = None
    spacing_starts: Optional[Float[Tensor, '*bs num_samples 1']] = None
    spacing_ends: Optional[Float[Tensor, '*bs num_samples 1']] = None
    spacing_to_euclidean_fn: Optional[Callable] = None
    metadata: Optional[Dict[str, Shaped[Tensor, '*bs latent_dims']]] = None
    times: Optional[Float[Tensor, '*batch 1']] = None

    def get_weights(self, densities: Float[Tensor, '*batch num_samples 1']) -> Float[Tensor, '*batch num_samples 1']:
        assert self.deltas is not None, 'Deltas must be set to compute weights'
        optical = densities * self.deltas
        before = torch.cat((torch.zeros_like(optical[..., :1, :]), optical[..., :-1, :].cumsum(-2)), -2)
        return torch.nan_to_num((1 - (-optical).exp()) * (-before).exp())

    @overload
    @staticmethod
    def get_weights_and_transmittance_from_alphas(alphas: Float[Tensor, '*batch num_samples 1'], weights_only: Literal[True]) -> Float[Tensor, '*batch num_samples 1']: ...

    @overload
    @staticmethod
    def get_weights_and_transmittance_from_alphas(alphas: Float[Tensor, '*batch num_samples 1'], weights_only: Literal[False]=False) -> Tuple[Float[Tensor, '*batch num_samples 1'], Float[Tensor, '*batch num_samples 1']]: ...

    @staticmethod
    def get_weights_and_transmittance_from_alphas(alphas: Float[Tensor, '*batch num_samples 1'], weights_only: bool=False) -> Union[Float[Tensor, '*batch num_samples 1'], Tuple[Float[Tensor, '*batch num_samples 1'], Float[Tensor, '*batch num_samples 1']]]:
        survival = torch.cat((torch.ones_like(alphas[..., :1, :]), 1-alphas+1e-7), -2).cumprod(-2)
        weight = survival[..., :-1, :] * alphas
        return weight if weights_only else (weight, survival)


@dataclass
class RayBundle(TensorDataclass):
    origins: Float[Tensor, '*batch 3']
    directions: Float[Tensor, '*batch 3']
    pixel_area: Float[Tensor, '*batch 1']
    camera_indices: Optional[Int[Tensor, '*batch 1']] = None
    nears: Optional[Float[Tensor, '*batch 1']] = None
    fars: Optional[Float[Tensor, '*batch 1']] = None
    metadata: Dict[str, Shaped[Tensor, 'num_rays latent_dims']] = field(default_factory=dict)
    times: Optional[Float[Tensor, '*batch 1']] = None

    def set_camera_indices(self, camera_index: int) -> None:
        self.camera_indices = torch.full_like(self.origins[..., :1], camera_index, dtype=torch.long)

    def __len__(self) -> int:
        return self.origins.numel() // self.origins.shape[-1]

    def sample(self, num_rays: int) -> 'RayBundle':
        assert num_rays <= len(self)
        return self[(random.sample(range(len(self)), k=num_rays),)]

    def get_row_major_sliced_ray_bundle(self, start_idx: int, end_idx: int) -> 'RayBundle':
        return self.reshape((-1,))[slice(start_idx, end_idx)]

    def get_ray_samples(self, bin_starts: Float[Tensor, '*bs num_samples 1'], bin_ends: Float[Tensor, '*bs num_samples 1'], spacing_starts: Optional[Float[Tensor, '*bs num_samples 1']]=None, spacing_ends: Optional[Float[Tensor, '*bs num_samples 1']]=None, spacing_to_euclidean_fn: Optional[Callable]=None) -> RaySamples:
        expanded = self[..., None]
        frustum = Frustums(expanded.origins, expanded.directions, bin_starts, bin_ends, expanded.pixel_area)
        return RaySamples(frustum, expanded.camera_indices, bin_ends-bin_starts, spacing_starts, spacing_ends, spacing_to_euclidean_fn, expanded.metadata, expanded.times)
