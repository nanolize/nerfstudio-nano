import contextlib
from abc import abstractmethod
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple, Type
import torch
from torch import Tensor, nn
from jaxtyping import Float, Shaped
from nerfstudio.cameras.rays import Frustums, RaySamples
from nerfstudio.configs.base_config import InstantiateConfig
from nerfstudio.field_components.field_heads import FieldHeadNames


@dataclass
class FieldConfig(InstantiateConfig):
    _target: Type = field(default_factory=lambda: Field)


class Field(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self._sample_locations = self._density_before_activation = None

    def density_fn(self, positions: Shaped[Tensor, '*bs 3'], times: Optional[Shaped[Tensor, '*bs 1']] = None) -> Shaped[Tensor, '*bs 1']:
        zeros = torch.zeros_like(positions[..., :1])
        samples = RaySamples(frustums=Frustums(origins=positions, directions=torch.ones_like(positions),
                            starts=zeros, ends=torch.zeros_like(zeros), pixel_area=torch.ones_like(zeros)))
        return self.get_density(samples)[0]

    @abstractmethod
    def get_density(self, ray_samples: RaySamples) -> Tuple[Shaped[Tensor, '*batch 1'], Float[Tensor, '*batch num_features']]:
        pass

    def get_normals(self) -> Float[Tensor, '*batch 3']:
        locations, value = self._sample_locations, self._density_before_activation
        assert locations is not None, 'Sample locations must be set before calling get_normals.'
        assert value is not None, 'Density must be set before calling get_normals.'
        assert locations.shape[:-1] == value.shape[:-1], 'Sample locations and density must have the same shape besides the last dimension.'
        gradient, = torch.autograd.grad(value, locations, torch.ones_like(value), retain_graph=True)
        return torch.nn.functional.normalize(gradient, dim=-1).neg()

    @abstractmethod
    def get_outputs(self, ray_samples: RaySamples, density_embedding: Optional[Tensor] = None) -> Dict[FieldHeadNames, Tensor]:
        pass

    def forward(self, ray_samples: RaySamples, compute_normals: bool = False) -> Dict[FieldHeadNames, Tensor]:
        with torch.enable_grad() if compute_normals else contextlib.nullcontext():
            density, features = self.get_density(ray_samples)
        result = self.get_outputs(ray_samples, density_embedding=features)
        result[FieldHeadNames.DENSITY] = density
        if compute_normals:
            with torch.enable_grad():
                result[FieldHeadNames.NORMALS] = self.get_normals()
        return result


def get_normalized_directions(directions: Float[Tensor, '*bs 3']) -> Float[Tensor, '*bs 3']:
    return directions.add(1).mul(.5)


def normalized_field_positions(field, samples):
    from nerfstudio.data.scene_box import SceneBox
    points = samples.frustums.get_positions()
    points = (field.spatial_distortion(points) + 2) / 4 if field.spatial_distortion is not None else SceneBox.get_normalized_positions(points, field.aabb)
    inside = ((points > 0) & (points < 1)).all(-1, keepdim=True)
    return points * inside, inside


def appearance_features(field, indices, directions, width):
    if field.training:
        return field.embedding_appearance(indices)
    shape = (*directions.shape[:-1], width)
    if field.use_average_appearance_embedding:
        return torch.ones(shape, device=directions.device) * field.embedding_appearance.mean(0)
    return torch.zeros(shape, device=directions.device)
