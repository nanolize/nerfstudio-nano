from dataclasses import dataclass
from typing import Tuple, Union
import torch
from torch import Tensor
from jaxtyping import Float
import viser.transforms as vtf


@dataclass
class SceneBox:
    aabb: Float[Tensor, '2 3']

    def within(self, pts: Float[Tensor, 'n 3']):
        return ((pts - self.aabb[0] > 0) & (self.aabb[1] - pts > 0)).all(-1)

    def get_diagonal_length(self):
        return ((self.aabb.diff(dim=0) ** 2).sum() + 1e-20).sqrt()

    def get_center(self):
        return self.aabb.sum(dim=0) / 2

    def get_centered_and_scaled_scene_box(self, scale_factor: Union[float, Tensor] = 1.0):
        return SceneBox(scale_factor * (self.aabb - self.get_center()))

    @staticmethod
    def get_normalized_positions(positions: Float[Tensor, '*batch 3'], aabb: Float[Tensor, '2 3']):
        return (positions - aabb[0]).div(aabb[1] - aabb[0])

    @staticmethod
    def from_camera_poses(poses: Float[Tensor, '*batch 3 4'], scale_factor: float) -> 'SceneBox':
        translations = poses[..., :3, 3]
        return SceneBox(torch.stack((translations.amin(0), translations.amax(0))) * scale_factor)


@dataclass
class OrientedBox:
    R: Float[Tensor, '3 3']
    T: Float[Tensor, '3']
    S: Float[Tensor, '3']

    def within(self, pts: Float[Tensor, 'n 3']):
        local = (pts - self.T.to(pts)) @ torch.linalg.inv(self.R.to(pts)).T
        return ((local > -self.S.to(pts) / 2) & (local < self.S.to(pts) / 2)).all(-1)

    @staticmethod
    def from_params(pos: Tuple[float, float, float], rpy: Tuple[float, float, float], scale: Tuple[float, float, float]):
        return OrientedBox(torch.as_tensor(vtf.SO3.from_rpy_radians(*rpy).as_matrix()), torch.tensor(pos), torch.tensor(scale))
