from abc import abstractmethod
from typing import Optional, Union
import torch
from torch import Tensor, nn
from functorch import vmap, jacrev
from jaxtyping import Float
from nerfstudio.utils.math import Gaussians


class SpatialDistortion(nn.Module):
    @abstractmethod
    def forward(self, positions: Union[Float[Tensor, '*bs 3'], Gaussians]) -> Union[Float[Tensor, '*bs 3'], Gaussians]:
        pass


class SceneContraction(SpatialDistortion):
    def __init__(self, order: Optional[Union[float, int]] = None) -> None:
        super().__init__()
        self.order = order

    def forward(self, positions):
        def outside(x):
            radius = torch.linalg.vector_norm(x, ord=2 if self.order is None else self.order, dim=-1, keepdim=True)
            return x * ((2 - radius.reciprocal()) / radius)

        def means(x):
            radius = torch.linalg.vector_norm(x, ord=2 if self.order is None else self.order, dim=-1, keepdim=True)
            return torch.where(radius < 1, x, outside(x))

        if not isinstance(positions, Gaussians):
            return means(positions)
        original = positions.mean
        jacobian = vmap(jacrev(outside))(original.reshape(-1, original.shape[-1])).reshape(*original.shape, original.shape[-1])
        mask = original.norm(dim=-1) >= 1
        covariance = positions.cov.clone()
        j = jacobian[mask]
        covariance[mask] = j @ covariance[mask] @ j.transpose(-1, -2)
        return Gaussians(mean=means(original.clone()), cov=covariance)
