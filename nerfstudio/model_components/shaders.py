from typing import Optional
from torch import Tensor, nn
from jaxtyping import Float


class LambertianShader(nn.Module):
    @classmethod
    def forward(cls, rgb: Float[Tensor, '*bs 3'], normals: Float[Tensor, '*bs 3'], light_direction: Float[Tensor, '*bs 3'], shading_weight: float = 1., detach_normals=True):
        cosine = ((normals.detach() if detach_normals else normals) @ light_direction).clamp_min(0)
        intensity = (1 - shading_weight + shading_weight * cosine).unsqueeze(-1)
        return intensity.repeat(1, 3), intensity * rgb


class NormalsShader(nn.Module):
    @classmethod
    def forward(cls, normals: Float[Tensor, '*bs 3'], weights: Optional[Float[Tensor, '*bs 1']] = None):
        mapped = normals.mul(.5).add(.5)
        return mapped if weights is None else mapped * weights
