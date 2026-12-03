import math
import torch
from torch import Tensor
from jaxtyping import Float

MAX_SH_DEGREE = 4


def num_sh_bases(degree: int) -> int:
    assert degree <= MAX_SH_DEGREE, f"We don't support degree greater than {MAX_SH_DEGREE}."
    return (1 + degree) ** 2


def components_from_spherical_harmonics(degree: int, directions: Float[Tensor, '*batch 3']) -> Float[Tensor, '*batch components']:
    count = num_sh_bases(degree)
    assert 0 <= degree <= MAX_SH_DEGREE, f'SH degree must be in [0, {MAX_SH_DEGREE}], got {degree}'
    assert directions.shape[-1] == 3, f'Direction input should have three dimensions. Got {directions.shape[-1]}'
    x, y, z = directions.unbind(-1)
    result = torch.empty((*directions.shape[:-1], count), device=directions.device)
    real, imag = torch.ones_like(x), torch.zeros_like(x)
    diagonal = 1
    for m in range(degree + 1):
        if m:
            real, imag = x * real - y * imag, y * real + x * imag
            diagonal *= 2*m-1
        previous, current = torch.zeros_like(z), torch.ones_like(z) * diagonal
        for l in range(m, degree + 1):
            if l > m:
                previous, current = current, ((2*l-1)*z*current - (l+m-1)*previous)/(l-m)
            normalization = math.sqrt((2*l+1) * math.factorial(l-m) / (4*math.pi*math.factorial(l+m)))
            if m:
                normalization *= math.sqrt(2)
                result[..., l*(l+1)-m] = normalization * current * imag
            result[..., l*(l+1)+m] = normalization * current * real
    return result


def RGB2SH(rgb):
    return (rgb - .5) * math.sqrt(4 * math.pi)


def SH2RGB(sh):
    return sh / math.sqrt(4 * math.pi) + .5
