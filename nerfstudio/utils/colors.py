from typing import Union
import torch
from torch import Tensor
from jaxtyping import Float

WHITE, BLACK = torch.ones(3), torch.zeros(3)
RED, GREEN, BLUE = torch.eye(3).unbind(0)
COLORS_DICT = dict(zip(('white', 'black', 'red', 'green', 'blue'), (WHITE, BLACK, RED, GREEN, BLUE)))


def get_color(color: Union[str, list]) -> Float[Tensor, '3']:
    if isinstance(color, list):
        if len(color) == 3:
            return torch.tensor(color)
        raise ValueError(f'Color should be 3 values (RGB) instead got {color}')
    if isinstance(color, str):
        name = color.lower()
        if name in COLORS_DICT:
            return COLORS_DICT[name]
        raise ValueError(f'{name} is not a valid preset color')
    raise ValueError(f'Color should be an RGB list or string, instead got {type(color)}')
