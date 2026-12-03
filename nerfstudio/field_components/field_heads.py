from enum import Enum
from typing import Callable, Optional, Union
from jaxtyping import Float, Shaped
from torch import Tensor, nn
from torch.nn.functional import normalize
from nerfstudio.field_components.base_field_component import FieldComponent


class FieldHeadNames(Enum):
    RGB = 'rgb'
    SH = 'sh'
    DENSITY = 'density'
    NORMALS = 'normals'
    PRED_NORMALS = 'pred_normals'
    UNCERTAINTY = 'uncertainty'
    BACKGROUND_RGB = 'background_rgb'
    TRANSIENT_RGB = 'transient_rgb'
    TRANSIENT_DENSITY = 'transient_density'
    SEMANTICS = 'semantics'
    SDF = 'sdf'
    ALPHA = 'alpha'
    GRADIENT = 'gradient'


class FieldHead(FieldComponent):
    def __init__(self, out_dim: int, field_head_name: FieldHeadNames, in_dim: Optional[int] = None,
                 activation: Optional[Union[nn.Module, Callable]] = None) -> None:
        super().__init__(in_dim, out_dim)
        self.field_head_name, self.activation = field_head_name, activation
        self.net = None
        if in_dim is not None:
            self.set_in_dim(in_dim)

    def set_in_dim(self, in_dim: int) -> None:
        self.in_dim = in_dim
        self._construct_net()

    def _construct_net(self):
        self.net = nn.Linear(in_features=self.in_dim, out_features=self.out_dim)

    def forward(self, in_tensor: Shaped[Tensor, '*bs in_dim']) -> Shaped[Tensor, '*bs out_dim']:
        if self.net is None:
            raise SystemError('in_dim not set. Must be provided to constructor, or set_in_dim() should be called.')
        value = self.net(in_tensor)
        return value if self.activation is None else self.activation(value)


class DensityFieldHead(FieldHead):
    def __init__(self, in_dim: Optional[int] = None, activation: Optional[nn.Module] = nn.Softplus()) -> None:
        super().__init__(1, FieldHeadNames.DENSITY, in_dim, activation)


class RGBFieldHead(FieldHead):
    def __init__(self, in_dim: Optional[int] = None, activation: Optional[nn.Module] = nn.Sigmoid()) -> None:
        super().__init__(3, FieldHeadNames.RGB, in_dim, activation)


class SHFieldHead(FieldHead):
    def __init__(self, in_dim: Optional[int] = None, levels: int = 3, channels: int = 3,
                 activation: Optional[nn.Module] = None) -> None:
        super().__init__(channels * levels * levels, FieldHeadNames.SH, in_dim, activation)


class UncertaintyFieldHead(FieldHead):
    def __init__(self, in_dim: Optional[int] = None, activation: Optional[nn.Module] = nn.Softplus()) -> None:
        super().__init__(1, FieldHeadNames.UNCERTAINTY, in_dim, activation)


class TransientRGBFieldHead(FieldHead):
    def __init__(self, in_dim: Optional[int] = None, activation: Optional[nn.Module] = nn.Sigmoid()) -> None:
        super().__init__(3, FieldHeadNames.TRANSIENT_RGB, in_dim, activation)


class TransientDensityFieldHead(FieldHead):
    def __init__(self, in_dim: Optional[int] = None, activation: Optional[nn.Module] = nn.Softplus()) -> None:
        super().__init__(1, FieldHeadNames.TRANSIENT_DENSITY, in_dim, activation)


class SemanticFieldHead(FieldHead):
    def __init__(self, num_classes: int, in_dim: Optional[int] = None) -> None:
        super().__init__(num_classes, FieldHeadNames.SEMANTICS, in_dim)


class PredNormalsFieldHead(FieldHead):
    def __init__(self, in_dim: Optional[int] = None, activation: Optional[nn.Module] = nn.Tanh()) -> None:
        super().__init__(3, FieldHeadNames.PRED_NORMALS, in_dim, activation)

    def forward(self, in_tensor: Float[Tensor, '*bs in_dim']) -> Float[Tensor, '*bs out_dim']:
        return normalize(super().forward(in_tensor), dim=-1)
