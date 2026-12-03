from abc import abstractmethod
from enum import Enum
from typing import Any, Dict, Tuple
import torch
from torch import Tensor, nn
from jaxtyping import Float
from nerfstudio.field_components.encodings import Encoding, NeRFEncoding
from nerfstudio.field_components.mlp import MLP


class TemporalDistortion(nn.Module):
    @abstractmethod
    def forward(self, positions: Float[Tensor, '*bs 3'], times: Float[Tensor, '*bs 1']) -> Float[Tensor, '*bs 3']:
        pass


class TemporalDistortionKind(Enum):
    DNERF = 'dnerf'

    def to_temporal_distortion(self, config: Dict[str, Any]) -> TemporalDistortion:
        if self is TemporalDistortionKind.DNERF:
            return DNeRFDistortion(**config)
        raise NotImplementedError(f'Unknown temporal distortion kind {self}')


class DNeRFDistortion(TemporalDistortion):
    def __init__(self, position_encoding: Encoding = NeRFEncoding(3, 10, 0., 8., True),
                 temporal_encoding: Encoding = NeRFEncoding(1, 10, 0., 8., True), mlp_num_layers: int = 4,
                 mlp_layer_width: int = 256, skip_connections: Tuple[int] = (4,)) -> None:
        super().__init__()
        self.position_encoding, self.temporal_encoding = position_encoding, temporal_encoding
        self.mlp_deform = MLP(position_encoding.get_out_dim() + temporal_encoding.get_out_dim(),
                             mlp_num_layers, mlp_layer_width, 3, skip_connections)

    def forward(self, positions: Float[Tensor, '*bs 3'], times: Float[Tensor, '*bs 1']) -> Float[Tensor, '*bs 3']:
        return self.mlp_deform(torch.cat((self.position_encoding(positions), self.temporal_encoding(times)), -1))
