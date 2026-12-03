from abc import abstractmethod
from typing import Optional
from jaxtyping import Shaped
from torch import Tensor, nn


class FieldComponent(nn.Module):
    def __init__(self, in_dim: Optional[int] = None, out_dim: Optional[int] = None) -> None:
        super().__init__()
        self.in_dim, self.out_dim = in_dim, out_dim

    def build_nn_modules(self) -> None:
        pass

    def set_in_dim(self, in_dim: int) -> None:
        if in_dim > 0:
            self.in_dim = in_dim
        else:
            raise ValueError('Input dimension should be greater than zero')

    def get_out_dim(self) -> int:
        if self.out_dim is not None:
            return self.out_dim
        raise ValueError('Output dimension has not been set')

    @abstractmethod
    def forward(self, in_tensor: Shaped[Tensor, '*bs input_dim']) -> Shaped[Tensor, '*bs output_dim']:
        raise NotImplementedError
