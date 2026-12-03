import dataclasses
import math
from copy import deepcopy
from typing import Dict, NoReturn, Tuple, TypeVar, Union
import torch

TensorDataclassT = TypeVar('TensorDataclassT', bound='TensorDataclass')


class TensorDataclass:
    _field_custom_dimensions: Dict[str, int] = {}

    def _values(self):
        return {f.name: getattr(self, f.name) for f in dataclasses.fields(self)}

    def _walk(self, values, tensor, nested, other):
        result = {}
        for key, value in values.items():
            if isinstance(value, torch.Tensor):
                result[key] = tensor(value, self._field_custom_dimensions.get(key, 1))
            elif isinstance(value, TensorDataclass):
                result[key] = nested(value)
            elif isinstance(value, dict):
                result[key] = self._walk(value, tensor, nested, other)
            else:
                result[key] = other(value)
        return result

    def __post_init__(self) -> None:
        if not dataclasses.is_dataclass(self):
            raise TypeError('TensorDataclass must be a dataclass')
        for key, n in self._field_custom_dimensions.items():
            assert isinstance(n, int) and n > 1, f'Custom dimensions must be an integer greater than 1, since 1 is the default, received {key}: {n}'
        shapes = []
        self._walk(self._values(), lambda t, n: shapes.append(t.shape[:-n]), lambda t: shapes.append(t.shape), lambda v: v)
        if not shapes:
            raise ValueError('TensorDataclass must have at least one tensor')
        shape = torch.broadcast_shapes(*shapes)
        fields = self._walk(self._values(), lambda t, n: t.broadcast_to((*shape, *t.shape[-n:])), lambda t: t.broadcast_to(shape), lambda v: v)
        for key, value in fields.items():
            object.__setattr__(self, key, value)
        object.__setattr__(self, '_shape', shape)

    def _transform(self, tensor, nested):
        return dataclasses.replace(self, **self._walk(self._values(), tensor, nested, deepcopy))

    def __getitem__(self: TensorDataclassT, indices) -> TensorDataclassT:
        if isinstance(indices, torch.Tensor):
            return self._transform(lambda t, n: t[indices], lambda t: t[indices])
        if isinstance(indices, (int, slice, type(Ellipsis))):
            indices = (indices,)
        assert isinstance(indices, tuple)
        return self._transform(lambda t, n: t[indices + (slice(None),) * n], lambda t: t[indices])

    def __setitem__(self, indices, value) -> NoReturn:
        raise RuntimeError('Index assignment is not supported for TensorDataclass')

    def __len__(self) -> int:
        if not self.shape:
            raise TypeError('len() of a 0-d tensor')
        return self.shape[0]

    def __bool__(self) -> bool:
        if not len(self):
            raise ValueError(f'The truth value of {self.__class__.__name__} when `len(x) == 0` is ambiguous. Use `len(x)` or `x is not None`.')
        return True

    @property
    def shape(self) -> Tuple[int, ...]:
        return self._shape

    @property
    def size(self) -> int:
        return math.prod(self.shape)

    @property
    def ndim(self) -> int:
        return len(self.shape)

    def reshape(self: TensorDataclassT, shape: Tuple[int, ...]) -> TensorDataclassT:
        shape = (shape,) if isinstance(shape, int) else tuple(shape)
        return self._transform(lambda t, n: t.reshape((*shape, *t.shape[-n:])), lambda t: t.reshape(shape))

    def flatten(self: TensorDataclassT) -> TensorDataclassT:
        return self.reshape((-1,))

    def broadcast_to(self: TensorDataclassT, shape: Union[torch.Size, Tuple[int, ...]]) -> TensorDataclassT:
        return self._transform(lambda t, n: t.broadcast_to((*shape, *t.shape[-n:])), lambda t: t.broadcast_to(shape))

    def to(self: TensorDataclassT, device) -> TensorDataclassT:
        return self._transform(lambda t, n: t.to(device), lambda t: t.to(device))

    def pin_memory(self: TensorDataclassT) -> TensorDataclassT:
        return self._transform(lambda t, n: t.pin_memory(), lambda t: t.pin_memory())

    def _apply_fn_to_fields(self, fn, dataclass_fn=None, custom_tensor_dims_fn=None):
        def walk(values):
            out = {}
            for k, v in values.items():
                if isinstance(v, dict):
                    out[k] = walk(v)
                elif isinstance(v, TensorDataclass):
                    out[k] = (dataclass_fn or fn)(v)
                elif isinstance(v, torch.Tensor):
                    out[k] = custom_tensor_dims_fn(k, v) if custom_tensor_dims_fn and k in self._field_custom_dimensions else fn(v)
                else:
                    out[k] = deepcopy(v)
            return out
        return dataclasses.replace(self, **walk(self._values()))
