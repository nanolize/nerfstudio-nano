import collections.abc
import re
from typing import Any, Callable, Dict, Union
import numpy as np
import torch
from nerfstudio.cameras.cameras import Cameras

NERFSTUDIO_COLLATE_ERR_MSG_FORMAT = 'default_collate: batch must contain tensors, numpy arrays, numbers, dicts, lists or anything in {}; found {}'
np_str_obj_array_pattern = re.compile(r'[SaUO]')


def nerfstudio_collate(batch: Any, extra_mappings: Union[Dict[type, Callable], None] = None) -> Any:
    first = batch[0]
    kind = type(first)
    def recurse(items):
        return nerfstudio_collate(items, extra_mappings)
    if isinstance(first, Cameras):
        assert all(isinstance(c, Cameras) for c in batch)
        assert all((c.distortion_params is None) == (first.distortion_params is None) for c in batch), 'All cameras must have distortion parameters or none of them should have distortion parameters.            Generalized batching will be supported in the future.'
        assert all((c.times is None) == (first.times is None) for c in batch), 'All cameras must have times present or absent.'
        keys = None if first.metadata is None else first.metadata.keys()
        assert all((None if c.metadata is None else c.metadata.keys()) == keys for c in batch), 'All cameras must have the same metadata keys.'
        join = torch.stack if first.shape == () else torch.cat
        args = {k: join([getattr(c, k) for c in batch], dim=0) for k in ('camera_to_worlds', 'fx', 'fy', 'cx', 'cy', 'height', 'width', 'camera_type')}
        args['distortion_params'] = None if first.distortion_params is None else join([c.distortion_params for c in batch], 0)
        args['times'] = None if first.times is None else torch.stack([c.times for c in batch])
        args['metadata'] = None if keys is None else {k: join([c.metadata[k] for c in batch], 0) for k in keys}
        return Cameras(**args)
    if isinstance(first, torch.Tensor):
        return torch.utils.data.default_collate(batch)
    if isinstance(first, np.ndarray):
        if np_str_obj_array_pattern.search(first.dtype.str):
            raise TypeError(NERFSTUDIO_COLLATE_ERR_MSG_FORMAT.format(first.dtype))
        return recurse([torch.as_tensor(v) for v in batch])
    if isinstance(first, np.generic) and first.shape == () and kind.__name__ not in ('str_', 'string_'):
        return torch.as_tensor(batch)
    if isinstance(first, (float, int)):
        return torch.tensor(batch, dtype=torch.float64 if isinstance(first, float) else None)
    if isinstance(first, (str, bytes)):
        return batch
    if isinstance(first, collections.abc.Mapping):
        mapped = {k: recurse([b[k] for b in batch]) for k in first}
        try:
            return kind(mapped)
        except TypeError:
            return mapped
    if isinstance(first, tuple) and hasattr(first, '_fields'):
        return kind(*(recurse(items) for items in zip(*batch)))
    if isinstance(first, collections.abc.Sequence):
        if any(len(item) != len(first) for item in batch):
            raise RuntimeError('each element in list of batch should be of equal size')
        values = [recurse(items) for items in zip(*batch)]
        if isinstance(first, tuple):
            return values
        try:
            return kind(values)
        except TypeError:
            return values
    for cls, handler in (extra_mappings or {}).items():
        if isinstance(first, cls):
            return handler(batch)
    raise TypeError(NERFSTUDIO_COLLATE_ERR_MSG_FORMAT.format(kind))
