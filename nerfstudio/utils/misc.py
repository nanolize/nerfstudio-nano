import inspect
import platform
import typing
import warnings
from typing import Any, Callable, Dict, List, Optional, TypeVar, Union
import torch
T = TypeVar('T')
TKey = TypeVar('TKey')


def get_dict_to_torch(stuff: T, device: Union[torch.device, str]='cpu', exclude: Optional[List[str]]=None) -> T:
    if isinstance(stuff, torch.Tensor):
        return stuff.to(device)
    if isinstance(stuff, dict):
        for key in stuff:
            if not exclude or key not in exclude:
                stuff[key] = get_dict_to_torch(stuff[key], device)
    return stuff


def get_dict_to_cpu(stuff: T) -> T:
    if isinstance(stuff, torch.Tensor):
        return stuff.detach().cpu()
    if isinstance(stuff, dict):
        stuff.update({key: get_dict_to_cpu(value) for key, value in stuff.items()})
    return stuff


def get_masked_dict(d, mask):
    return {key: value[mask] for key, value in d.items()}


class IterableWrapper:
    def __init__(self, new_iter: Callable, new_next: Callable, length: int=-1):
        self.new_iter, self.new_next, self.length = new_iter, new_next, length

    def __iter__(self):
        self.new_iter()
        self.i = 0
        return self

    def __next__(self):
        if self.length != -1 and self.i >= self.length:
            raise StopIteration
        self.i += 1
        return self.new_next()


def scale_dict(dictionary: Dict[Any, Any], coefficients: Dict[str, float]) -> Dict[Any, Any]:
    for key in dictionary.keys() & coefficients.keys():
        dictionary[key] *= coefficients[key]
    return dictionary


def step_check(step, step_size, run_at_zero=False) -> bool:
    return bool(step_size and (step or run_at_zero) and step % step_size == 0)


def update_avg(prev_avg: float, new_val: float, step: int) -> float:
    return prev_avg + (new_val-prev_avg)/(step+1)


def strtobool(val) -> bool:
    return val.lower() in {'yes', 'y', 'true', 't', 'on', '1'}


def torch_compile(*args, **kwargs) -> Any:
    if not hasattr(torch, 'compile'):
        warnings.warn('PyTorch 1.x will no longer be supported by Nerstudio. Please upgrade to PyTorch 2.x.', DeprecationWarning)
        return args[0] if args and isinstance(args[0], torch.nn.Module) else torch.jit.script
    if platform.system() == 'Windows':
        warnings.warn('Windows does not yet support torch.compile and the performance will be affected.', RuntimeWarning)
        return args[0] if args and isinstance(args[0], torch.nn.Module) else lambda x: x
    return torch.compile(*args, **kwargs)


def get_orig_class(obj, default=None):
    try:
        return object.__getattribute__(obj, '__orig_class__')
    except AttributeError:
        cls = type(obj)
        generic = isinstance(cls, typing.GenericMeta) if hasattr(typing, 'GenericMeta') else issubclass(cls, typing.Generic)
        if generic:
            frame = inspect.currentframe().f_back.f_back
            try:
                while frame is not None:
                    local = frame.f_locals.get('self')
                    if getattr(local, '__origin__', None) is cls:
                        return local
                    frame = frame.f_back
            finally:
                del frame
        return default
