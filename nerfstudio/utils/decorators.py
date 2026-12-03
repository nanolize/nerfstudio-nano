from typing import Callable, List
from nerfstudio.utils import comms


def decorate_all(decorators: List[Callable]) -> Callable:
    def decorate(cls):
        for name in list(vars(cls)):
            member = getattr(cls,name)
            if callable(member) and name != '__init__':
                for decorator in decorators:
                    member = decorator(member)
                setattr(cls,name,member)
        return cls
    return decorate


def _conditional(predicate, func):
    def wrapper(*args, **kwargs):
        if predicate(*args):
            return func(*args,**kwargs)
        return None
    return wrapper


def check_profiler_enabled(func: Callable) -> Callable:
    return _conditional(lambda self,*args: self.config.profiler != 'none',func)


def check_viewer_enabled(func: Callable) -> Callable:
    return _conditional(lambda self,*args: (self.config.is_viewer_enabled() or self.config.is_viewer_legacy_enabled()) and comms.is_main_process(),func)


def check_eval_enabled(func: Callable) -> Callable:
    return _conditional(lambda self,*args: self.config.is_wandb_enabled() or self.config.is_tensorboard_enabled() or self.config.is_comet_enabled(),func)


def check_main_thread(func: Callable) -> Callable:
    return _conditional(lambda *args: comms.is_main_process(),func)
