from __future__ import annotations
import functools
import os
import time
from collections import deque
from contextlib import ContextDecorator, contextmanager
from pathlib import Path
from typing import Any, Callable, ContextManager, Dict, List, Optional, Tuple, TypeVar, Union, overload
from torch.profiler import ProfilerActivity, profile, record_function
from nerfstudio.configs import base_config as cfg
from nerfstudio.utils import comms
from nerfstudio.utils.decorators import check_main_thread, check_profiler_enabled, decorate_all
from nerfstudio.utils.rich_utils import CONSOLE

PROFILER = []
PYTORCH_PROFILER = None
CallableT = TypeVar('CallableT', bound=Callable)


def time_function(name_or_func: Union[CallableT,str]) -> Union[CallableT,ContextManager[Any]]:
    return _TimeFunction(name_or_func)


class _TimeFunction(ContextDecorator):
    def __new__(cls, func: Union[str,Callable]):
        if not isinstance(func,str) and not callable(func):
            raise ValueError(f'Argument func of type {type(func)} is not a string or a callable.')
        instance = super().__new__(cls)
        if callable(func):
            instance.__init__(func.__qualname__)
            return instance(func)
        return instance

    def __init__(self, name: Union[str,Callable]):
        self.name, self.start = name,None
        self._profiler_contexts = deque()
        self._function_call_args = None

    def __enter__(self):
        self.start = time.time()
        if PYTORCH_PROFILER is not None:
            args,kwargs = self._function_call_args or ((),{})
            contexts = [PYTORCH_PROFILER.record_function(self.name,*args,**kwargs)]
            if self._function_call_args is None:
                contexts.append(record_function(self.name))
            for ctx in contexts:
                ctx.__enter__()
                self._profiler_contexts.append(ctx)

    def __exit__(self, *args, **kwargs):
        for _ in range(len(self._profiler_contexts)):
            self._profiler_contexts.pop().__exit__(*args,**kwargs)
        if PROFILER:
            PROFILER[0].update_time(self.name,self.start,time.time())

    def __call__(self, func: Callable):
        @functools.wraps(func)
        def timed(*args, **kwargs):
            self._function_call_args = args,kwargs
            with self:
                result = func(*args,**kwargs)
            self._function_call_args = None
            return result
        return timed


def flush_profiler(config: cfg.LoggingConfig):
    if PROFILER and config.profiler != 'none':
        PROFILER[0].print_profile()


def setup_profiler(config: cfg.LoggingConfig, log_dir: Path):
    global PYTORCH_PROFILER
    if comms.is_main_process():
        PROFILER.append(Profiler(config))
        if config.profiler == 'pytorch':
            PYTORCH_PROFILER = PytorchProfiler(log_dir)


class PytorchProfiler:
    def __init__(self, output_path: Path, trace_steps: Optional[List[int]]=None):
        self.output_path = output_path / 'profiler_traces'
        self.trace_steps = [12,17] if trace_steps is None else trace_steps

    @contextmanager
    def record_function(self, function: str, *args, **_kwargs):
        if function.endswith(('train_iteration','eval_iteration')):
            step = args[1]
            assert isinstance(step,int)
            assert len(args) == 2
            if step in self.trace_steps:
                stage = function.rsplit('.',1)[-1].split('_')[0]
                blocking = self.trace_steps.index(step) % 2 == 0
                previous = os.environ.get('CUDA_LAUNCH_BLOCKING','')
                if blocking:
                    os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
                with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA],record_shapes=True,with_stack=True,profile_memory=True) as session:
                    yield None
                if blocking:
                    os.environ['CUDA_LAUNCH_BLOCKING'] = previous
                self.output_path.mkdir(parents=True,exist_ok=True)
                suffix = '_blocking' if blocking else ''
                session.export_chrome_trace(str(self.output_path / f'trace_{stage}_{step}{suffix}.json'))
                return
        yield None


@decorate_all([check_profiler_enabled,check_main_thread])
class Profiler:
    def __init__(self, config: cfg.LoggingConfig):
        self.config, self.profiler_dict = config,{}

    def update_time(self, func_name: str, start_time: float, end_time: float):
        old = self.profiler_dict.get(func_name,{'val':0,'step':0})
        count = old['step'] + 1
        average = (old['val']*old['step'] + end_time-start_time)/count
        self.profiler_dict[func_name] = dict(val=average,step=count)

    def print_profile(self):
        CONSOLE.print('Printing profiling stats, from longest to shortest duration in seconds')
        for name,entry in sorted(self.profiler_dict.items(),key=lambda pair: -pair[1]['val']):
            duration = f"{entry['val']:0.4f}"
            CONSOLE.print(f'{name:<20}: {duration:<20}')
