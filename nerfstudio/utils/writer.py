from __future__ import annotations
import enum
import os
from abc import abstractmethod
from pathlib import Path
from time import time
from typing import Any, Dict, List, Optional, Union
import torch
from torch import Tensor
from jaxtyping import Float
from torch.utils.tensorboard import SummaryWriter
from nerfstudio.configs import base_config as cfg
from nerfstudio.utils.decorators import check_main_thread, decorate_all
from nerfstudio.utils.printing import human_format
from nerfstudio.utils.rich_utils import CONSOLE

EVENT_WRITERS, EVENT_STORAGE, GLOBAL_BUFFER = [], [], {}


def to8b(x):
    return x.clamp(0,1).mul(255).to(torch.uint8)


class EventName(enum.Enum):
    ITER_TRAIN_TIME = 'Train Iter (time)'
    TOTAL_TRAIN_TIME = 'Train Total (time)'
    ETA = 'ETA (time)'
    TRAIN_RAYS_PER_SEC = 'Train Rays / Sec'
    TEST_RAYS_PER_SEC = 'Test Rays / Sec'
    VIS_RAYS_PER_SEC = 'Vis Rays / Sec'
    CURR_TEST_PSNR = 'Test PSNR'


class EventType(enum.Enum):
    IMAGE = 'write_image'
    SCALAR = 'write_scalar'
    DICT = 'write_scalar_dict'
    CONFIG = 'write_config'


def _store(name,event,step,kind):
    EVENT_STORAGE.append(dict(name=name,write_type=kind,event=event,step=step))


@check_main_thread
def put_image(name, image: Float[Tensor, 'H W C'], step: int):
    _store(name.value if isinstance(name,EventName) else name,image.detach().cpu(),step,EventType.IMAGE)


@check_main_thread
def put_scalar(name: str, scalar: Any, step: int):
    _store(name.value if isinstance(name,EventName) else name,scalar,step,EventType.SCALAR)


@check_main_thread
def put_dict(name: str, scalar_dict: Dict[str,Any], step: int):
    _store(name,scalar_dict,step,EventType.DICT)


@check_main_thread
def put_config(name: str, config_dict: Dict[str,Any], step: int):
    _store(name,config_dict,step,EventType.CONFIG)


@check_main_thread
def put_time(name: str, duration: float, step: int, avg_over_steps: bool=True, update_eta: bool=False):
    name = name.value if isinstance(name,EventName) else name
    if avg_over_steps:
        GLOBAL_BUFFER['step'] = step
        history = GLOBAL_BUFFER['events'].get(name,{'buffer':[]})['buffer']
        if len(history) >= GLOBAL_BUFFER['max_buffer_size']:
            history.pop(0)
        history.append(duration)
        duration = sum(history)/len(history)
        GLOBAL_BUFFER['events'][name] = dict(buffer=history,avg=duration)
    put_scalar(name,duration,step)
    if update_eta:
        remaining = (GLOBAL_BUFFER['max_iter']-step)*GLOBAL_BUFFER['events'][name]['avg']
        put_scalar(EventName.ETA,remaining,step)
        GLOBAL_BUFFER['events'][EventName.ETA.value] = _format_time(remaining)


@check_main_thread
def write_out_storage():
    for writer in EVENT_WRITERS:
        if EVENT_STORAGE and isinstance(writer,LocalWriter):
            writer.write_stats_log(EVENT_STORAGE[0]['step'])
        else:
            for event in EVENT_STORAGE:
                getattr(writer,event['write_type'].value)(event['name'],event['event'],event['step'])
    EVENT_STORAGE.clear()


def setup_local_writer(config: cfg.LoggingConfig, max_iter: int, banner_messages: Optional[List[str]]=None) -> None:
    if config.local_writer.enable:
        EVENT_WRITERS.append(config.local_writer.setup(banner_messages=banner_messages))
    else:
        CONSOLE.log('disabled local writer')
    GLOBAL_BUFFER.update(max_iter=max_iter,max_buffer_size=config.max_buffer_size,steps_per_log=config.steps_per_log,events={})


def is_initialized():
    return 'events' in GLOBAL_BUFFER


@check_main_thread
def setup_event_writer(is_wandb_enabled: bool, is_tensorboard_enabled: bool, is_comet_enabled: bool, log_dir: Path, experiment_name: str, project_name: str='nerfstudio-project') -> None:
    if is_comet_enabled:
        EVENT_WRITERS.append(CometWriter(log_dir,experiment_name,project_name))
    if is_wandb_enabled:
        EVENT_WRITERS.append(WandbWriter(log_dir,experiment_name,project_name))
    if is_tensorboard_enabled:
        EVENT_WRITERS.append(TensorboardWriter(log_dir))
    message = f'logging events to: {log_dir}' if any((is_wandb_enabled,is_tensorboard_enabled,is_comet_enabled)) else 'Disabled comet/tensorboard/wandb event writers'
    CONSOLE.print('[bold yellow]'+message)


class Writer:
    @abstractmethod
    def write_image(self, name: str, image: Float[Tensor,'H W C'], step: int) -> None:
        raise NotImplementedError

    @abstractmethod
    def write_scalar(self, name: str, scalar: Union[float,torch.Tensor], step: int) -> None:
        raise NotImplementedError

    @check_main_thread
    def write_scalar_dict(self, name: str, scalar_dict: Dict[str,Any], step: int) -> None:
        for key,value in scalar_dict.items():
            self.write_scalar(f'{name}/{key}',float(value),step)


class TimeWriter:
    def __init__(self, writer, name, step=None, write=True):
        self.writer,self.name,self.step,self.write = writer,name,step,write
        self.start,self.duration = 0.,0.

    def __enter__(self):
        self.start = time()
        return self

    def __exit__(self, *args):
        self.duration = time()-self.start
        if self.write and is_initialized():
            self.writer.put_time(name=self.name,duration=self.duration,step=GLOBAL_BUFFER['max_iter'] if self.step is None else self.step,avg_over_steps=self.step is not None,update_eta=self.name == EventName.ITER_TRAIN_TIME)


@decorate_all([check_main_thread])
class WandbWriter(Writer):
    def __init__(self, log_dir: Path, experiment_name: str, project_name: str='nerfstudio-project'):
        import wandb
        wandb.init(project=os.environ.get('WANDB_PROJECT',project_name),dir=os.environ.get('WANDB_DIR',str(log_dir)),name=os.environ.get('WANDB_NAME',experiment_name),reinit=True)

    def write_image(self, name: str, image: Float[Tensor,'H W C'], step: int) -> None:
        import wandb
        wandb.log({name:wandb.Image(image.permute(2,0,1))},step=step)

    def write_scalar(self, name: str, scalar: Union[float,torch.Tensor], step: int) -> None:
        import wandb
        wandb.log({name:scalar},step=step)

    def write_config(self, name: str, config_dict: Dict[str,Any], step: int):
        import wandb
        wandb.config.update(config_dict,allow_val_change=True)


@decorate_all([check_main_thread])
class TensorboardWriter(Writer):
    def __init__(self, log_dir: Path):
        self.tb_writer = SummaryWriter(log_dir=log_dir)

    def write_image(self, name: str, image: Float[Tensor,'H W C'], step: int) -> None:
        self.tb_writer.add_image(name,to8b(image),step,dataformats='HWC')

    def write_scalar(self, name: str, scalar: Union[float,torch.Tensor], step: int) -> None:
        self.tb_writer.add_scalar(name,scalar,step)

    def write_config(self, name: str, config_dict: Dict[str,Any], step: int):
        self.tb_writer.add_text('config',str(config_dict))


@decorate_all([check_main_thread])
class CometWriter(Writer):
    def __init__(self, log_dir: Path, experiment_name: str, project_name: str='nerfstudio-project'):
        import comet_ml
        self.experiment = comet_ml.Experiment(project_name=project_name)
        if experiment_name != 'unnamed':
            self.experiment.set_name(experiment_name)

    def write_image(self, name: str, image: Float[Tensor,'H W C'], step: int) -> None:
        self.experiment.log_image(image,name,step=step)

    def write_scalar(self, name: str, scalar: Union[float,torch.Tensor], step: int) -> None:
        self.experiment.log_metric(name,scalar,step)

    def write_config(self, name: str, config_dict: Dict[str,Any], step: int):
        self.experiment.log_parameters(config_dict,step=step)


def _cursorup(x: int):
    print('\r\x1b['+str(x)+'A',end='\x1b[1K\r')


def _format_time(seconds):
    milliseconds = seconds % 1 * 1000
    days,remainder = divmod(int(seconds),86400)
    hours,remainder = divmod(remainder,3600)
    minutes,whole = divmod(remainder,60)
    if days > 0:
        return f'{days} d, {hours} h, {minutes} m, {whole} s'
    if hours > 0:
        return f'{hours} h, {minutes} m, {whole} s'
    if minutes > 0:
        return f'{minutes} m, {whole} s'
    if whole > 0:
        return f'{whole} s, {milliseconds:0.3f} ms'
    return f'{milliseconds:0.3f} ms'


@decorate_all([check_main_thread])
class LocalWriter:
    def __init__(self, config: cfg.LocalWriterConfig, banner_messages: Optional[List[str]]=None):
        self.config = config
        self.stats_to_track = [entry.value for entry in config.stats_to_track]
        self.keys, self.past_mssgs = set(),['','']
        self.banner_len = 0 if banner_messages is None else len(banner_messages)+1
        if banner_messages:
            self.past_mssgs += ['-'*100] + banner_messages
        self.has_printed = False

    def write_stats_log(self, step: int) -> None:
        if step % GLOBAL_BUFFER['steps_per_log']:
            return
        if not self.has_printed and self.config.max_log_size:
            CONSOLE.log(f'Printing max of {self.config.max_log_size} lines. Set flag [yellow]--logging.local-writer.max-log-size=0[/yellow] to disable line wrapping.')
        events,new = self._consolidate_events()
        self._update_header(events,new)
        self._print_stats(events)

    def write_config(self, name: str, config_dict: Dict[str,Any], step: int):
        pass

    def _consolidate_events(self):
        events = {event['name']:event['event'] for event in EVENT_STORAGE}
        new = bool(events.keys()-self.keys)
        self.keys.update(events)
        return events,new

    def _update_header(self, latest_map, new_key):
        unlimited = not self.config.max_log_size and GLOBAL_BUFFER['step'] <= GLOBAL_BUFFER['steps_per_log']
        limited = self.config.max_log_size and (len(self.past_mssgs)-self.banner_len <= 2 or new_key)
        if unlimited or limited:
            header = f"{'Step (% Done)':<20}" + ''.join(f'{key:<20} ' for key in latest_map if key in self.stats_to_track)
            self.past_mssgs[:2] = [header,'-'*len(header)]
            if unlimited or not self.has_printed:
                print(header)
                print('-'*len(header))

    def _print_stats(self, latest_map, padding=' '):
        step = GLOBAL_BUFFER['step']
        progress = f"{step} ({100*step/GLOBAL_BUFFER['max_iter']:.02f}%)"
        line = f'{progress:<20}'
        for key,value in latest_map.items():
            if key in self.stats_to_track:
                text = _format_time(value) if '(time)' in key else human_format(value) if 'Rays' in key else f'{value:0.4f}'
                line += f'{text:<20} '
        if not self.config.max_log_size:
            print(line)
            return
        cursor = len(self.past_mssgs) if self.has_printed else len(self.past_mssgs)-self.banner_len
        self.has_printed = True
        if len(self.past_mssgs)-2-self.banner_len >= self.config.max_log_size:
            self.past_mssgs.pop(2)
        self.past_mssgs.insert(len(self.past_mssgs)-self.banner_len,line)
        _cursorup(cursor)
        width = max(map(len,self.past_mssgs))
        for index,message in enumerate(self.past_mssgs):
            style = '\x1b[30;42m' if self.banner_len and index >= len(self.past_mssgs)-self.banner_len+1 else ''
            print(f'{style}{message:{padding}<{width}} \x1b[0m')
