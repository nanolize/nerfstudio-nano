"""Train a radiance field with nerfstudio.
For real captures, we recommend using the [bright_yellow]nerfacto[/bright_yellow] model.

Nerfstudio allows for customizing your training and eval configs from the CLI in a powerful way, but there are some
things to understand.

The most demonstrative and helpful example of the CLI structure is the difference in output between the following
commands:

    ns-train -h
    ns-train nerfacto -h nerfstudio-data
    ns-train nerfacto nerfstudio-data -h

In each of these examples, the -h applies to the previous subcommand (ns-train, nerfacto, and nerfstudio-data).

In the first example, we get the help menu for the ns-train script.
In the second example, we get the help menu for the nerfacto model.
In the third example, we get the help menu for the nerfstudio-data dataparser.

With our scripts, your arguments will apply to the preceding subcommand in your command, and thus where you put your
arguments matters! Any optional arguments you discover from running

    ns-train nerfacto -h nerfstudio-data

need to come directly after the nerfacto subcommand, since these optional arguments only belong to the nerfacto
subcommand:

    ns-train nerfacto {nerfacto optional args} nerfstudio-data
"""
from __future__ import annotations
import random
import socket
import traceback
from datetime import timedelta
from typing import Any, Callable, Literal, Optional
import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import tyro
import yaml
from nerfstudio.configs.config_utils import convert_markup_to_ansi
from nerfstudio.configs.method_configs import AnnotatedBaseConfigUnion
from nerfstudio.engine.trainer import TrainerConfig
from nerfstudio.utils import comms, profiler
from nerfstudio.utils.available_devices import get_available_devices
from nerfstudio.utils.rich_utils import CONSOLE

DEFAULT_TIMEOUT = timedelta(minutes=30)
torch.backends.cudnn.benchmark = True


def _find_free_port() -> str:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as connection:
        connection.bind(('', 0))
        return connection.getsockname()[1]


def _set_random_seed(seed) -> None:
    for seed_function in (random.seed, np.random.seed, torch.manual_seed):
        seed_function(seed)


def train_loop(local_rank: int, world_size: int, config: TrainerConfig, global_rank: int = 0):
    _set_random_seed(global_rank + config.machine.seed)
    instance = config.setup(local_rank=local_rank, world_size=world_size)
    instance.setup()
    instance.train()


def _distributed_worker(local_rank: int, main_func: Callable, world_size: int, num_devices_per_machine: int, machine_rank: int, dist_url: str, config: TrainerConfig, timeout: timedelta = DEFAULT_TIMEOUT, device_type: Literal['cpu', 'cuda', 'mps'] = 'cuda') -> Any:
    assert torch.cuda.is_available(), 'cuda is not available. Please check your installation.'
    rank = local_rank + num_devices_per_machine * machine_rank
    dist.init_process_group(backend='nccl' if device_type == 'cuda' else 'gloo', init_method=dist_url, world_size=world_size, rank=rank, timeout=timeout)
    assert comms.LOCAL_PROCESS_GROUP is None
    for machine in range(world_size // num_devices_per_machine):
        start = machine * num_devices_per_machine
        group = dist.new_group(list(range(start, start + num_devices_per_machine)))
        if machine == machine_rank:
            comms.LOCAL_PROCESS_GROUP = group
    assert num_devices_per_machine <= torch.cuda.device_count()
    result = main_func(local_rank, world_size, config, rank)
    comms.synchronize()
    dist.destroy_process_group()
    return result


def launch(main_func: Callable, num_devices_per_machine: int, num_machines: int = 1, machine_rank: int = 0, dist_url: str = 'auto', config: Optional[TrainerConfig] = None, timeout: timedelta = DEFAULT_TIMEOUT, device_type: Literal['cpu', 'cuda', 'mps'] = 'cuda') -> None:
    assert config is not None
    total = num_devices_per_machine * num_machines
    if total == 0:
        raise ValueError('world_size cannot be 0')
    if total == 1:
        try:
            main_func(local_rank=0, world_size=total, config=config)
        except KeyboardInterrupt:
            CONSOLE.print(traceback.format_exc())
        finally:
            profiler.flush_profiler(config.logging)
    elif total > 1:
        if dist_url == 'auto':
            assert num_machines == 1, 'dist_url=auto is not supported for multi-machine jobs.'
            dist_url = f'tcp://127.0.0.1:{_find_free_port()}'
        if num_machines > 1 and dist_url.startswith('file://'):
            CONSOLE.log('file:// is not a reliable init_method in multi-machine jobs. Prefer tcp://')
        context = mp.spawn(_distributed_worker, args=(main_func, total, num_devices_per_machine, machine_rank, dist_url, config, timeout, device_type), nprocs=num_devices_per_machine, join=False)
        assert context is not None
        try:
            context.join()
        except KeyboardInterrupt:
            for index, process in enumerate(context.processes):
                assert process is not None
                if process.is_alive():
                    CONSOLE.log(f'Terminating process {index}...')
                    process.terminate()
                process.join()
                CONSOLE.log(f'Process {index} finished.')
        finally:
            profiler.flush_profiler(config.logging)


def main(config: TrainerConfig) -> None:
    devices = get_available_devices()
    if config.machine.device_type not in devices:
        raise RuntimeError(f"Specified device type '{config.machine.device_type}' is not available. Available device types: {devices}. Please specify a valid device type using the CLI option: --machine.device_type [cuda|mps|cpu]")
    if config.data:
        CONSOLE.log('Using --data alias for --data.pipeline.datamanager.data')
        config.pipeline.datamanager.data = config.data
    if config.prompt:
        CONSOLE.log('Using --prompt alias for --data.pipeline.model.prompt')
        config.pipeline.model.prompt = config.prompt
    if config.load_config:
        CONSOLE.log(f'Loading pre-set config from: {config.load_config}')
        config = yaml.load(config.load_config.read_text(), Loader=yaml.Loader)
    config.set_timestamp()
    config.print_to_terminal()
    config.save_config()
    machine = config.machine
    launch(train_loop, machine.num_devices, num_machines=machine.num_machines, machine_rank=machine.machine_rank, dist_url=machine.dist_url, config=config, device_type=machine.device_type)


def entrypoint():
    tyro.extras.set_accent_color('bright_yellow')
    main(tyro.cli(AnnotatedBaseConfigUnion, description=convert_markup_to_ansi(__doc__)))


if __name__ == '__main__':
    entrypoint()
