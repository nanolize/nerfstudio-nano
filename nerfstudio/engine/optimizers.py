from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Type
import torch
from torch.cuda.amp.grad_scaler import GradScaler
from torch.nn.parameter import Parameter
from nerfstudio.configs.base_config import PrintableConfig
from nerfstudio.utils import writer


@dataclass
class OptimizerConfig(PrintableConfig):
    _target: Type = torch.optim.Adam
    lr: float = 0.0005
    eps: float = 1e-8
    max_norm: Optional[float] = None

    def setup(self, params) -> torch.optim.Optimizer:
        return self._target(params, **{k: v for k, v in vars(self).items() if k not in ('_target', 'max_norm')})


@dataclass
class AdamOptimizerConfig(OptimizerConfig):
    _target: Type = torch.optim.Adam
    weight_decay: float = 0


@dataclass
class RAdamOptimizerConfig(OptimizerConfig):
    _target: Type = torch.optim.RAdam
    weight_decay: float = 0


class Optimizers:
    def __init__(self, config: Dict[str, Any], param_groups: Dict[str, List[Parameter]]) -> None:
        self.config = config
        self.optimizers, self.schedulers, self.parameters = {}, {}, {}
        for name, parameters in param_groups.items():
            if name not in config and name == 'camera_opt':
                from nerfstudio.engine.schedulers import ExponentialDecaySchedulerConfig
                from nerfstudio.utils.rich_utils import CONSOLE
                CONSOLE.print("\nThe 'camera_opt' param group should be assigned an optimizer in the config. Assigning default optimizers for now. This will be removed in a future release.\n", style='bold yellow')
                config[name] = dict(optimizer=AdamOptimizerConfig(lr=1e-3, eps=1e-15), scheduler=ExponentialDecaySchedulerConfig(lr_final=1e-4, max_steps=30000))
            if name not in config:
                raise RuntimeError(f"Optimizer config for '{name}' not found in config file. Make sure you specify an optimizer for each parameter group. Provided configs were: {config.keys()}")
            settings = config[name]
            opt = settings['optimizer'].setup(params=parameters)
            self.parameters[name], self.optimizers[name] = parameters, opt
            if settings['scheduler']:
                self.schedulers[name] = settings['scheduler'].setup().get_scheduler(optimizer=opt, lr_init=settings['optimizer'].lr)

    def optimizer_step(self, param_group_name: str) -> None:
        self.optimizers[param_group_name].step()

    def scheduler_step(self, param_group_name: str) -> None:
        if 'scheduler' in self.config[param_group_name]:
            self.schedulers[param_group_name].step()

    def zero_grad_all(self) -> None:
        self.zero_grad_some(list(self.optimizers))

    def zero_grad_some(self, param_groups: List[str]) -> None:
        for name in param_groups:
            self.optimizers[name].zero_grad()

    def optimizer_scaler_step_all(self, grad_scaler: GradScaler) -> None:
        self.optimizer_scaler_step_some(grad_scaler, list(self.optimizers))

    def optimizer_scaler_step_some(self, grad_scaler: GradScaler, param_groups: List[str]) -> None:
        for name in param_groups:
            opt = self.optimizers[name]
            limit = self.config[name]['optimizer'].max_norm
            if limit is not None:
                grad_scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(self.parameters[name], limit)
            if any(p.grad is not None for group in opt.param_groups for p in group['params']):
                grad_scaler.step(opt)

    def optimizer_step_all(self) -> None:
        for name, opt in self.optimizers.items():
            limit = self.config[name]['optimizer'].max_norm
            if limit is not None:
                torch.nn.utils.clip_grad_norm_(self.parameters[name], limit)
            opt.step()

    def scheduler_step_all(self, step: int) -> None:
        for name, schedule in self.schedulers.items():
            schedule.step()
            writer.put_scalar(name='learning_rate/' + name, scalar=schedule.get_last_lr()[0], step=step)

    def load_optimizers(self, loaded_state: Dict[str, Any]) -> None:
        for name in loaded_state:
            self.optimizers[name].load_state_dict(loaded_state[name])

    def load_schedulers(self, loaded_state: Dict[str, Any]) -> None:
        for name in loaded_state:
            self.schedulers[name].load_state_dict(loaded_state[name])
