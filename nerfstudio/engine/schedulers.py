from abc import abstractmethod
from dataclasses import dataclass, field
from typing import Literal, Optional, Tuple, Type
import numpy as np
from torch.optim import Optimizer, lr_scheduler
try:
    from torch.optim.lr_scheduler import LRScheduler
except ImportError:
    from torch.optim.lr_scheduler import _LRScheduler as LRScheduler
from nerfstudio.configs.base_config import InstantiateConfig


@dataclass
class SchedulerConfig(InstantiateConfig):
    _target: Type = field(default_factory=lambda: Scheduler)


class Scheduler:
    def __init__(self, config: SchedulerConfig) -> None:
        self.config = config

    @abstractmethod
    def get_scheduler(self, optimizer: Optimizer, lr_init: float) -> LRScheduler:
        pass


@dataclass
class MultiStepSchedulerConfig(SchedulerConfig):
    _target: Type = field(default_factory=lambda: MultiStepScheduler)
    max_steps: int = 1000000
    gamma: float = 0.33
    milestones: Tuple[int, ...] = (500000, 750000, 900000)


class MultiStepScheduler(Scheduler):
    def get_scheduler(self, optimizer: Optimizer, lr_init: float) -> LRScheduler:
        c = self.config
        return lr_scheduler.MultiStepLR(optimizer, milestones=c.milestones, gamma=c.gamma)


@dataclass
class ExponentialDecaySchedulerConfig(SchedulerConfig):
    _target: Type = field(default_factory=lambda: ExponentialDecayScheduler)
    lr_pre_warmup: float = 1e-8
    lr_final: Optional[float] = None
    warmup_steps: int = 0
    max_steps: int = 100000
    ramp: Literal['linear', 'cosine'] = 'cosine'


class ExponentialDecayScheduler(Scheduler):
    def get_scheduler(self, optimizer: Optimizer, lr_init: float) -> LRScheduler:
        c = self.config
        end = lr_init if c.lr_final is None else c.lr_final
        def multiplier(step):
            if step >= c.warmup_steps:
                fraction = np.clip((step - c.warmup_steps) / (c.max_steps - c.warmup_steps), 0, 1)
                return np.exp((1 - fraction) * np.log(lr_init) + fraction * np.log(end)) / lr_init
            fraction = step / c.warmup_steps
            if c.ramp == 'cosine':
                fraction = np.sin(np.clip(fraction, 0, 1) * np.pi / 2)
            return (c.lr_pre_warmup + fraction * (lr_init - c.lr_pre_warmup)) / lr_init
        return lr_scheduler.LambdaLR(optimizer, multiplier)


@dataclass
class CosineDecaySchedulerConfig(SchedulerConfig):
    _target: Type = field(default_factory=lambda: CosineDecayScheduler)
    warm_up_end: int = 5000
    learning_rate_alpha: float = 0.05
    max_steps: int = 300000


class CosineDecayScheduler(Scheduler):
    def get_scheduler(self, optimizer: Optimizer, lr_init: float) -> LRScheduler:
        c = self.config
        def multiplier(step):
            if step < c.warm_up_end:
                return step / c.warm_up_end
            phase = np.pi * (step - c.warm_up_end) / (c.max_steps - c.warm_up_end)
            return c.learning_rate_alpha + (1 - c.learning_rate_alpha) * (1 + np.cos(phase)) / 2
        return lr_scheduler.LambdaLR(optimizer, multiplier)
