from __future__ import annotations
from dataclasses import dataclass
from enum import Enum, auto
from inspect import signature
from typing import TYPE_CHECKING, Callable, Dict, List, Optional, Tuple
from torch.cuda.amp.grad_scaler import GradScaler
from nerfstudio.engine.optimizers import Optimizers
if TYPE_CHECKING:
    from nerfstudio.engine.trainer import Trainer
    from nerfstudio.pipelines.base_pipeline import Pipeline


@dataclass
class TrainingCallbackAttributes:
    optimizers: Optional[Optimizers]
    grad_scaler: Optional[GradScaler]
    pipeline: Optional[Pipeline]
    trainer: Optional[Trainer]


class TrainingCallbackLocation(Enum):
    BEFORE_TRAIN_ITERATION = auto()
    AFTER_TRAIN_ITERATION = auto()
    AFTER_TRAIN = auto()


class TrainingCallback:
    def __init__(self, where_to_run: List[TrainingCallbackLocation], func: Callable, update_every_num_iters: Optional[int] = None, iters: Optional[Tuple[int, ...]] = None, args: Optional[List] = None, kwargs: Optional[Dict] = None):
        assert 'step' in signature(func).parameters, f"'step: int' must be an argument in the callback function 'func': {func.__name__}"
        self.func, self.where_to_run = func, where_to_run
        self.update_every_num_iters, self.iters = update_every_num_iters, iters
        self.args = [] if args is None else args
        self.kwargs = {} if kwargs is None else kwargs

    def run_callback(self, step: int) -> None:
        period = self.update_every_num_iters
        due = step % period == 0 if period is not None else self.iters is None or step in self.iters
        if due:
            self.func(*self.args, **self.kwargs, step=step)

    def run_callback_at_location(self, step: int, location: TrainingCallbackLocation) -> None:
        if location in self.where_to_run:
            self.run_callback(step)
