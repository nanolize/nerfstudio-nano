from __future__ import annotations
import dataclasses
import functools
import os
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from typing import Dict, List, Literal, Optional, Tuple, Type
import torch
import viser
from rich import box, style
from rich.panel import Panel
from rich.table import Table
from torch.cuda.amp.grad_scaler import GradScaler
from nerfstudio.configs.experiment_config import ExperimentConfig
from nerfstudio.engine.callbacks import TrainingCallback, TrainingCallbackAttributes, TrainingCallbackLocation
from nerfstudio.engine.optimizers import Optimizers
from nerfstudio.pipelines.base_pipeline import VanillaPipeline
from nerfstudio.utils import profiler, writer
from nerfstudio.utils.decorators import check_eval_enabled, check_main_thread, check_viewer_enabled
from nerfstudio.utils.misc import step_check
from nerfstudio.utils.rich_utils import CONSOLE
from nerfstudio.utils.writer import EventName, TimeWriter
from nerfstudio.viewer.viewer import Viewer as ViewerState
from nerfstudio.viewer_legacy.server.viewer_state import ViewerLegacyState

TRAIN_INTERATION_OUTPUT = Tuple[torch.Tensor, Dict[str, torch.Tensor], Dict[str, torch.Tensor]]
TORCH_DEVICE = str


@dataclass
class TrainerConfig(ExperimentConfig):
    _target: Type = field(default_factory=lambda: Trainer)
    steps_per_save: int = 1000
    steps_per_eval_batch: int = 500
    steps_per_eval_image: int = 500
    steps_per_eval_all_images: int = 25000
    max_num_iterations: int = 1000000
    mixed_precision: bool = False
    use_grad_scaler: bool = False
    save_only_latest_checkpoint: bool = True
    load_dir: Optional[Path] = None
    load_step: Optional[int] = None
    load_config: Optional[Path] = None
    load_checkpoint: Optional[Path] = None
    log_gradients: bool = False
    gradient_accumulation_steps: Dict[str, int] = field(default_factory=dict)
    start_paused: bool = False


class Trainer:
    pipeline: VanillaPipeline
    optimizers: Optimizers
    callbacks: List[TrainingCallback]

    def __init__(self, config: TrainerConfig, local_rank: int = 0, world_size: int = 1) -> None:
        self.config, self.local_rank, self.world_size = config, local_rank, world_size
        self.train_lock = Lock()
        self.device = f'cuda:{local_rank}' if config.machine.device_type == 'cuda' else config.machine.device_type
        self.mixed_precision = config.mixed_precision
        self.use_grad_scaler = config.mixed_precision or config.use_grad_scaler
        if self.device == 'cpu':
            self.mixed_precision = False
            CONSOLE.print('Mixed precision is disabled for CPU training.')
        self.grad_scaler = GradScaler(enabled=self.use_grad_scaler)
        self.training_state = 'paused' if config.start_paused else 'training'
        self.gradient_accumulation_steps = defaultdict(lambda: 1, config.gradient_accumulation_steps)
        self._start_step, self.step = 0, 0
        self.base_dir, self.checkpoint_dir = config.get_base_dir(), config.get_checkpoint_dir()
        CONSOLE.log(f'Saving checkpoints to: {self.checkpoint_dir}')
        self.viewer_state = None

    def setup(self, test_mode: Literal['test', 'val', 'inference'] = 'val') -> None:
        c = self.config
        self.pipeline = c.pipeline.setup(device=self.device, test_mode=test_mode, world_size=self.world_size, local_rank=self.local_rank, grad_scaler=self.grad_scaler)
        self.optimizers = self.setup_optimizers()
        self.viewer_state = None
        banners = None
        if self.local_rank == 0:
            args = dict(log_filename=self.base_dir / c.viewer.relative_log_filename, datapath=c.data if c.data is not None else self.base_dir, pipeline=self.pipeline, trainer=self, train_lock=self.train_lock)
            if c.is_viewer_legacy_enabled():
                self.viewer_state = ViewerLegacyState(c.viewer, **args)
                banners = [f'Legacy viewer at: {self.viewer_state.viewer_url}']
            if c.is_viewer_enabled():
                self.viewer_state = ViewerState(c.viewer, **args, share=c.viewer.make_share_url)
                banners = self.viewer_state.viewer_info
        self._check_viewer_warnings()
        self._load_checkpoint()
        attributes = TrainingCallbackAttributes(self.optimizers, self.grad_scaler, self.pipeline, self)
        self.callbacks = self.pipeline.get_training_callbacks(attributes)
        log_path = self.base_dir / c.logging.relative_log_dir
        writer.setup_event_writer(c.is_wandb_enabled(), c.is_tensorboard_enabled(), c.is_comet_enabled(), log_dir=log_path, experiment_name=c.experiment_name, project_name=c.project_name)
        writer.setup_local_writer(c.logging, max_iter=c.max_num_iterations, banner_messages=banners)
        writer.put_config(name='config', config_dict=dataclasses.asdict(c), step=0)
        profiler.setup_profiler(c.logging, log_path)

    def setup_optimizers(self) -> Optimizers:
        return Optimizers(dict(self.config.optimizers), self.pipeline.get_param_groups())

    def _callbacks_at(self, location, step):
        for callback in self.callbacks:
            callback.run_callback_at_location(step=step, location=location)

    def train(self) -> None:
        manager = self.pipeline.datamanager
        assert manager.train_dataset is not None, 'Missing DatsetInputs'
        if hasattr(manager, 'train_dataparser_outputs'):
            manager.train_dataparser_outputs.save_dataparser_transform(self.base_dir / 'dataparser_transforms.json')
        self._init_viewer_state()
        with TimeWriter(writer, EventName.TOTAL_TRAIN_TIME):
            self.stop_training = False
            for step in range(self._start_step, self.config.max_num_iterations):
                self.step = step
                if self.stop_training:
                    break
                while self.training_state == 'paused':
                    if self.stop_training:
                        self._after_train()
                        return
                    time.sleep(0.01)
                with self.train_lock:
                    with TimeWriter(writer, EventName.ITER_TRAIN_TIME, step=step) as timer:
                        self.pipeline.train()
                        self._callbacks_at(TrainingCallbackLocation.BEFORE_TRAIN_ITERATION, step)
                        loss, losses, metrics = self.train_iteration(step)
                        self._callbacks_at(TrainingCallbackLocation.AFTER_TRAIN_ITERATION, step)
                if step > 1:
                    writer.put_time(name=EventName.TRAIN_RAYS_PER_SEC, duration=self.world_size * manager.get_train_rays_per_batch() / max(0.001, timer.duration), step=step, avg_over_steps=True)
                self._update_viewer_state(step)
                if step_check(step, self.config.logging.steps_per_log, run_at_zero=True):
                    writer.put_scalar(name='Train Loss', scalar=loss, step=step)
                    writer.put_dict(name='Train Loss Dict', scalar_dict=losses, step=step)
                    writer.put_dict(name='Train Metrics Dict', scalar_dict=metrics, step=step)
                    writer.put_scalar(name='GPU Memory (MB)', scalar=torch.cuda.max_memory_allocated() / 1024**2, step=step)
                if manager.eval_dataset:
                    with self.train_lock:
                        self.eval_iteration(step)
                if step_check(step, self.config.steps_per_save):
                    self.save_checkpoint(step)
                writer.write_out_storage()
        self._after_train()

    def shutdown(self) -> None:
        self.stop_training = True
        if self.viewer_state is not None and isinstance(self.viewer_state.viser_server, viser.ViserServer):
            self.viewer_state.viser_server.stop()

    def _after_train(self) -> None:
        self.training_state = 'completed'
        self.save_checkpoint(self.step)
        writer.write_out_storage()
        table = Table(title=None, show_header=False, box=box.MINIMAL, title_style=style.Style(bold=True))
        for title, path in [('Config File', self.config.get_base_dir() / 'config.yml'), ('Checkpoint Directory', self.checkpoint_dir)]:
            table.add_row(title, str(path))
        CONSOLE.print(Panel(table, title='[bold][green]:tada: Training Finished :tada:[/bold]', expand=False))
        self._callbacks_at(TrainingCallbackLocation.AFTER_TRAIN, self.step)
        if not self.config.viewer.quit_on_train_completion:
            self._train_complete_viewer()

    @check_main_thread
    def _check_viewer_warnings(self) -> None:
        c = self.config
        if (c.is_viewer_enabled() or c.is_viewer_legacy_enabled()) and not any((c.is_wandb_enabled(), c.is_tensorboard_enabled(), c.is_comet_enabled())):
            CONSOLE.print('[NOTE] Not running eval iterations since only viewer is enabled.\nUse [yellow]--vis {wandb, tensorboard, viewer+wandb, viewer+tensorboard}[/yellow] to run with eval.')

    @check_viewer_enabled
    def _init_viewer_state(self) -> None:
        assert self.viewer_state and self.pipeline.datamanager.train_dataset
        self.viewer_state.init_scene(train_dataset=self.pipeline.datamanager.train_dataset, train_state=self.training_state, eval_dataset=self.pipeline.datamanager.eval_dataset)

    @check_viewer_enabled
    def _update_viewer_state(self, step: int) -> None:
        assert self.viewer_state is not None
        count = self.pipeline.datamanager.get_train_rays_per_batch()
        try:
            self.viewer_state.update_scene(step, count)
        except RuntimeError:
            time.sleep(0.03)
            CONSOLE.log('Viewer failed. Continuing training.')

    @check_viewer_enabled
    def _train_complete_viewer(self) -> None:
        assert self.viewer_state is not None
        self.training_state = 'completed'
        try:
            self.viewer_state.training_complete()
        except RuntimeError:
            time.sleep(0.03)
            CONSOLE.log('Viewer failed. Continuing training.')
        CONSOLE.print('Use ctrl+c to quit', justify='center')
        while True:
            time.sleep(0.01)

    @check_viewer_enabled
    def _update_viewer_rays_per_sec(self, train_t: TimeWriter, vis_t: TimeWriter, step: int) -> None:
        rate = self.world_size * self.pipeline.datamanager.get_train_rays_per_batch() / (train_t.duration - vis_t.duration)
        writer.put_time(name=EventName.TRAIN_RAYS_PER_SEC, duration=rate, step=step, avg_over_steps=True)

    def _load_checkpoint(self) -> None:
        path = self.config.load_checkpoint
        if self.config.load_dir is not None:
            step = self.config.load_step
            if step is None:
                print('Loading latest Nerfstudio checkpoint from load_dir...')
                step = max(int(name[name.find('-') + 1:name.find('.')]) for name in os.listdir(self.config.load_dir))
            path = self.config.load_dir / f'step-{step:09d}.ckpt'
        if path is None:
            CONSOLE.print('No Nerfstudio checkpoint to load, so training from scratch.')
            return
        assert path.exists(), f'Checkpoint {path} does not exist'
        state = torch.load(path, map_location='cpu')
        self._start_step = state['step'] + 1
        self.pipeline.load_pipeline(state['pipeline'], state['step'])
        self.optimizers.load_optimizers(state['optimizers'])
        if self.config.load_scheduler and 'schedulers' in state:
            self.optimizers.load_schedulers(state['schedulers'])
        self.grad_scaler.load_state_dict(state['scalers'])
        CONSOLE.print(f'Done loading Nerfstudio checkpoint from {path}')

    @check_main_thread
    def save_checkpoint(self, step: int) -> None:
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        path = self.checkpoint_dir / f'step-{step:09d}.ckpt'
        pipeline = getattr(self.pipeline, 'module', self.pipeline)
        payload = dict(step=step, pipeline=pipeline.state_dict(), scalers=self.grad_scaler.state_dict())
        payload.update({name: {key: obj.state_dict() for key, obj in getattr(self.optimizers, name).items()} for name in ('optimizers', 'schedulers')})
        torch.save(payload, path)
        if self.config.save_only_latest_checkpoint:
            for old in self.checkpoint_dir.glob('*.ckpt'):
                if old != path:
                    old.unlink()

    @profiler.time_function
    def train_iteration(self, step: int) -> TRAIN_INTERATION_OUTPUT:
        periods = self.gradient_accumulation_steps
        groups = self.optimizers.parameters
        self.optimizers.zero_grad_some([name for name in groups if step % periods[name] == 0])
        device_type = self.device.split(':')[0]
        with torch.autocast(device_type='cpu' if device_type == 'mps' else device_type, enabled=self.mixed_precision):
            _, losses, metrics = self.pipeline.get_train_loss_dict(step=step)
            loss = functools.reduce(torch.add, losses.values())
        self.grad_scaler.scale(loss).backward()
        self.optimizers.optimizer_scaler_step_some(self.grad_scaler, [name for name in groups if (step + 1) % periods[name] == 0])
        if self.config.log_gradients:
            total = 0
            for name, param in self.pipeline.model.named_parameters():
                assert name != 'Total'
                if param.grad is not None:
                    norm = param.grad.norm()
                    metrics['Gradients/' + name] = norm
                    total += norm
            metrics['Gradients/Total'] = total
        previous_scale = self.grad_scaler.get_scale()
        self.grad_scaler.update()
        if self.grad_scaler.get_scale() >= previous_scale:
            self.optimizers.scheduler_step_all(step)
        return loss, losses, metrics

    @check_eval_enabled
    @profiler.time_function
    def eval_iteration(self, step: int) -> None:
        if step_check(step, self.config.steps_per_eval_batch):
            _, losses, metrics = self.pipeline.get_eval_loss_dict(step=step)
            writer.put_scalar(name='Eval Loss', scalar=functools.reduce(torch.add, losses.values()), step=step)
            writer.put_dict(name='Eval Loss Dict', scalar_dict=losses, step=step)
            writer.put_dict(name='Eval Metrics Dict', scalar_dict=metrics, step=step)
        if step_check(step, self.config.steps_per_eval_image):
            with TimeWriter(writer, EventName.TEST_RAYS_PER_SEC, write=False) as timer:
                metrics, images = self.pipeline.get_eval_image_metrics_and_images(step=step)
            writer.put_time(name=EventName.TEST_RAYS_PER_SEC, duration=metrics['num_rays'] / timer.duration, step=step, avg_over_steps=True)
            writer.put_dict(name='Eval Images Metrics', scalar_dict=metrics, step=step)
            for name, pixels in images.items():
                writer.put_image(name='Eval Images/' + name, image=pixels, step=step)
        if step_check(step, self.config.steps_per_eval_all_images):
            writer.put_dict(name='Eval Images Metrics Dict (all images)', scalar_dict=self.pipeline.get_average_eval_image_metrics(step=step), step=step)
