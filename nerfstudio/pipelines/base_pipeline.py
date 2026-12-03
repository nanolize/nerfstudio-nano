from __future__ import annotations
from abc import abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from time import time
from typing import Any, Dict, List, Literal, Mapping, Optional, Tuple, Type, Union
import torch
import torch.distributed as dist
import torchvision.utils as vutils
from torch import nn
from torch.nn import Parameter
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.cuda.amp.grad_scaler import GradScaler
from rich.progress import Progress, TextColumn, BarColumn, TimeElapsedColumn, MofNCompleteColumn
from nerfstudio.configs.base_config import InstantiateConfig
from nerfstudio.data.datamanagers.base_datamanager import DataManager, DataManagerConfig
from nerfstudio.models.base_model import Model, ModelConfig
from nerfstudio.engine.callbacks import TrainingCallback, TrainingCallbackAttributes
from nerfstudio.utils import profiler


def module_wrapper(ddp_or_model: Union[DDP, Model]) -> Model:
    return ddp_or_model.module if isinstance(ddp_or_model, DDP) else ddp_or_model


class Pipeline(nn.Module):
    @property
    def model(self):
        return module_wrapper(self._model)

    @property
    def device(self):
        return self.model.device

    def load_state_dict(self, state_dict: Mapping[str, Any], strict: Optional[bool] = None):
        weights = {k[7:]: v for k, v in state_dict.items() if k.startswith('_model.')}
        if all(k.startswith('module.') for k in weights):
            weights = {k[7:]: v for k, v in weights.items()}
        try:
            self.model.load_state_dict(weights, strict=True)
        except RuntimeError:
            if strict:
                raise
            self.model.load_state_dict(weights, strict=False)
        remaining = {k: v for k, v in state_dict.items() if not k.startswith('_model.')}
        super().load_state_dict(remaining, strict=False)

    def _loss_result(self, output, batch):
        metrics = self.model.get_metrics_dict(output, batch)
        return output, self.model.get_loss_dict(output, batch, metrics), metrics

    @profiler.time_function
    def get_train_loss_dict(self, step: int):
        if self.world_size > 1 and step:
            assert self.datamanager.train_sampler is not None
            self.datamanager.train_sampler.set_epoch(step)
        rays, batch = self.datamanager.next_train(step)
        return self._loss_result(self.model(rays, batch), batch)

    @profiler.time_function
    def get_eval_loss_dict(self, step: int):
        self.eval()
        if self.world_size > 1:
            assert self.datamanager.eval_sampler is not None
            self.datamanager.eval_sampler.set_epoch(step)
        rays, batch = self.datamanager.next_eval(step)
        result = self._loss_result(self.model(rays, batch), batch)
        self.train()
        return result

    @abstractmethod
    def get_eval_image_metrics_and_images(self, step: int):
        pass

    @abstractmethod
    def get_average_eval_image_metrics(self, step: Optional[int] = None, output_path: Optional[Path] = None, get_std: bool = False):
        pass

    def load_pipeline(self, loaded_state: Dict[str, Any], step: int) -> None:
        pass

    @abstractmethod
    def get_training_callbacks(self, training_callback_attributes: TrainingCallbackAttributes) -> List[TrainingCallback]:
        pass

    @abstractmethod
    def get_param_groups(self) -> Dict[str, List[Parameter]]:
        pass


@dataclass
class VanillaPipelineConfig(InstantiateConfig):
    _target: Type = field(default_factory=lambda: VanillaPipeline)
    datamanager: DataManagerConfig = field(default_factory=DataManagerConfig)
    model: ModelConfig = field(default_factory=ModelConfig)


class VanillaPipeline(Pipeline):
    def __init__(self, config: VanillaPipelineConfig, device: str, test_mode: Literal['test', 'val', 'inference'] = 'val', world_size: int = 1, local_rank: int = 0, grad_scaler: Optional[GradScaler] = None):
        super().__init__()
        self.config, self.test_mode, self.world_size = config, test_mode, world_size
        manager = config.datamanager.setup(device=device, test_mode=test_mode, world_size=world_size, local_rank=local_rank)
        self.datamanager = manager
        seeds = None
        if hasattr(manager, 'train_dataparser_outputs'):
            metadata = manager.train_dataparser_outputs.metadata
            if 'points3D_xyz' in metadata:
                seeds = (metadata['points3D_xyz'], metadata['points3D_rgb'])
        dataset = manager.train_dataset
        assert dataset is not None, 'Missing input dataset'
        self._model = config.model.setup(scene_box=dataset.scene_box, num_train_data=len(dataset), metadata=dataset.metadata, device=device, grad_scaler=grad_scaler, seed_points=seeds)
        self.model.to(device)
        if world_size > 1:
            self._model = DDP(self._model, device_ids=[local_rank], find_unused_parameters=True)
            dist.barrier(device_ids=[local_rank])

    @profiler.time_function
    def get_train_loss_dict(self, step: int):
        rays, batch = self.datamanager.next_train(step)
        return self._loss_result(self._model(rays), batch)

    def forward(self):
        raise NotImplementedError

    @profiler.time_function
    def get_eval_loss_dict(self, step: int) -> Tuple[Any, Dict[str, Any], Dict[str, Any]]:
        self.eval()
        rays, batch = self.datamanager.next_eval(step)
        result = self._loss_result(self.model(rays), batch)
        self.train()
        return result

    @profiler.time_function
    def get_eval_image_metrics_and_images(self, step: int):
        self.eval()
        camera, batch = self.datamanager.next_eval_image(step)
        result = self.model.get_image_metrics_and_images(self.model.get_outputs_for_camera(camera), batch)
        metrics, images = result
        assert 'num_rays' not in metrics
        metrics['num_rays'] = (camera.height * camera.width * camera.size).item()
        self.train()
        return metrics, images

    @profiler.time_function
    def get_average_image_metrics(self, data_loader, image_prefix: str, step: Optional[int] = None, output_path: Optional[Path] = None, get_std: bool = False):
        self.eval()
        if output_path is not None:
            output_path.mkdir(parents=True, exist_ok=True)
        records = []
        with Progress(TextColumn('[progress.description]{task.description}'), BarColumn(), TimeElapsedColumn(), MofNCompleteColumn(), transient=True) as progress:
            task = progress.add_task('[green]Evaluating all images...', total=len(data_loader))
            for index, (camera, batch) in enumerate(data_loader):
                start = time()
                outputs = self.model.get_outputs_for_camera(camera=camera)
                metrics, images = self.model.get_image_metrics_and_images(outputs, batch)
                if output_path is not None:
                    for name, pixels in images.items():
                        vutils.save_image(pixels.permute(2, 0, 1).cpu(), output_path / f'{image_prefix}_{name}_{index:04d}.png')
                assert 'num_rays_per_sec' not in metrics
                pixels = camera.height * camera.width
                metrics['num_rays_per_sec'] = (pixels / (time() - start)).item()
                assert 'fps' not in metrics
                metrics['fps'] = (metrics['num_rays_per_sec'] / pixels).item()
                records.append(metrics)
                progress.advance(task)
        averages = {}
        for name in records[0]:
            values = torch.tensor([row[name] for row in records])
            if get_std:
                deviation, mean = torch.std_mean(values)
                averages[name], averages[name + '_std'] = float(mean), float(deviation)
            else:
                averages[name] = float(values.mean())
        self.train()
        return averages

    @profiler.time_function
    def get_average_eval_image_metrics(self, step: Optional[int] = None, output_path: Optional[Path] = None, get_std: bool = False):
        assert hasattr(self.datamanager, 'fixed_indices_eval_dataloader'), "datamanager must have 'fixed_indices_eval_dataloader' attribute"
        return self.get_average_image_metrics(self.datamanager.fixed_indices_eval_dataloader, 'eval', step, output_path, get_std)

    def load_pipeline(self, loaded_state: Dict[str, Any], step: int) -> None:
        self.model.update_to_step(step)
        self.load_state_dict({k[7:] if k.startswith('module.') else k: v for k, v in loaded_state.items()})

    def get_training_callbacks(self, training_callback_attributes: TrainingCallbackAttributes) -> List[TrainingCallback]:
        return sum((obj.get_training_callbacks(training_callback_attributes) for obj in (self.datamanager, self.model)), [])

    def get_param_groups(self) -> Dict[str, List[Parameter]]:
        groups = self.datamanager.get_param_groups()
        return dict(groups, **self.model.get_param_groups())
