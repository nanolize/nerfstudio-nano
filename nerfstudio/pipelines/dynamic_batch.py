from dataclasses import dataclass, field
from typing import Literal, Optional, Type
import torch
from torch.cuda.amp.grad_scaler import GradScaler
from nerfstudio.data.datamanagers.base_datamanager import VanillaDataManager
from nerfstudio.pipelines.base_pipeline import VanillaPipeline, VanillaPipelineConfig


@dataclass
class DynamicBatchPipelineConfig(VanillaPipelineConfig):
    _target: Type = field(default_factory=lambda: DynamicBatchPipeline)
    target_num_samples: int = 262144
    max_num_samples_per_ray: int = 1024


class DynamicBatchPipeline(VanillaPipeline):
    def __init__(self, config: DynamicBatchPipelineConfig, device: str, test_mode: Literal['test', 'val', 'inference'] = 'val', world_size: int = 1, local_rank: int = 0, grad_scaler: Optional[GradScaler] = None):
        super().__init__(config, device, test_mode, world_size, local_rank)
        assert isinstance(self.datamanager, VanillaDataManager), 'DynamicBatchPipeline only works with VanillaDataManager.'
        self.dynamic_num_rays_per_batch = config.target_num_samples // config.max_num_samples_per_ray
        self._update_pixel_samplers()

    def _update_pixel_samplers(self):
        for sampler in (self.datamanager.train_pixel_sampler, self.datamanager.eval_pixel_sampler):
            if sampler is not None:
                sampler.set_num_rays_per_batch(self.dynamic_num_rays_per_batch)

    def _update_dynamic_num_rays_per_batch(self, num_samples_per_batch: int):
        self.dynamic_num_rays_per_batch = int(self.dynamic_num_rays_per_batch * (self.config.target_num_samples / num_samples_per_batch))

    def get_train_loss_dict(self, step: int):
        result = super().get_train_loss_dict(step)
        metrics = result[2]
        if 'num_samples_per_batch' not in metrics:
            raise ValueError("'num_samples_per_batch' is not in metrics_dict.Please return 'num_samples_per_batch' in the models get_metrics_dict function to use this method.")
        self._update_dynamic_num_rays_per_batch(int(metrics['num_samples_per_batch']))
        self._update_pixel_samplers()
        self._ray_metric(metrics, self.datamanager.train_pixel_sampler)
        return result

    def get_eval_loss_dict(self, step: int):
        result = super().get_eval_loss_dict(step)
        self._ray_metric(result[2], self.datamanager.eval_pixel_sampler)
        return result

    def _ray_metric(self, metrics, sampler):
        assert 'num_rays_per_batch' not in metrics
        assert sampler is not None
        metrics['num_rays_per_batch'] = torch.tensor(sampler.num_rays_per_batch)
