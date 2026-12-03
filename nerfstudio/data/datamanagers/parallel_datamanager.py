from __future__ import annotations
from dataclasses import dataclass, field
from functools import cached_property
from typing import Dict, Generic, Literal, Optional, Tuple, Type, Union
import torch
from torch.utils.data import DataLoader
from nerfstudio.cameras.cameras import Cameras
from nerfstudio.cameras.rays import RayBundle
from nerfstudio.data.datamanagers.base_datamanager import DataManager, TDataset, VanillaDataManager, VanillaDataManagerConfig, configure_datasets, configure_exclusions, resolve_dataset_type, use_spawn
from nerfstudio.data.dataparsers.base_dataparser import DataparserOutputs
from nerfstudio.data.utils.data_utils import identity_collate
from nerfstudio.data.utils.dataloaders import FixedIndicesEvalDataloader, RandIndicesEvalDataloader, RayBatchStream, variable_res_collate
from nerfstudio.utils.misc import get_dict_to_torch


@dataclass
class ParallelDataManagerConfig(VanillaDataManagerConfig):
    _target: Type = field(default_factory=lambda: ParallelDataManager)
    load_from_disk: bool = False
    dataloader_num_workers: int = 4
    prefetch_factor: Optional[int] = 10
    cache_compressed_images: bool = False


class ParallelDataManager(VanillaDataManager[TDataset]):
    def __init__(self, config: ParallelDataManagerConfig, device: Union[torch.device, str] = 'cpu', test_mode: Literal['test', 'val', 'inference'] = 'val', world_size: int = 1, local_rank: int = 0, **kwargs):
        use_spawn()
        configure_datasets(self, config, device, test_mode, world_size, local_rank)
        configure_exclusions(self, force_variable=True)
        DataManager.__init__(self)

    @cached_property
    def dataset_type(self) -> Type[TDataset]:
        return resolve_dataset_type(self, ParallelDataManager)

    def create_train_dataset(self) -> TDataset:
        return self.dataset_type(dataparser_outputs=self.train_dataparser_outputs, scale_factor=self.config.camera_res_scale_factor, cache_compressed_images=self.config.cache_compressed_images)

    def create_eval_dataset(self) -> TDataset:
        return self.dataset_type(dataparser_outputs=self.dataparser.get_dataparser_outputs(split=self.test_split), scale_factor=self.config.camera_res_scale_factor, cache_compressed_images=self.config.cache_compressed_images)

    def _stream(self, split):
        cfg = self.config
        count = getattr(cfg, split + '_num_images_to_sample_from')
        repeats = getattr(cfg, split + '_num_times_to_repeat_images')
        if cfg.load_from_disk:
            count = 50 if count == float('inf') else count
            repeats = 10 if repeats == float('inf') else repeats
        stream = RayBatchStream(input_dataset=getattr(self, split + '_dataset'), num_rays_per_batch=cfg.train_num_rays_per_batch, num_images_to_sample_from=count, num_times_to_repeat_images=repeats, device=self.device, collate_fn=variable_res_collate, load_from_disk=cfg.load_from_disk if split == 'train' else True, custom_ray_processor=self.custom_ray_processor)
        options = dict(batch_size=1, num_workers=cfg.dataloader_num_workers if split == 'train' else 0, shuffle=False, collate_fn=identity_collate)
        if split == 'train':
            options['prefetch_factor'] = cfg.prefetch_factor
        loader = DataLoader(stream, **options)
        setattr(self, split + '_raybatchstream', stream)
        setattr(self, split + '_ray_dataloader', loader)
        setattr(self, 'iter_' + split + '_raybundles', iter(loader))

    def setup_train(self):
        self._stream('train')

    def setup_eval(self):
        self._stream('eval')
        self.image_eval_dataloader = RandIndicesEvalDataloader(self.eval_dataset, device=self.device, num_workers=self.world_size*4)
        self.eval_dataloader = RandIndicesEvalDataloader(self.eval_dataset, device=self.device, num_workers=self.world_size*4)
        self.fixed_indices_eval_dataloader = FixedIndicesEvalDataloader(self.eval_dataset, device=self.device, num_workers=self.world_size*4)

    def next_train(self, step: int) -> Tuple[RayBundle, Dict]:
        self.train_count += 1
        ray, batch = next(self.iter_train_raybundles)[0]
        return ray.to(self.device), get_dict_to_torch(batch, self.device)

    def next_eval(self, step: int) -> Tuple[RayBundle, Dict]:
        self.eval_count += 1
        ray, batch = next(self.iter_train_raybundles)[0]
        return ray.to(self.device), get_dict_to_torch(batch, self.device)

    def next_eval_image(self, step: int) -> Tuple[Cameras, Dict]:
        for camera, data in self.image_eval_dataloader:
            assert camera.shape[0] == 1
            return camera, data
        raise ValueError('No more eval images')

    def custom_ray_processor(self, ray_bundle: RayBundle, batch: Dict) -> Tuple[RayBundle, Dict]:
        return ray_bundle, batch
