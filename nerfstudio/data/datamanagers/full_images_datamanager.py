from __future__ import annotations
import random
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass, field
from functools import cached_property
from itertools import islice
from pathlib import Path
from typing import Dict, Generic, List, Literal, Optional, Tuple, Type, Union
import fpsample
import numpy as np
import torch
from rich.progress import track
from torch.nn import Parameter
from torch.utils.data import DataLoader
from typing_extensions import assert_never
from nerfstudio.cameras.cameras import Cameras
from nerfstudio.configs.dataparser_configs import AnnotatedDataParserUnion
from nerfstudio.data.datamanagers.base_datamanager import DataManager, DataManagerConfig, TDataset, configure_datasets, resolve_dataset_type, use_spawn
from nerfstudio.data.dataparsers.base_dataparser import DataparserOutputs
from nerfstudio.data.dataparsers.nerfstudio_dataparser import NerfstudioDataParserConfig
from nerfstudio.data.utils.data_utils import identity_collate
from nerfstudio.data.utils.dataloaders import ImageBatchStream, _undistort_image
from nerfstudio.utils.misc import get_dict_to_torch
from nerfstudio.utils.rich_utils import CONSOLE


@dataclass
class FullImageDatamanagerConfig(DataManagerConfig):
    _target: Type = field(default_factory=lambda: FullImageDatamanager)
    dataparser: AnnotatedDataParserUnion = field(default_factory=NerfstudioDataParserConfig)
    camera_res_scale_factor: float = 1.0
    eval_num_images_to_sample_from: int = -1
    eval_num_times_to_repeat_images: int = -1
    cache_images: Literal['cpu', 'gpu', 'disk'] = 'gpu'
    cache_images_type: Literal['uint8', 'float32'] = 'float32'
    max_thread_workers: Optional[int] = None
    train_cameras_sampling_strategy: Literal['random', 'fps'] = 'random'
    train_cameras_sampling_seed: int = 42
    fps_reset_every: int = 100
    dataloader_num_workers: int = 4
    prefetch_factor: Optional[int] = 4
    cache_compressed_images: bool = False


class FullImageDatamanager(DataManager, Generic[TDataset]):
    def __init__(self, config: FullImageDatamanagerConfig, device: Union[torch.device, str] = 'cpu', test_mode: Literal['test', 'val', 'inference'] = 'val', world_size: int = 1, local_rank: int = 0, **kwargs):
        if config.cache_images == 'disk':
            use_spawn()
        configure_datasets(self, config, device, test_mode, world_size, local_rank)
        if len(self.train_dataset) > 500 and config.cache_images == 'gpu':
            CONSOLE.print("Train dataset has over 500 images, overriding cache_images to cpu. If you still get OOM errors or segfault, please consider seting cache_images to 'disk'", style='bold yellow')
            config.cache_images = 'cpu'
        self.train_unseen_cameras = self.sample_train_cameras()
        self.eval_unseen_cameras = list(range(len(self.eval_dataset)))
        assert self.train_unseen_cameras, 'No data found in dataset'
        super().__init__()

    @cached_property
    def dataset_type(self) -> Type[TDataset]:
        return resolve_dataset_type(self, FullImageDatamanager)

    def create_train_dataset(self) -> TDataset:
        return self.dataset_type(dataparser_outputs=self.train_dataparser_outputs, scale_factor=self.config.camera_res_scale_factor, cache_compressed_images=self.config.cache_compressed_images)

    def create_eval_dataset(self) -> TDataset:
        return self.dataset_type(dataparser_outputs=self.dataparser.get_dataparser_outputs(split=self.test_split), scale_factor=self.config.camera_res_scale_factor, cache_compressed_images=self.config.cache_compressed_images)

    def sample_train_cameras(self):
        cfg = self.config
        count = len(self.train_dataset)
        if cfg.train_cameras_sampling_strategy == 'random':
            if not hasattr(self, 'random_generator'):
                self.random_generator = random.Random(cfg.train_cameras_sampling_seed)
            indices = list(range(count))
            self.random_generator.shuffle(indices)
            return indices
        if cfg.train_cameras_sampling_strategy != 'fps':
            raise ValueError(f'Unknown train camera sampling strategy: {cfg.train_cameras_sampling_strategy}')
        if not hasattr(self, 'train_unsampled_epoch_count'):
            np.random.seed(cfg.train_cameras_sampling_seed)
            self.train_unsampled_epoch_count = np.zeros(count)
        points = self.train_dataset.cameras.camera_to_worlds[..., 3].numpy()
        augmented = np.column_stack((points, .1*self.train_unsampled_epoch_count))
        size = cfg.fps_reset_every
        if count < size:
            CONSOLE.log(f'num_train_cameras={count} is smaller than fps_reset_ever={size}, the behavior of camera sampler will be very similar to sampling random without replacement (default setting).')
            size = count
        indices = fpsample.bucket_fps_kdline_sampling(augmented, size, h=3)
        self.train_unsampled_epoch_count += 1
        self.train_unsampled_epoch_count[indices] = 0
        return indices.tolist()

    @cached_property
    def cached_train(self) -> List[Dict[str, torch.Tensor]]:
        assert self.config.cache_images != 'disk', 'Can not call _load_images() with `disk` as input'
        return self._load_images('train', cache_images_device=self.config.cache_images)

    @cached_property
    def cached_eval(self) -> List[Dict[str, torch.Tensor]]:
        assert self.config.cache_images != 'disk', 'Can not call _load_images() with `disk` as input'
        return self._load_images('eval', cache_images_device=self.config.cache_images)

    def _load_images(self, split: Literal['train', 'eval'], cache_images_device: Literal['cpu', 'gpu']) -> List[Dict[str, torch.Tensor]]:
        if split not in ('train', 'eval'):
            assert_never(split)
        dataset = self.train_dataset if split == 'train' else self.eval_dataset
        def load(idx):
            data = dataset.get_data(idx, image_type=self.config.cache_images_type)
            camera = dataset.cameras[idx].reshape(())
            image = data['image']
            assert image.shape[1] == camera.width.item() and image.shape[0] == camera.height.item(), f'The size of image ({image.shape[1]}, {image.shape[0]}) loaded does not match the camera parameters ({camera.width.item(), camera.height.item()})'
            if camera.distortion_params is not None and torch.any(camera.distortion_params != 0):
                intrinsic, image, mask = _undistort_image(camera, camera.distortion_params.numpy(), data, image.numpy(), camera.get_intrinsics_matrices().numpy())
                data['image'] = torch.from_numpy(image)
                if mask is not None:
                    data['mask'] = mask
                for key, value in (('fx', intrinsic[0, 0]), ('fy', intrinsic[1, 1]), ('cx', intrinsic[0, 2]), ('cy', intrinsic[1, 2]), ('width', image.shape[1]), ('height', image.shape[0])):
                    getattr(dataset.cameras, key)[idx] = float(value)
            return data
        CONSOLE.log(f'Caching / undistorting {split} images')
        with ThreadPoolExecutor(max_workers=2) as pool:
            images = list(track(pool.map(load, range(len(dataset))), description=f'Caching / undistorting {split} images', transient=True, total=len(dataset)))
        for item in images:
            if cache_images_device == 'gpu':
                for key in ('image', 'mask', 'depth'):
                    if key in item:
                        item[key] = item[key].to(self.device)
                self.train_cameras = self.train_dataset.cameras.to(self.device)
            elif cache_images_device == 'cpu':
                for key in ('image', 'mask'):
                    if key in item:
                        item[key] = item[key].pin_memory()
                self.train_cameras = self.train_dataset.cameras
            else:
                assert_never(cache_images_device)
        return images

    def get_datapath(self) -> Path:
        return self.config.dataparser.data

    def _setup_stream(self, split):
        if self.config.cache_images != 'disk':
            return
        stream = ImageBatchStream(input_dataset=getattr(self, split + '_dataset'), sampling_seed=self.config.train_cameras_sampling_seed, cache_images_type=self.config.cache_images_type, device=self.device, custom_image_processor=self.custom_image_processor)
        loader = DataLoader(stream, batch_size=1, num_workers=self.config.dataloader_num_workers if split == 'train' else 0, collate_fn=identity_collate)
        setattr(self, split + '_imagebatch_stream', stream)
        setattr(self, split + '_image_dataloader', loader)
        setattr(self, 'iter_' + split + '_image_dataloader', iter(loader))

    def setup_train(self):
        self._setup_stream('train')

    def setup_eval(self):
        self._setup_stream('eval')

    @property
    def fixed_indices_eval_dataloader(self) -> List[Tuple[Cameras, Dict]]:
        if self.config.cache_images == 'disk':
            loader = DataLoader(self.eval_imagebatch_stream, batch_size=1, num_workers=0, collate_fn=lambda values: values[0])
            return list(islice(loader, len(self.eval_dataset)))
        data = [dict(item) for item in self.cached_eval]
        cameras = deepcopy(self.eval_dataset.cameras).to(self.device)
        assert len(self.eval_dataset.cameras.shape) == 1, 'Assumes single batch dimension'
        for item in data:
            item['image'] = item['image'].to(self.device)
        return [(cameras[i:i+1], item) for i, item in enumerate(data)]

    def get_param_groups(self) -> Dict[str, List[Parameter]]:
        return {}

    def get_train_rays_per_batch(self) -> int:
        camera = self.train_dataset.cameras[0].reshape(())
        return int(camera.width[0].item()*camera.height[0].item())

    def next_train(self, step: int) -> Tuple[Cameras, Dict]:
        self.train_count += 1
        if self.config.cache_images == 'disk':
            camera, data = next(self.iter_train_image_dataloader)[0]
            return camera.to(self.device), get_dict_to_torch(data, self.device)
        idx = self.train_unseen_cameras.pop(0)
        if not self.train_unseen_cameras:
            self.train_unseen_cameras = self.sample_train_cameras()
        data = dict(self.cached_train[idx])
        data['image'] = data['image'].to(self.device)
        assert len(self.train_cameras.shape) == 1, 'Assumes single batch dimension'
        camera = self.train_cameras[idx:idx+1].to(self.device)
        if camera.metadata is None:
            camera.metadata = {}
        camera.metadata['cam_idx'] = idx
        return camera, data

    def next_eval(self, step: int) -> Tuple[Cameras, Dict]:
        self.eval_count += 1
        if self.config.cache_images == 'disk':
            camera, data = next(self.iter_eval_image_dataloader)[0]
            return camera.to(self.device), get_dict_to_torch(data, self.device)
        return self.next_eval_image(step)

    def next_eval_image(self, step: int) -> Tuple[Cameras, Dict]:
        if self.config.cache_images == 'disk':
            return next(self.iter_eval_image_dataloader)[0]
        idx = self.eval_unseen_cameras.pop(random.randint(0, len(self.eval_unseen_cameras)-1))
        if not self.eval_unseen_cameras:
            self.eval_unseen_cameras = list(range(len(self.eval_dataset)))
        data = dict(self.cached_eval[idx])
        data['image'] = data['image'].to(self.device)
        assert len(self.eval_dataset.cameras.shape) == 1, 'Assumes single batch dimension'
        return self.eval_dataset.cameras[idx:idx+1].to(self.device), data

    def custom_image_processor(self, camera: Cameras, data: Dict) -> Tuple[Cameras, Dict]:
        return camera, data
