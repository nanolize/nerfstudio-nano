from __future__ import annotations
from abc import abstractmethod
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any, Callable, Dict, ForwardRef, Generic, List, Literal, Optional, Tuple, Type, Union, get_args, get_origin
import sys
import warnings
import torch
import tyro
from torch.nn import Parameter
from torch.utils.data.distributed import DistributedSampler
from typing_extensions import TypeVar
from nerfstudio.cameras.camera_optimizers import CameraOptimizerConfig
from nerfstudio.cameras.cameras import Cameras, CameraType
from nerfstudio.cameras.rays import RayBundle
from nerfstudio.configs.base_config import InstantiateConfig
from nerfstudio.configs.dataparser_configs import AnnotatedDataParserUnion
from nerfstudio.data.dataparsers.base_dataparser import DataparserOutputs
from nerfstudio.data.dataparsers.blender_dataparser import BlenderDataParserConfig
from nerfstudio.data.datasets.base_dataset import InputDataset
from nerfstudio.data.pixel_samplers import PatchPixelSamplerConfig, PixelSampler, PixelSamplerConfig
from nerfstudio.data.utils.dataloaders import CacheDataloader, FixedIndicesEvalDataloader, RandIndicesEvalDataloader, variable_res_collate, make_pixel_sampler
from nerfstudio.data.utils.nerfstudio_collate import nerfstudio_collate
from nerfstudio.engine.callbacks import TrainingCallback, TrainingCallbackAttributes
from nerfstudio.model_components.ray_generators import RayGenerator
from nerfstudio.utils.misc import IterableWrapper, get_orig_class
from nerfstudio.utils.rich_utils import CONSOLE


@dataclass
class DataManagerConfig(InstantiateConfig):
    _target: Type = field(default_factory=lambda: DataManager)
    data: Optional[Path] = None
    masks_on_gpu: bool = False
    images_on_gpu: bool = False


class DataManager:
    train_dataset: Optional[InputDataset] = None
    eval_dataset: Optional[InputDataset] = None
    train_sampler: Optional[DistributedSampler] = None
    eval_sampler: Optional[DistributedSampler] = None
    includes_time: bool = False
    test_mode: Literal['test', 'val', 'inference'] = 'val'

    def __init__(self):
        self.train_count = self.eval_count = 0
        if self.test_mode != 'inference':
            if self.train_dataset:
                self.setup_train()
            if self.eval_dataset:
                self.setup_eval()

    def forward(self):
        raise NotImplementedError

    def iter_train(self):
        self.train_count = 0

    def iter_eval(self):
        self.eval_count = 0

    def get_train_iterable(self, length=-1) -> IterableWrapper:
        return IterableWrapper(self.iter_train, self.next_train, length)

    def get_eval_iterable(self, length=-1) -> IterableWrapper:
        return IterableWrapper(self.iter_eval, self.next_eval, length)

    @abstractmethod
    def setup_train(self):
        pass

    @abstractmethod
    def setup_eval(self):
        pass

    @abstractmethod
    def next_train(self, step: int) -> Tuple[Union[RayBundle, Cameras], Dict]:
        raise NotImplementedError

    @abstractmethod
    def next_eval(self, step: int) -> Tuple[Union[RayBundle, Cameras], Dict]:
        raise NotImplementedError

    @abstractmethod
    def next_eval_image(self, step: int) -> Tuple[Cameras, Dict]:
        raise NotImplementedError

    @abstractmethod
    def get_train_rays_per_batch(self) -> int:
        raise NotImplementedError

    @abstractmethod
    def get_eval_rays_per_batch(self) -> int:
        raise NotImplementedError

    @abstractmethod
    def get_datapath(self) -> Path:
        pass

    def get_training_callbacks(self, training_callback_attributes: TrainingCallbackAttributes) -> List[TrainingCallback]:
        return []

    @abstractmethod
    def get_param_groups(self) -> Dict[str, List[Parameter]]:
        return {}


@dataclass
class VanillaDataManagerConfig(DataManagerConfig):
    _target: Type = field(default_factory=lambda: VanillaDataManager)
    dataparser: AnnotatedDataParserUnion = field(default_factory=BlenderDataParserConfig)
    cache_images_type: Literal['uint8', 'float32'] = 'float32'
    train_num_rays_per_batch: int = 1024
    train_num_images_to_sample_from: Union[int, float] = float('inf')
    train_num_times_to_repeat_images: Union[int, float] = float('inf')
    eval_num_rays_per_batch: int = 1024
    eval_num_images_to_sample_from: Union[int, float] = float('inf')
    eval_num_times_to_repeat_images: Union[int, float] = float('inf')
    eval_image_indices: Optional[Tuple[int, ...]] = (0,)
    collate_fn: Callable[[Any], Any] = staticmethod(nerfstudio_collate)
    camera_res_scale_factor: float = 1.0
    patch_size: int = 1
    camera_optimizer: tyro.conf.Suppress[Optional[CameraOptimizerConfig]] = None
    pixel_sampler: PixelSamplerConfig = field(default_factory=PixelSamplerConfig)

    def __post_init__(self):
        if self.camera_optimizer is not None:
            CONSOLE.print('\nCameraOptimizerConfig has been moved from the DataManager to the Model.\n', style='bold yellow')
            warnings.warn('above message coming from', FutureWarning, stacklevel=3)


TDataset = TypeVar('TDataset', bound=InputDataset, default=InputDataset)


def resolve_dataset_type(instance, manager):
    declared = get_orig_class(instance, default=None)
    if declared is not None and get_origin(declared) is manager:
        return get_args(declared)[0]
    for base in getattr(instance, '__orig_bases__', ()):
        if get_origin(base) is manager:
            for candidate in get_args(base):
                if isinstance(candidate, ForwardRef):
                    if candidate.__forward_evaluated__:
                        candidate = candidate.__forward_value__
                    else:
                        module = candidate.__forward_module__ or type(instance).__module__
                        candidate = candidate._evaluate(vars(sys.modules[module]), None, set())
                assert isinstance(candidate, type)
                if issubclass(candidate, InputDataset):
                    return candidate
    return InputDataset


def configure_datasets(manager, config, device, test_mode, world_size, local_rank):
    manager.config, manager.device = config, device
    manager.world_size, manager.local_rank = world_size, local_rank
    manager.sampler = None
    manager.test_mode = test_mode
    manager.test_split = 'test' if test_mode in ('test', 'inference') else 'val'
    manager.dataparser_config = config.dataparser
    if config.data is None:
        config.data = config.dataparser.data
    else:
        config.dataparser.data = Path(config.data)
    manager.dataparser = config.dataparser.setup()
    if test_mode == 'inference':
        manager.dataparser.downscale_factor = 1
    manager.includes_time = manager.dataparser.includes_time
    manager.train_dataparser_outputs = manager.dataparser.get_dataparser_outputs(split='train')
    manager.train_dataset = manager.create_train_dataset()
    manager.eval_dataset = manager.create_eval_dataset()


def configure_exclusions(manager, force_variable=False):
    manager.exclude_batch_keys_from_device = manager.train_dataset.exclude_batch_keys_from_device
    for flag, key in ((manager.config.masks_on_gpu, 'mask'), (manager.config.images_on_gpu, 'image')):
        if flag and key in manager.exclude_batch_keys_from_device:
            manager.exclude_batch_keys_from_device.remove(key)
    cameras = manager.train_dataparser_outputs.cameras
    if len(cameras) > 1 and (force_variable or torch.any(cameras.width != cameras.width[0]) or torch.any(cameras.height != cameras.height[0])):
        CONSOLE.print('Variable resolution, using variable_res_collate')
        manager.config.collate_fn = variable_res_collate


def use_spawn():
    try:
        torch.multiprocessing.set_start_method('spawn')
    except RuntimeError:
        assert torch.multiprocessing.get_start_method() == 'spawn', 'start method must be "spawn"'


class VanillaDataManager(DataManager, Generic[TDataset]):
    config: VanillaDataManagerConfig
    train_pixel_sampler: Optional[PixelSampler] = None
    eval_pixel_sampler: Optional[PixelSampler] = None

    def __init__(self, config: VanillaDataManagerConfig, device: Union[torch.device, str] = 'cpu', test_mode: Literal['test', 'val', 'inference'] = 'val', world_size: int = 1, local_rank: int = 0, **kwargs):
        configure_datasets(self, config, device, test_mode, world_size, local_rank)
        configure_exclusions(self)
        super().__init__()

    @cached_property
    def dataset_type(self) -> Type[TDataset]:
        return resolve_dataset_type(self, VanillaDataManager)

    def create_train_dataset(self) -> TDataset:
        return self.dataset_type(dataparser_outputs=self.train_dataparser_outputs, scale_factor=self.config.camera_res_scale_factor)

    def create_eval_dataset(self) -> TDataset:
        return self.dataset_type(dataparser_outputs=self.dataparser.get_dataparser_outputs(split=self.test_split), scale_factor=self.config.camera_res_scale_factor)

    def _get_pixel_sampler(self, dataset: TDataset, num_rays_per_batch: int) -> PixelSampler:
        return make_pixel_sampler(dataset, self.config.pixel_sampler, num_rays_per_batch, self.config.patch_size)

    def _setup_ray_loading(self, split):
        dataset = getattr(self, split + '_dataset')
        assert dataset is not None
        CONSOLE.print('Setting up training dataset...' if split == 'train' else 'Setting up evaluation dataset...')
        loader = CacheDataloader(dataset, num_images_to_sample_from=getattr(self.config, split + '_num_images_to_sample_from'), num_times_to_repeat_images=getattr(self.config, split + '_num_times_to_repeat_images'), device=self.device, num_workers=self.world_size*4, pin_memory=True, collate_fn=self.config.collate_fn, exclude_batch_keys_from_device=self.exclude_batch_keys_from_device)
        setattr(self, split + '_image_dataloader', loader)
        setattr(self, 'iter_' + split + '_image_dataloader', iter(loader))
        setattr(self, split + '_pixel_sampler', self._get_pixel_sampler(dataset, getattr(self.config, split + '_num_rays_per_batch')))
        setattr(self, split + '_ray_generator', RayGenerator(dataset.cameras.to(self.device)))

    def setup_train(self):
        self._setup_ray_loading('train')

    def setup_eval(self):
        self._setup_ray_loading('eval')
        self.fixed_indices_eval_dataloader = FixedIndicesEvalDataloader(self.eval_dataset, device=self.device, num_workers=self.world_size*4)
        self.eval_dataloader = RandIndicesEvalDataloader(self.eval_dataset, device=self.device, num_workers=self.world_size*4)

    def _next_pixels(self, split):
        setattr(self, split + '_count', getattr(self, split + '_count') + 1)
        images = next(getattr(self, 'iter_' + split + '_image_dataloader'))
        sampler = getattr(self, split + '_pixel_sampler')
        assert sampler is not None and isinstance(images, dict)
        batch = sampler.sample(images)
        return getattr(self, split + '_ray_generator')(batch['indices']), batch

    def next_train(self, step: int) -> Tuple[RayBundle, Dict]:
        return self._next_pixels('train')

    def next_eval(self, step: int) -> Tuple[RayBundle, Dict]:
        return self._next_pixels('eval')

    def next_eval_image(self, step: int) -> Tuple[Cameras, Dict]:
        for camera, data in self.eval_dataloader:
            assert camera.shape[0] == 1
            return camera, data
        raise ValueError('No more eval images')

    def get_train_rays_per_batch(self) -> int:
        return self.config.train_num_rays_per_batch if self.train_pixel_sampler is None else self.train_pixel_sampler.num_rays_per_batch

    def get_eval_rays_per_batch(self) -> int:
        return self.config.eval_num_rays_per_batch if self.eval_pixel_sampler is None else self.eval_pixel_sampler.num_rays_per_batch

    def get_datapath(self) -> Path:
        return self.config.dataparser.data

    def get_param_groups(self) -> Dict[str, List[Parameter]]:
        return {}
