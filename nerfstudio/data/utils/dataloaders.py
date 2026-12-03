import math
import multiprocessing
import random
from abc import abstractmethod
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Literal, Optional, Sized, Tuple, Union
import cv2
import numpy as np
import torch
from rich.progress import track
from torch.utils.data import Dataset, IterableDataset, get_worker_info, DataLoader
from nerfstudio.cameras.camera_utils import fisheye624_project, fisheye624_unproject_helper
from nerfstudio.cameras.cameras import Cameras, CameraType
from nerfstudio.cameras.rays import RayBundle
from nerfstudio.data.datasets.base_dataset import InputDataset
from nerfstudio.data.pixel_samplers import PatchPixelSamplerConfig, PixelSampler, PixelSamplerConfig
from nerfstudio.data.utils.nerfstudio_collate import nerfstudio_collate
from nerfstudio.model_components.ray_generators import RayGenerator
from nerfstudio.utils.misc import get_dict_to_torch
from nerfstudio.utils.rich_utils import CONSOLE


def variable_res_collate(batch: List[Dict]) -> Dict:
    spatial = {'image': []}
    for sample in batch:
        image = sample.pop('image')
        spatial['image'].append(image)
        for name in list(sample):
            value = sample[name]
            if isinstance(value, torch.Tensor) and value.ndim >= 2 and value.shape[:2] == image.shape[:2]:
                spatial.setdefault(name, []).append(sample.pop(name))
    return {**nerfstudio_collate(batch), **spatial}


def _undistort_image(camera: Cameras, distortion_params: np.ndarray, data: dict, image: np.ndarray, K: np.ndarray) -> Tuple[np.ndarray, np.ndarray, Optional[torch.Tensor]]:
    kind = camera.camera_type.item()
    mask = None
    if kind in (CameraType.PERSPECTIVE.value, CameraType.FISHEYE.value):
        # OpenCV locates pixel centers half a pixel earlier than Cameras.
        K[:2, 2] -= .5
        size = (image.shape[1], image.shape[0])
        source_mask = data['mask'].numpy().astype(np.uint8)*255 if 'mask' in data else None
        if kind == CameraType.PERSPECTIVE.value:
            assert distortion_params[3] == 0, "We don't support the 4th Brown parameter for image undistortion, Only k1, k2, k3, p1, p2 can be non-zero."
            d = np.r_[distortion_params[[0, 1, 4, 5, 2, 3]], 0, 0]
            if np.any(d):
                updated, region = cv2.getOptimalNewCameraMatrix(K, d, size, 0)
                image = cv2.undistort(image, K, d, None, updated)
            else:
                updated, region = K, (0, 0, *size)
            x, y, w, h = region
            image = image[y:y+h, x:x+w]
            updated[:2, 2] -= (x, y)
            if 'depth_image' in data:
                data['depth_image'] = data['depth_image'][y:y+h, x:x+w]
            if source_mask is not None:
                if np.any(d):
                    source_mask = cv2.undistort(source_mask, K, d, None, updated)
                mask = source_mask[y:y+h, x:x+w]
        else:
            d = np.array(distortion_params[:4])
            updated = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(K, d, size, np.eye(3), balance=0)
            maps = cv2.fisheye.initUndistortRectifyMap(K, d, np.eye(3), updated, size, cv2.CV_32FC1)
            image = cv2.remap(image, *maps, interpolation=cv2.INTER_LINEAR)
            if source_mask is not None:
                mask = cv2.fisheye.undistortImage(source_mask, K, d, None, updated)
        if mask is not None:
            mask = torch.from_numpy(mask).bool()
            if mask.ndim == 2:
                mask = mask[..., None]
        updated[:2, 2] += .5
        K = updated
    elif kind == CameraType.FISHEYE624.value:
        params = torch.cat((camera.fx, camera.fy, camera.cx, camera.cy, torch.from_numpy(distortion_params)))
        assert params.shape == (16,)
        assert 'mask' not in data and camera.metadata is not None and isinstance(camera.metadata.get('fisheye_crop_radius'), float)
        radius = camera.metadata['fisheye_crop_radius']
        cx, cy = camera.cx, camera.cy
        edge = torch.tensor([[cx, cy-radius], [cx, cy+radius], [cx-radius, cy], [cx+radius, cy]], dtype=torch.float32)
        directions = fisheye624_unproject_helper(edge[None], params=params[None])[0]
        directions = directions / directions.norm(dim=-1, keepdim=True)
        angles = (directions[::2] * directions[1::2]).sum(-1).acos()
        side = int(2*radius)
        linear = torch.eye(3)
        linear[0, 0] = linear[1, 1] = side / (2 * (angles.max()/2).tan())
        linear[0, 2] = linear[1, 2] = (side-1)/2
        u, v = torch.meshgrid(torch.arange(side, dtype=torch.float32), torch.arange(side, dtype=torch.float32), indexing='ij')
        pixels = torch.stack((u, v, torch.ones_like(u)), -1).reshape(-1, 3)
        uv = fisheye624_project(xyz=(pixels @ linear.inverse().T)[None], params=params[None]).reshape(side, side, 2).numpy()
        maps = uv[..., 1], uv[..., 0]
        image = cv2.remap(image, *maps, interpolation=cv2.INTER_LINEAR)
        h, w = camera.height.item(), camera.width.item()
        grid = np.mgrid[:h, :w]
        grid[0] -= h//2
        grid[1] -= w//2
        circular = (np.linalg.norm(grid, axis=0) < radius).astype(np.uint8)*255
        mask = torch.from_numpy(cv2.remap(circular, *maps, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)/255).bool()[..., None]
        assert mask.shape == (side, side, 1)
        K = linear.numpy()
    else:
        raise NotImplementedError('Only perspective and fisheye cameras are supported')
    return K, image, mask


def undistort_view(idx: int, dataset: InputDataset, image_type: Literal['uint8', 'float32'] = 'float32') -> Tuple[Cameras, Dict]:
    data = dataset.get_data(idx, image_type)
    camera = dataset.cameras[idx].reshape(())
    assert data['image'].shape[1] == camera.width.item() and data['image'].shape[0] == camera.height.item(), f"The size of image ({data['image'].shape[1]}, {data['image'].shape[0]}) loaded does not match the camera parameters ({camera.width.item(), camera.height.item()}), idx = {idx}"
    if camera.distortion_params is None or not torch.any(camera.distortion_params != 0):
        return camera.reshape((1,)), data
    intrinsic, pixels, mask = _undistort_image(camera, camera.distortion_params.numpy(), data, data['image'].numpy(), camera.get_intrinsics_matrices().numpy())
    data['image'] = torch.from_numpy(pixels)
    if mask is not None:
        data['mask'] = mask
    new = Cameras(camera_to_worlds=camera.camera_to_worlds[None], fx=torch.tensor([[float(intrinsic[0, 0])]]), fy=torch.tensor([[float(intrinsic[1, 1])]]), cx=torch.tensor([[float(intrinsic[0, 2])]]), cy=torch.tensor([[float(intrinsic[1, 2])]]), height=torch.tensor([[pixels.shape[0]]], dtype=torch.int32), width=torch.tensor([[pixels.shape[1]]], dtype=torch.int32))
    return new, data


def _load_parallel(dataset, indices, threads, progress=False):
    workers = max(1, min(int(threads), multiprocessing.cpu_count()-1))
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(dataset.__getitem__, i) for i in indices]
        if progress:
            futures = track(futures, description='Loading data batch', transient=True)
        return [future.result() for future in futures]


def make_pixel_sampler(dataset, config, rays, patch_size):
    if patch_size > 1 and type(config) is PixelSamplerConfig:
        return PatchPixelSamplerConfig().setup(patch_size=patch_size, num_rays_per_batch=rays)
    spherical = (dataset.cameras.camera_type == CameraType.EQUIRECTANGULAR.value).all()
    if spherical.any():
        CONSOLE.print('[bold yellow]Warning: Some cameras are equirectangular, but using default pixel sampler.')
    radius = (dataset.cameras.metadata or {}).get('fisheye_crop_radius')
    return config.setup(is_equirectangular=spherical, num_rays_per_batch=rays, fisheye_crop_radius=radius)


class CacheDataloader(DataLoader):
    def __init__(self, dataset: Dataset, num_images_to_sample_from: Union[int, float] = float('inf'), num_times_to_repeat_images: Union[int, float] = float('inf'), device: Union[torch.device, str] = 'cpu', collate_fn: Callable[[Any], Any] = nerfstudio_collate, exclude_batch_keys_from_device: Optional[List[str]] = None, **kwargs):
        assert isinstance(dataset, Sized)
        super().__init__(dataset=dataset, **kwargs)
        self.num_times_to_repeat_images = num_times_to_repeat_images
        self.cache_all_images = num_images_to_sample_from == -1 or num_images_to_sample_from >= len(dataset)
        self.num_images_to_sample_from = len(dataset) if self.cache_all_images else num_images_to_sample_from
        self.device, self.collate_fn = device, collate_fn
        self.exclude_batch_keys_from_device = ['image'] if exclude_batch_keys_from_device is None else exclude_batch_keys_from_device
        self.num_repeated, self.first_time = num_times_to_repeat_images, True
        self.cached_collated_batch = None
        if self.cache_all_images:
            CONSOLE.print(f'Caching all {len(dataset)} images.')
            if len(dataset) > 500:
                CONSOLE.print('[bold yellow]Warning: If you run out of memory, try reducing the number of images to sample from.')
            self.cached_collated_batch = self._get_collated_batch()
        else:
            suffix = 'without resampling.' if num_times_to_repeat_images == float('inf') else f'resampling every {num_times_to_repeat_images} iters.'
            CONSOLE.print(f'Caching {self.num_images_to_sample_from} out of {len(dataset)} images, {suffix}')

    def __getitem__(self, idx):
        return self.dataset[idx]

    def _get_batch_list(self):
        count = len(self.dataset) if self.num_images_to_sample_from == float('inf') else int(self.num_images_to_sample_from)
        return _load_parallel(self.dataset, random.sample(range(len(self.dataset)), count), self.num_workers*4, True)

    def _get_collated_batch(self):
        return get_dict_to_torch(self.collate_fn(self._get_batch_list()), device=self.device, exclude=self.exclude_batch_keys_from_device)

    def __iter__(self):
        while True:
            if self.cache_all_images:
                batch = self.cached_collated_batch
            elif self.first_time or (self.num_times_to_repeat_images != -1 and self.num_repeated >= self.num_times_to_repeat_images):
                self.num_repeated, self.first_time = 0, False
                batch = self._get_collated_batch()
                self.cached_collated_batch = batch if self.num_times_to_repeat_images != 0 else None
            else:
                batch = self.cached_collated_batch
                self.num_repeated += 1
            yield batch


class RayBatchStream(IterableDataset):
    def __init__(self, input_dataset: InputDataset, sampling_seed: int = 3301, num_rays_per_batch: int = 1024, num_images_to_sample_from: Union[int, float] = float('inf'), num_times_to_repeat_images: Union[int, float] = float('inf'), device: Union[torch.device, str] = 'cpu', collate_fn: Callable[[Any], Any] = variable_res_collate, num_image_load_threads: int = 4, exclude_batch_keys_from_device: Optional[List[str]] = None, load_from_disk: bool = False, patch_size: int = 1, custom_ray_processor: Optional[Callable[[RayBundle, Dict], Tuple[RayBundle, Dict]]] = None):
        assert isinstance(input_dataset, Sized)
        self.input_dataset, self.sampling_seed = input_dataset, sampling_seed
        self.num_rays_per_batch = num_rays_per_batch
        self.num_images_to_sample_from, self.num_times_to_repeat_images = num_images_to_sample_from, num_times_to_repeat_images
        self.device, self.collate_fn = device, collate_fn
        self.num_image_load_threads = num_image_load_threads
        self.exclude_batch_keys_from_device = ['image'] if exclude_batch_keys_from_device is None else exclude_batch_keys_from_device
        self.load_from_disk, self.patch_size = load_from_disk, patch_size
        self.custom_ray_processor = custom_ray_processor
        self._cached_collated_batch = None
        self.pixel_sampler_config = PixelSamplerConfig()
        self.ray_generator = None

    def _get_pixel_sampler(self, dataset: InputDataset, num_rays_per_batch: int) -> PixelSampler:
        return make_pixel_sampler(dataset, self.pixel_sampler_config, num_rays_per_batch, self.patch_size)

    def _get_batch_list(self, indices):
        threads = self.num_image_load_threads * (1 if self.load_from_disk else 4)
        return _load_parallel(self.input_dataset, indices, threads)

    def _get_collated_batch(self, indices):
        return get_dict_to_torch(self.collate_fn(self._get_batch_list(indices)), device=self.device, exclude=self.exclude_batch_keys_from_device)

    def __iter__(self):
        worker = get_worker_info()
        indices = list(range(len(self.input_dataset)))
        if worker is not None and len(indices) >= worker.num_workers:
            portion = math.ceil(len(indices)/worker.num_workers)
            indices = indices[worker.id*portion:(worker.id+1)*portion]
        if not self.load_from_disk:
            self._cached_collated_batch = self._get_collated_batch(indices)
        rng = random.Random(self.sampling_seed)
        sampler = self._get_pixel_sampler(self.input_dataset, self.num_rays_per_batch)
        self.ray_generator = RayGenerator(self.input_dataset.cameras)
        offset_rng = random.Random(worker.id) if worker is not None else rng
        maximum = 10 if worker is not None else 1
        offset = offset_rng.randint(0, maximum)
        step = 0
        while True:
            if not self.load_from_disk:
                images = self._cached_collated_batch
            elif step % (self.num_times_to_repeat_images+offset) == 0:
                rng.shuffle(indices)
                offset = offset_rng.randint(0, maximum)
                selection = indices if self.num_images_to_sample_from == float('inf') else indices[:self.num_images_to_sample_from]
                images = self._get_collated_batch(selection)
            step += 1
            batch = sampler.sample(images)
            rays = self.ray_generator(batch['indices'])
            if self.custom_ray_processor:
                rays, batch = self.custom_ray_processor(rays, batch)
            yield rays, batch


class ImageBatchStream(IterableDataset):
    def __init__(self, input_dataset: InputDataset, sampling_seed: int = 3301, cache_images_type: Literal['uint8', 'float32'] = 'float32', device: Union[torch.device, str] = 'cpu', custom_image_processor: Optional[Callable[[Cameras, Dict], Tuple[Cameras, Dict]]] = None):
        self.input_dataset, self.sampling_seed = input_dataset, sampling_seed
        self.cache_images_type, self.device = cache_images_type, device
        self.custom_image_processor = custom_image_processor

    def __iter__(self):
        indices = list(range(len(self.input_dataset)))
        worker = get_worker_info()
        if worker is not None:
            portion = math.ceil(len(indices)/worker.num_workers)
            indices = indices[worker.id*portion:(worker.id+1)*portion]
        rng = random.Random(self.sampling_seed)
        rng.shuffle(indices)
        i = 0
        while True:
            if i >= len(indices):
                rng.shuffle(indices)
                i = 0
            idx = indices[i]
            camera, data = undistort_view(idx, self.input_dataset, self.cache_images_type)
            if camera.metadata is None:
                camera.metadata = {}
            camera.metadata['cam_idx'] = idx
            if self.custom_image_processor:
                camera, data = self.custom_image_processor(camera, data)
            i += 1
            yield camera, data


class EvalDataloader(DataLoader):
    def __init__(self, input_dataset: InputDataset, device: Union[torch.device, str] = 'cpu', **kwargs):
        super().__init__(dataset=input_dataset)
        self.input_dataset, self.device, self.kwargs = input_dataset, device, kwargs
        self.cameras = input_dataset.cameras.to(device)

    @abstractmethod
    def __iter__(self):
        return self

    @abstractmethod
    def __next__(self) -> Tuple[RayBundle, Dict]:
        pass

    def get_camera(self, image_idx: int = 0) -> Tuple[Cameras, Dict]:
        batch = get_dict_to_torch(self.input_dataset[image_idx], device=self.device, exclude=['image'])
        assert isinstance(batch, dict)
        return self.cameras[image_idx:image_idx+1], batch

    def get_data_from_image_idx(self, image_idx: int) -> Tuple[RayBundle, Dict]:
        rays = self.cameras.generate_rays(camera_indices=image_idx, keep_shape=True)
        batch = get_dict_to_torch(self.input_dataset[image_idx], device=self.device, exclude=['image'])
        assert isinstance(batch, dict)
        return rays, batch


class FixedIndicesEvalDataloader(EvalDataloader):
    def __init__(self, input_dataset: InputDataset, image_indices: Optional[Tuple[int]] = None, device: Union[torch.device, str] = 'cpu', **kwargs):
        super().__init__(input_dataset, device, **kwargs)
        self.image_indices = list(range(len(input_dataset))) if image_indices is None else image_indices
        self.count = 0

    def __iter__(self):
        self.count = 0
        return self

    def __next__(self):
        if self.count >= len(self.image_indices):
            raise StopIteration
        result = self.get_camera(self.image_indices[self.count])
        self.count += 1
        return result


class RandIndicesEvalDataloader(EvalDataloader):
    def __iter__(self):
        return self

    def __next__(self):
        return self.get_camera(random.randint(0, len(self.cameras)-1))
