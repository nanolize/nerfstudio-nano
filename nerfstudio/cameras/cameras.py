from __future__ import annotations
import base64
import math
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Tuple, Union, TYPE_CHECKING
import torch
from torch import Tensor
from jaxtyping import Float, Int, Shaped
from nerfstudio.cameras import camera_utils
from nerfstudio.cameras.rays import RayBundle
from nerfstudio.utils.tensor_dataclass import TensorDataclass
from nerfstudio.utils import poses
from nerfstudio.utils.math import intersect_aabb, intersect_obb
if TYPE_CHECKING:
    from nerfstudio.data.scene_box import SceneBox, OrientedBox

TORCH_DEVICE = Union[torch.device, str]


class CameraType(Enum):
    PERSPECTIVE = 1
    FISHEYE = 2
    EQUIRECTANGULAR = 3
    OMNIDIRECTIONALSTEREO_L = 4
    OMNIDIRECTIONALSTEREO_R = 5
    VR180_L = 6
    VR180_R = 7
    ORTHOPHOTO = 8
    FISHEYE624 = 9


CAMERA_MODEL_TO_TYPE = {name: CameraType.PERSPECTIVE for name in ('SIMPLE_PINHOLE','PINHOLE','SIMPLE_RADIAL','RADIAL','OPENCV')}
CAMERA_MODEL_TO_TYPE['OPENCV_FISHEYE'] = CameraType.FISHEYE
CAMERA_MODEL_TO_TYPE.update({kind.name: kind for kind in CameraType if kind.value >= 3})


@dataclass(init=False)
class Cameras(TensorDataclass):
    camera_to_worlds: Float[Tensor, '*num_cameras 3 4']
    fx: Float[Tensor, '*num_cameras 1']
    fy: Float[Tensor, '*num_cameras 1']
    cx: Float[Tensor, '*num_cameras 1']
    cy: Float[Tensor, '*num_cameras 1']
    width: Shaped[Tensor, '*num_cameras 1']
    height: Shaped[Tensor, '*num_cameras 1']
    distortion_params: Optional[Float[Tensor, '*num_cameras 6']]
    camera_type: Int[Tensor, '*num_cameras 1']
    times: Optional[Float[Tensor, 'num_cameras 1']]
    metadata: Optional[Dict]
    _field_custom_dimensions = {'camera_to_worlds': 2}

    def __init__(self, camera_to_worlds: Float[Tensor, '*batch_c2ws 3 4'], fx: Union[Float[Tensor, '*batch_fxs 1'], float], fy: Union[Float[Tensor, '*batch_fys 1'], float], cx: Union[Float[Tensor, '*batch_cxs 1'], float], cy: Union[Float[Tensor, '*batch_cys 1'], float], width: Optional[Union[Shaped[Tensor, '*batch_ws 1'], int]]=None, height: Optional[Union[Shaped[Tensor, '*batch_hs 1'], int]]=None, distortion_params: Optional[Float[Tensor, '*batch_dist_params 6']]=None, camera_type: Union[Int[Tensor, '*batch_cam_types 1'], int, List[CameraType], CameraType]=CameraType.PERSPECTIVE, times: Optional[Float[Tensor, 'num_cameras']]=None, metadata: Optional[Dict]=None) -> None:
        self.camera_to_worlds = camera_to_worlds
        for name, value in zip(('fx','fy','cx','cy'), (fx,fy,cx,cy)):
            if not isinstance(value, (float, Tensor)):
                raise ValueError(f'{name} must be a float or tensor, got {type(value)}')
            setattr(self, name, self._column(torch.as_tensor(value,device=self.device)))
        for name, value, principal in (('height',height,self.cy),('width',width,self.cx)):
            if value is None:
                value = 2*principal
            elif isinstance(value, Tensor):
                assert not value.is_floating_point(), f'height and width tensor must be of type int, not: {value.dtype}'
            elif not isinstance(value,int):
                raise ValueError('Height must be an int, tensor, or None, received: ' + str(type(value)))
            setattr(self,name,self._column(torch.as_tensor(value,dtype=torch.int64,device=self.device)))
        if isinstance(camera_type, CameraType):
            camera_type = camera_type.value
        elif isinstance(camera_type,list) and isinstance(camera_type[0],CameraType):
            camera_type = [[v.value] for v in camera_type]
        elif isinstance(camera_type,Tensor):
            assert not camera_type.is_floating_point(), f'camera_type tensor must be of type int, not: {camera_type.dtype}'
        elif not isinstance(camera_type,int):
            raise ValueError('Invalid camera_type. Must be CameraType, List[CameraType], int, or torch.Tensor["num_cameras"].                     Received: ' + str(type(camera_type)))
        self.camera_type = self._column(torch.as_tensor(camera_type,device=self.device))
        if times is not None and not isinstance(times,Tensor):
            raise ValueError(f'times must be None or a tensor, got {type(times)}')
        self.times = None if times is None else self._column(times).to(self.device)
        self.distortion_params, self.metadata = distortion_params, metadata
        self.__post_init__()

    @staticmethod
    def _column(value):
        return value.unsqueeze(-1) if value.ndim == 0 or value.shape[-1] != 1 else value

    @property
    def device(self) -> TORCH_DEVICE:
        return self.camera_to_worlds.device

    @property
    def image_height(self) -> Shaped[Tensor, '*num_cameras 1']:
        return self.height

    @property
    def image_width(self) -> Shaped[Tensor, '*num_cameras 1']:
        return self.width

    @property
    def is_jagged(self) -> bool:
        return any(not torch.all(v == v.reshape(-1)[0]) for v in (self.height,self.width))

    def get_image_coords(self, pixel_offset: float=0.5, index: Optional[Tuple]=None) -> Float[Tensor, 'height width 2']:
        h,w = (int(v.max() if index is None else v[index]) for v in (self.height,self.width))
        rows,cols = torch.meshgrid(torch.arange(h),torch.arange(w),indexing='ij')
        return torch.stack((rows,cols),-1) + pixel_offset

    def generate_rays(self, camera_indices: Union[Int[Tensor, '*num_rays num_cameras_batch_dims'], int], coords: Optional[Float[Tensor, '*num_rays 2']]=None, camera_opt_to_camera: Optional[Float[Tensor, '*num_rays 3 4']]=None, distortion_params_delta: Optional[Float[Tensor, '*num_rays 6']]=None, keep_shape: Optional[bool]=None, disable_distortion: bool=False, aabb_box: Optional[SceneBox]=None, obb_box: Optional[OrientedBox]=None) -> RayBundle:
        assert isinstance(camera_indices,(Tensor,int)), 'camera_indices must be a tensor or int'
        assert coords is None or isinstance(coords,Tensor), 'coords must be a tensor or None'
        assert camera_opt_to_camera is None or isinstance(camera_opt_to_camera,Tensor)
        assert distortion_params_delta is None or isinstance(distortion_params_delta,Tensor)
        if isinstance(camera_indices,Tensor) and coords is not None:
            batch = camera_indices.shape[:-1]
            message = 'Batch dims of inputs must match when inputs are all tensors'
            assert coords.shape[:-1] == batch, message
            assert camera_opt_to_camera is None or camera_opt_to_camera.shape[:-2] == batch, message
            assert distortion_params_delta is None or distortion_params_delta.shape[:-1] == batch, message
        cameras = self
        if not self.shape:
            assert bool(torch.as_tensor(camera_indices == 0).all()), 'Can only index into single camera with no batch dimensions if index is zero'
            cameras = self.reshape((1,))
        if isinstance(camera_indices,int):
            assert cameras.ndim == 1, 'camera_indices must be a tensor if cameras are batched with more than 1 batch dimension'
            camera_indices = torch.tensor([camera_indices],device=self.device)
        assert camera_indices.shape[-1] == cameras.ndim, 'camera_indices must have shape (num_rays:..., num_cameras_batch_dims)'
        indices = camera_indices
        selected = tuple(indices.long().unbind(-1))
        if keep_shape is True:
            assert all(torch.all(v[selected] == v[selected].reshape(-1)[0]) for v in (cameras.height,cameras.width)), 'Can only keep shape if all cameras have the same height and width'
        if coords is None and cameras.is_jagged and keep_shape is not True:
            index_list, pixels = [], []
            for index in indices.reshape(-1,cameras.ndim):
                grid = cameras.get_image_coords(index=tuple(index)).reshape(-1,2)
                pixels.append(grid)
                index_list.append(index.expand(len(grid),-1))
            coords, indices = torch.cat(pixels), torch.cat(index_list)
        elif coords is None:
            first = tuple(indices.reshape(-1,cameras.ndim)[0])
            grid = cameras.get_image_coords(index=first)
            batch = indices.shape[:-1]
            coords = grid.reshape(*grid.shape[:2], *((1,)*len(batch)), 2).expand(*grid.shape[:2], *batch, 2)
            if camera_opt_to_camera is not None:
                camera_opt_to_camera = camera_opt_to_camera.broadcast_to((*coords.shape[:-1],3,4))
            if distortion_params_delta is not None:
                distortion_params_delta = distortion_params_delta.broadcast_to((*coords.shape[:-1],6))
        indices = indices.broadcast_to((*coords.shape[:-1],cameras.ndim)).long()
        assert camera_opt_to_camera is None or camera_opt_to_camera.shape[:-2] == coords.shape[:-1]
        assert distortion_params_delta is None or distortion_params_delta.shape[:-1] == coords.shape[:-1]
        bundle = cameras._generate_rays_from_coords(indices,coords,camera_opt_to_camera,distortion_params_delta,disable_distortion)
        if keep_shape is False:
            bundle = bundle.flatten()
        if aabb_box is not None or obb_box is not None:
            with torch.no_grad():
                origins, directions = bundle.origins.reshape(-1,3), bundle.directions.reshape(-1,3)
                limits = intersect_aabb(origins,directions,aabb_box.aabb.flatten().to(origins.device)) if aabb_box is not None else intersect_obb(origins,directions,obb_box)
                bundle.nears,bundle.fars = [limit.reshape(*bundle.shape,1) for limit in limits]
        return bundle

    def _generate_rays_from_coords(self, camera_indices: Int[Tensor, '*num_rays num_cameras_batch_dims'], coords: Float[Tensor, '*num_rays 2'], camera_opt_to_camera: Optional[Float[Tensor, '*num_rays 3 4']]=None, distortion_params_delta: Optional[Float[Tensor, '*num_rays 6']]=None, disable_distortion: bool=False) -> RayBundle:
        indices = camera_indices.to(self.device)
        coords = coords.to(self.device)
        batch = indices.shape[:-1]
        assert indices.shape[-1] == self.ndim
        assert coords.shape == (*batch,2)
        select = tuple(indices.unbind(-1))
        fx,fy,cx,cy = [getattr(self,k)[select][...,0] for k in ('fx','fy','cx','cy')]
        focal = torch.stack((fx,fy),-1)
        principal = torch.stack((cx,cy),-1)
        pixels = coords.flip(-1)
        pixel_stack = pixels[None] + pixels.new_tensor([[0,0],[1,0],[0,1]]).reshape(3,*((1,)*len(batch)),2)
        planar = (pixel_stack-principal) / focal
        original_plane = planar[0].clone()
        kind = self.camera_type[select][...,0]
        distortion = None
        if not disable_distortion:
            distortion = None if self.distortion_params is None else self.distortion_params[select]
            if distortion_params_delta is not None:
                distortion = distortion_params_delta if distortion is None else distortion + distortion_params_delta
            mask = kind != CameraType.EQUIRECTANGULAR.value
            if distortion is not None and mask.any() and (distortion != 0).any():
                planar[:,mask] = camera_utils.radial_and_tangential_undistort(planar[:,mask].reshape(3,-1,2),distortion[mask])
        planar = planar * planar.new_tensor([1,-1])
        directions = torch.empty((3,*batch,3),device=self.device)
        transform = self.camera_to_worlds[select].clone()
        for value in torch.unique(self.camera_type,sorted=False):
            code = int(value)
            mask = kind == code
            x,y = planar.unbind(-1)
            if code == CameraType.PERSPECTIVE.value:
                local = torch.cat((planar,-torch.ones_like(planar[...,:1])),-1)
            elif code == CameraType.FISHEYE.value:
                angle = planar.norm(dim=-1).clamp(0,math.pi)
                local = torch.cat((planar*(angle.sin()/angle)[...,None],-angle.cos()[...,None]),-1)
            elif code in (3,4,5,6,7):
                theta = -math.pi*x
                if code in (6,7):
                    theta = (-math.pi * original_plane[...,0] / 2)[0]
                phi = math.pi*(.5-y)
                local = torch.stack((-theta.sin()*phi.sin(),phi.cos(),-theta.cos()*phi.sin()),-1)
                if code in (4,5,6,7):
                    # Stereo inter-pupillary distance is 0.064 world units.
                    side = 1 if code in (5,7) else -1
                    row_angle = -math.pi*original_plane[...,0][0]
                    offset = torch.zeros((transform.shape[1],3),device=self.device)
                    if code in (4,5):
                        offset[:,0],offset[:,2] = row_angle.cos(), -row_angle.sin()
                    else:
                        offset[:,0] = 1
                    offset = (offset * (side*.032)) @ transform[0,0,:3,:3].T + transform[0,0,:3,3]
                    transform[...,3] = offset[None].expand(transform.shape[0],-1,-1)
            elif code == CameraType.ORTHOPHOTO.value:
                local = torch.zeros_like(directions)
                local[...,2] = -1
                xy = original_plane[mask] * original_plane.new_tensor([1,-1])
                point = torch.cat((xy,torch.zeros_like(xy[...,:1]),torch.ones_like(xy[...,:1])),-1)
                transform[...,3][mask] = (transform[mask] @ point[...,None])[...,0]
            elif code == CameraType.FISHEYE624.value:
                assert distortion is not None
                parameters = torch.cat((focal[mask],principal[mask],distortion[mask]),-1)
                directions[:,mask] = camera_utils.fisheye624_unproject(pixel_stack[:,mask].reshape(-1,2),parameters).reshape(3,-1,3)
                continue
            else:
                raise ValueError(f'Camera type {value} not supported.')
            directions[:,mask] = local[:,mask].float()
        if camera_opt_to_camera is not None:
            transform = poses.multiply(transform,camera_opt_to_camera)
        world = (transform[None,...,:3,:3] @ directions[...,None])[...,0]
        normalized, norms = camera_utils.normalize_with_norm(world,-1)
        delta = (normalized[1:]-normalized[:1]).norm(dim=-1)
        area = delta.prod(0)[...,None]
        metadata = {} if self.metadata is None else self._walk(self.metadata,lambda t,n:t[select],lambda t:t[select],lambda t:t)
        metadata['directions_norm'] = norms[0].detach()
        return RayBundle(transform[...,3],normalized[0],area,indices,metadata=metadata,times=None if self.times is None else self.times[select])

    def to_json(self, camera_idx: int, image: Optional[Float[Tensor, 'height width 2']]=None, max_size: Optional[int]=None) -> Dict:
        camera = self.flatten()[camera_idx]
        data = {name: getattr(camera,name).item() for name in ('cx','cy','fx','fy')}
        data.update(type='PinholeCamera',camera_to_world=self.camera_to_worlds[camera_idx].tolist(),camera_index=camera_idx,times=None if camera.times is None else camera.times.item())
        if image is not None:
            import cv2
            pixels = (255*image).detach().to(torch.uint8)
            if max_size is not None:
                from torchvision.transforms.functional import resize
                pixels = resize(pixels.permute(2,0,1),max_size,antialias=None).permute(1,2,0)
            encoded = cv2.imencode('.jpg',pixels.cpu().numpy())[1].tobytes()
            data['image'] = 'data:image/jpeg;base64,' + base64.b64encode(encoded).decode('ascii')
        return data

    def get_intrinsics_matrices(self) -> Float[Tensor, '*num_cameras 3 3']:
        matrix = torch.zeros((*self.shape,3,3),dtype=torch.float32)
        for row, column, name in ((0,0,'fx'),(1,1,'fy'),(0,2,'cx'),(1,2,'cy')):
            matrix[...,row,column] = getattr(self,name).squeeze(-1)
        matrix[...,2,2] = 1
        return matrix

    def rescale_output_resolution(self, scaling_factor: Union[Shaped[Tensor, '*num_cameras'], Shaped[Tensor, '*num_cameras 1'], float, int], scale_rounding_mode: str='floor') -> None:
        factor = scaling_factor
        if isinstance(factor,(int,float)):
            factor = torch.as_tensor([factor],device=self.device).expand_as(self.cx)
        elif isinstance(factor,Tensor) and factor.shape == self.shape:
            factor = factor[...,None]
        elif not isinstance(factor,Tensor) or factor.shape != (*self.shape,1):
            raise ValueError(f'Scaling factor must be a float, int, or a tensor of shape {self.shape} or {(*self.shape, 1)}.')
        for name in ('fx','fy','cx','cy'):
            setattr(self,name,getattr(self,name)*factor)
        if scale_rounding_mode not in ('floor','round','ceil'):
            raise ValueError("Scale rounding mode must be 'floor', 'round' or 'ceil'.")
        for name in ('height','width'):
            value = getattr(self,name)*factor
            if scale_rounding_mode == 'round':
                value = (value+.5).floor()
            elif scale_rounding_mode == 'ceil':
                value = value.ceil()
            setattr(self,name,value.to(torch.int64))

    def update_tiling_intrinsics(self, tiling_factor: int) -> None:
        if tiling_factor == 1:
            return
        tiles = torch.arange(len(self.cx),device=self.cx.device)[:,None] % (tiling_factor**2)
        for dimension, principal, tile in (('width','cx',tiles % tiling_factor),('height','cy',tiles // tiling_factor)):
            size = getattr(self,dimension)
            base, extra = size // tiling_factor, size % tiling_factor
            setattr(self,principal,getattr(self,principal)-tile*base-torch.minimum(tile,extra))
            setattr(self,dimension,base+(tile<extra).int())
