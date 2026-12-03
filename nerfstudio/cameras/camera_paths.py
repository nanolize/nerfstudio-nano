from typing import Any, Dict, Optional, Tuple
import torch
from nerfstudio.cameras import camera_utils
from nerfstudio.cameras.camera_utils import get_interpolated_poses_many
from nerfstudio.cameras.cameras import Cameras, CameraType
from nerfstudio.utils import poses as pose_utils


def get_interpolated_camera_path(cameras: Cameras, steps: int, order_poses: bool) -> Cameras:
    transforms, intrinsics, times = get_interpolated_poses_many(cameras.camera_to_worlds,cameras.get_intrinsics_matrices(),cameras.times,steps,order_poses)
    return Cameras(transforms,fx=intrinsics[:,0,0],fy=intrinsics[:,1,1],cx=intrinsics[0,0,2],cy=intrinsics[0,1,2],camera_type=cameras.camera_type[0],times=times)


def get_spiral_path(camera: Cameras, steps: int=30, radius: Optional[float]=None, radiuses: Optional[Tuple[float]]=None, rots: int=2, zrate: float=.5) -> Cameras:
    assert radius is not None or radiuses is not None, 'Either radius or radiuses must be specified.'
    assert camera.ndim == 1, 'We assume only one batch dim here'
    if radius is not None and radiuses is not None:
        raise ValueError('Only one of radius or radiuses must be specified.')
    radii = torch.tensor([radius]*3 if radiuses is None else radiuses,device=camera.device)
    up = camera.camera_to_worlds[0,:3,2]
    target = torch.zeros(3,device=camera.device)
    target[2] = -torch.minimum(camera.fx[0],camera.fy[0])
    trajectory = []
    for angle in torch.linspace(0,2*torch.pi*rots,steps+1)[:-1]:
        center = torch.tensor([angle.cos(),-angle.sin(),-(angle*zrate).sin()],device=camera.device)*radii
        local = camera_utils.viewmatrix(center-target,up,center)
        trajectory.append(pose_utils.multiply(camera.camera_to_worlds[0],local))
    times = None if camera.times is None else torch.linspace(0,1,steps)[:,None]
    return Cameras(torch.stack(trajectory),camera.fx[0],camera.fy[0],camera.cx[0],camera.cy[0],times=times)


def get_path_from_json(camera_path: Dict[str,Any]) -> Cameras:
    from nerfstudio.viewer_legacy.server.utils import three_js_perspective_camera_focal_length
    h,w = camera_path['render_height'],camera_path['render_width']
    name = camera_path.get('camera_type','perspective')
    kind = CameraType.PERSPECTIVE
    if name == 'fisheye':
        kind = CameraType.FISHEYE
    elif name == 'equirectangular':
        kind = CameraType.EQUIRECTANGULAR
    elif name.lower() == 'omnidirectional':
        kind = CameraType.OMNIDIRECTIONALSTEREO_L
    elif name.lower() == 'vr180':
        kind = CameraType.VR180_L
    frames = camera_path['camera_path']
    transforms = torch.stack([torch.tensor(frame['camera_to_world']).reshape(4,4)[:3] for frame in frames])
    if kind.value in (3,4,5,6,7):
        fx,fy = torch.tensor([w/2]*len(frames)),torch.tensor([h]*len(frames))
    else:
        fx = torch.tensor([three_js_perspective_camera_focal_length(frame['fov'],h) for frame in frames])
        fy = fx.clone()
    times = torch.tensor([frame['render_time'] for frame in frames]) if all('render_time' in frame for frame in frames) else None
    return Cameras(transforms,fx,fy,w/2,h/2,camera_type=kind,times=times)
