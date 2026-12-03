import math
from typing import List, Literal, Optional, Tuple
import numpy as np
from numpy.typing import NDArray
import torch
from torch import Tensor
from jaxtyping import Float

_EPS = 4 * np.finfo(float).eps


def unit_vector(data: NDArray, axis: Optional[int]=None) -> np.ndarray:
    values = np.array(data, dtype=np.float64, copy=True)
    return values / np.sqrt(np.sum(values * values, axis=axis, keepdims=True))


def quaternion_from_matrix(matrix: NDArray, isprecise: bool=False) -> np.ndarray:
    rotation = np.array(matrix, dtype=np.float64, copy=True)[:3, :3]
    skew = np.array([rotation[2,1]-rotation[1,2], rotation[0,2]-rotation[2,0], rotation[1,0]-rotation[0,1]])
    trace = np.trace(rotation)
    symmetric = np.empty((4,4))
    symmetric[:3,:3] = rotation + rotation.T - np.eye(3)*trace
    symmetric[:3,3] = symmetric[3,:3] = skew
    symmetric[3,3] = trace
    _, eigenvectors = np.linalg.eigh(symmetric / 3)
    q = eigenvectors[[3,0,1,2], -1]
    return -q if q[0] < 0 else q


def quaternion_slerp(quat0: NDArray, quat1: NDArray, fraction: float, spin: int=0, shortestpath: bool=True) -> np.ndarray:
    a, b = unit_vector(quat0[:4]), unit_vector(quat1[:4])
    if fraction == 0:
        return a
    if fraction == 1:
        return b
    dot = np.dot(a, b)
    if abs(abs(dot)-1) < _EPS:
        return a
    if shortestpath and dot < 0:
        b, dot = -b, -dot
    angle = math.acos(dot) + math.pi * spin
    if abs(angle) < _EPS:
        return a
    return (math.sin((1-fraction)*angle)*a + math.sin(fraction*angle)*b) / math.sin(angle)


def quaternion_matrix(quaternion: NDArray) -> np.ndarray:
    q = np.array(quaternion, dtype=np.float64, copy=True)
    result = np.eye(4)
    if q @ q < _EPS:
        return result
    w, x, y, z = q / np.linalg.norm(q)
    cross = np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
    result[:3,:3] += 2*w*cross + 2*(cross @ cross)
    return result


def get_interpolated_poses(pose_a: NDArray, pose_b: NDArray, steps: int=10) -> List[float]:
    rotations = [quaternion_from_matrix(p[:3,:3]) for p in (pose_a, pose_b)]
    result = []
    for fraction in np.linspace(0,1,steps):
        pose = quaternion_matrix(quaternion_slerp(*rotations, float(fraction)))[:3]
        pose[:,3] = pose_a[:3,3]*(1-fraction) + pose_b[:3,3]*fraction
        result.append(pose)
    return result


def get_interpolated_k(k_a: Float[Tensor, '3 3'], k_b: Float[Tensor, '3 3'], steps: int=10) -> List[Float[Tensor, '3 4']]:
    return [k_a*(1-t)+k_b*t for t in torch.linspace(0,1,steps,device=k_a.device,dtype=k_a.dtype)]


def get_interpolated_time(time_a: Float[Tensor, '1'], time_b: Float[Tensor, '1'], steps: int=10) -> List[Float[Tensor, '1']]:
    return get_interpolated_k(time_a, time_b, steps)


def get_ordered_poses_and_k_and_time(poses: Float[Tensor, 'num_poses 3 4'], Ks: Float[Tensor, 'num_poses 3 3'], times: Optional[Float[Tensor, 'num_poses 1']]=None) -> Tuple[Float[Tensor, 'num_poses 3 4'], Float[Tensor, 'num_poses 3 3'], Optional[Float[Tensor, 'num_poses 1']]]:
    order, remaining = [0], list(range(1, len(poses)))
    while remaining:
        distance = (poses[remaining,:,3] - poses[order[-1],:,3]).norm(dim=-1)
        order.append(remaining.pop(int(distance.argmin())))
    return poses[order], Ks[order], None if times is None else times[order]


def get_interpolated_poses_many(poses: Float[Tensor, 'num_poses 3 4'], Ks: Float[Tensor, 'num_poses 3 3'], times: Optional[Float[Tensor, 'num_poses 1']]=None, steps_per_transition: int=10, order_poses: bool=False) -> Tuple[Float[Tensor, 'num_poses 3 4'], Float[Tensor, 'num_poses 3 3'], Optional[Float[Tensor, 'num_poses 1']]]:
    if order_poses:
        poses, Ks, times = get_ordered_poses_and_k_and_time(poses, Ks, times)
    trajectory, intrinsics, timestamps = [], [], []
    for i in range(len(poses)-1):
        trajectory.extend(get_interpolated_poses(poses[i].cpu().numpy(), poses[i+1].cpu().numpy(), steps_per_transition))
        intrinsics.extend(get_interpolated_k(Ks[i], Ks[i+1], steps_per_transition))
        if times is not None:
            timestamps.extend(get_interpolated_time(times[i], times[i+1], steps_per_transition))
    return torch.tensor(np.stack(trajectory), dtype=torch.float32), torch.stack(intrinsics).detach().to(torch.float32), None if times is None else torch.stack(timestamps).detach().to(torch.float32)


def normalize(x: torch.Tensor) -> Float[Tensor, '*batch']:
    return x / x.norm()


def normalize_with_norm(x: torch.Tensor, dim: int) -> Tuple[torch.Tensor, torch.Tensor]:
    magnitude = x.norm(dim=dim, keepdim=True).clamp_min(_EPS)
    return x / magnitude, magnitude


def viewmatrix(lookat: torch.Tensor, up: torch.Tensor, pos: torch.Tensor) -> Float[Tensor, '*batch']:
    forward = normalize(lookat)
    right = normalize(torch.linalg.cross(normalize(up), forward))
    vertical = normalize(torch.linalg.cross(forward, right))
    return torch.stack((right, vertical, forward, pos), dim=1)


def get_distortion_params(k1: float=0.0, k2: float=0.0, k3: float=0.0, k4: float=0.0, p1: float=0.0, p2: float=0.0) -> Float[Tensor, '*batch']:
    return torch.tensor((k1,k2,k3,k4,p1,p2), dtype=torch.float32)


def _compute_residual_and_jacobian(x, y, xd, yd, distortion_params):
    a, b, c, d, p, q = distortion_params[..., :6].unbind(-1)
    radius2 = x.square() + y.square()
    radial = 1 + radius2*(a + radius2*(b + radius2*(c + radius2*d)))
    derivative = a + radius2*(2*b + radius2*(3*c + 4*radius2*d))
    common = 2*x*y*derivative + 2*(p*x+q*y)
    residual_x = x*radial + 2*p*x*y + q*(radius2+2*x.square()) - xd
    residual_y = y*radial + 2*q*x*y + p*(radius2+2*y.square()) - yd
    return residual_x, residual_y, radial+2*x.square()*derivative+2*p*y+6*q*x, common, common, radial+2*y.square()*derivative+2*q*x+6*p*y


def radial_and_tangential_undistort(coords: torch.Tensor, distortion_params: torch.Tensor, eps: float=.001, max_iterations: int=10) -> torch.Tensor:
    estimate = coords.clone()
    for _ in range(max_iterations):
        rx, ry, a, b, c, d = _compute_residual_and_jacobian(*estimate.unbind(-1), *coords.unbind(-1), distortion_params)
        determinant = a*d-b*c
        delta = torch.stack((d*rx-b*ry, a*ry-c*rx), -1)
        estimate = estimate - torch.where((determinant.abs() > eps)[...,None], delta / determinant[...,None], torch.zeros_like(delta))
    return estimate


def rotation_matrix_between(a: Float[Tensor, '3'], b: Float[Tensor, '3']) -> Float[Tensor, '3 3']:
    a, b = normalize(a), normalize(b)
    axis = torch.linalg.cross(a,b)
    if axis.abs().sum() < 1e-6:
        basis = torch.tensor([1.,0,0] if abs(a[0]) < 1e-6 else [0.,1,0])
        axis = torch.linalg.cross(a,basis)
    x,y,z = normalize(axis)
    cross = torch.tensor([[0,-z,y],[z,0,-x],[-y,x,0]])
    angle = (a @ b).clamp(-1,1).acos()
    return torch.eye(3) + angle.sin()*cross + (1-angle.cos())*(cross @ cross)


def focus_of_attention(poses: Float[Tensor, '*num_poses 4 4'], initial_focus: Float[Tensor, '3']) -> Float[Tensor, '3']:
    directions, positions = -poses[:,:3,2], poses[:,:3,3]
    point = initial_focus
    while True:
        visible = (directions*(point-positions)).sum(-1) > 0
        if visible.sum() < 2:
            return point
        directions, positions = directions[visible], positions[visible]
        projection = torch.eye(3) - directions[...,None]*directions[:,None,:]
        normal = projection.transpose(-1,-2) @ projection
        point = normal.mean(0).inverse() @ (normal @ positions[...,None]).mean(0).squeeze(-1)
        if ((directions*(point-positions)).sum(-1) > 0).all():
            return point


def auto_orient_and_center_poses(poses: Float[Tensor, '*num_poses 4 4'], method: Literal['pca', 'up', 'vertical', 'none']='up', center_method: Literal['poses', 'focus', 'none']='poses') -> Tuple[Float[Tensor, '*num_poses 3 4'], Float[Tensor, '3 4']]:
    origins = poses[..., :3, 3]
    center = origins.mean(0)
    if center_method == 'poses':
        offset = center
    elif center_method == 'focus':
        offset = focus_of_attention(poses,center)
    elif center_method == 'none':
        offset = torch.zeros_like(center)
    else:
        raise ValueError(f'Unknown value for center_method: {center_method}')
    if method == 'none':
        rotation = torch.eye(3)
    elif method == 'pca':
        centered = origins-center
        rotation = torch.linalg.eigh(centered.T @ centered)[1].flip(-1)
        if rotation.det() < 0:
            rotation[:,2].neg_()
    elif method in ('up','vertical'):
        up = normalize(poses[:, :3, 1].mean(0))
        if method == 'vertical':
            _, singular, axes = torch.linalg.svd(poses[:,:3,0], full_matrices=False)
            if singular[1] > .17*math.sqrt(len(poses)):
                up = axes[2] if axes[2] @ up > 0 else -axes[2]
            else:
                up = normalize(up-axes[0]*(up @ axes[0]))
        rotation = rotation_matrix_between(up,torch.tensor([0.,0,1]))
    else:
        raise ValueError(f'Unknown value for method: {method}')
    transform = torch.cat((rotation, -(rotation @ offset[:,None])), -1)
    result = transform @ poses
    if method == 'pca' and result.mean(0)[2,1] < 0:
        result[1:3,:].neg_()
        transform[1:3,:].neg_()
    return result, transform


def _fisheye_intrinsics(params: Tensor) -> Tuple[Tensor, Tensor]:
    n = params.shape[0]
    if params.shape[-1] == 15:
        return params[:, :1].reshape(n,1,1), params[:,1:3].reshape(n,1,2)
    return params[:,:2].reshape(n,1,2), params[:,2:4].reshape(n,1,2)


def _fisheye_plane(point: Tensor, params: Tensor) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    x, y = point.unbind(-1)
    p, q, s0, s1, s2, s3 = params[:,None,-6:].unbind(-1)
    r2 = x*x+y*y
    mapped = torch.stack((x+p*(3*x*x+y*y)+2*q*x*y+s0*r2+s1*r2*r2, y+q*(x*x+3*y*y)+2*p*x*y+s2*r2+s3*r2*r2), -1)
    shared = 2*(q*x+p*y)
    a = 1+6*p*x+2*q*y+2*x*(s0+2*s1*r2)
    b = shared+2*y*(s0+2*s1*r2)
    c = shared+2*x*(s2+2*s3*r2)
    d = 1+6*q*y+2*p*x+2*y*(s2+2*s3*r2)
    return mapped, a,b,c,d


@torch.jit.script
def fisheye624_project(xyz, params):
    assert xyz.ndim == 3
    assert params.ndim == 2
    assert params.shape[-1] in (15,16), 'This model allows fx != fy'
    depth = xyz[...,2:]
    depth = torch.where(depth.abs()<1e-9, depth.sign()*1e-9, depth)
    plane = xyz[...,:2] / depth
    radius = torch.linalg.vector_norm(plane,dim=-1,keepdim=True)
    angle = radius.atan()
    radial = angle.clone()
    for i in range(6):
        radial = radial + params[:, i-12,None,None] * angle.pow(2*i+3)
    point = radial * torch.where(radius < 1e-9, torch.ones_like(plane), plane/radius)
    distorted = _fisheye_plane(point,params)[0]
    focal, principal = _fisheye_intrinsics(params)
    return distorted*focal + principal


@torch.jit.script
def fisheye624_unproject_helper(uv, params, max_iters: int=5):
    assert uv.ndim == 3, 'Expected batched input shaped BxNx3'
    assert params.ndim == 2
    assert params.shape[-1] in (15,16), 'This model allows fx != fy'
    focal, principal = _fisheye_intrinsics(params)
    target = (uv-principal)/focal
    point = target.clone()
    for _ in range(max_iters):
        mapped,a,b,c,d = _fisheye_plane(point,params)
        ex,ey = (target-mapped).unbind(-1)
        correction = torch.stack((d*ex-b*ey,a*ey-c*ex),-1) / (a*d-b*c)[...,None]
        point = point+correction
    radius = torch.linalg.vector_norm(point,dim=-1,keepdim=True)
    angle = radius.clone()
    for _ in range(max_iters):
        radial, derivative = angle.clone(), torch.ones_like(angle)
        for i in range(6):
            term = params[:,i-12,None,None] * angle.pow(2*i+2)
            radial = radial + angle*term
            derivative = derivative + (2*i+3)*term
        step = (radius-radial)/derivative
        angle = angle + torch.where(derivative.abs()>1e-6,step,step.sign()*1e-5)
    zero = (angle.abs()<1e-6) & (radius.abs()<1e-6)
    xy = torch.where(zero,point,point*(angle.tan()/radius))
    return torch.cat((xy, torch.ones_like(radius)), -1)


def fisheye624_unproject(coords: torch.Tensor, distortion_params: torch.Tensor) -> torch.Tensor:
    ray = fisheye624_unproject_helper(coords[None], distortion_params[:1])
    return ray * ray.new_tensor([1,-1,-1])
