import torch
from torch import Tensor
from jaxtyping import Float


def _skew(vector):
    x,y,z = vector.unbind(-1)
    zero = torch.zeros_like(x)
    return torch.stack((zero,-z,y,z,zero,-x,-y,x,zero),-1).reshape(-1,3,3)


def exp_map_SO3xR3(tangent_vector: Float[Tensor, 'b 6']) -> Float[Tensor, 'b 3 4']:
    angular = tangent_vector[:,3:]
    angle = angular.square().sum(-1).clamp_min(1e-4).sqrt()[:,None,None]
    cross = _skew(angular)
    rotation = torch.eye(3,device=angular.device,dtype=angular.dtype) + cross*(angle.sin()/angle) + (cross @ cross)*((1-angle.cos())/angle.square())
    return torch.cat((rotation,tangent_vector[:,:3,None]),-1)


def exp_map_SE3(tangent_vector: Float[Tensor, 'b 6']) -> Float[Tensor, 'b 3 4']:
    linear, angular = tangent_vector[:,:3,None], tangent_vector[:,3:,None]
    angle = angular.norm(dim=1,keepdim=True)
    squared = angle.square()
    small = angle < .01
    safe = torch.where(small,torch.ones_like(angle),angle)
    cosine = torch.where(small,8/(4+squared)-1,angle.cos())
    sinc = torch.where(small,(cosine+1)/2,angle.sin()/safe)
    cosc = torch.where(small,sinc/2,(1-cosine)/safe.square())
    cross = _skew(angular[...,0])
    outer = angular @ angular.transpose(-1,-2)
    rotation = cosine*torch.eye(3,device=angular.device,dtype=angular.dtype) + sinc*cross + cosc*outer
    sinc = torch.where(small,1-squared/6,sinc)
    cosc = torch.where(small,.5-squared/24,cosc)
    third = torch.where(small,1/6-squared/120,(angle-angle.sin())/safe.pow(3))
    translation = sinc*linear + cosc*(cross @ linear) + third*(outer @ linear)
    return torch.cat((rotation,translation),-1)
