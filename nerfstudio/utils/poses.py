import torch
from torch import Tensor
from jaxtyping import Float


def to4x4(pose: Float[Tensor, '*batch 3 4']) -> Float[Tensor, '*batch 4 4']:
    row = pose.new_zeros((*pose.shape[:-2], 1, 4))
    row[..., 0, 3] = 1
    return torch.cat((pose, row), -2)


def inverse(pose: Float[Tensor, '*batch 3 4']) -> Float[Tensor, '*batch 3 4']:
    rotation = pose[..., :3].transpose(-1, -2)
    return torch.cat((rotation, -(rotation @ pose[..., 3:])), dim=-1)


def multiply(pose_a: Float[Tensor, '*batch 3 4'], pose_b: Float[Tensor, '*batch 3 4']) -> Float[Tensor, '*batch 3 4']:
    return (to4x4(pose_a) @ to4x4(pose_b))[..., :3, :]


def normalize(poses: Float[Tensor, '*batch 3 4']) -> Float[Tensor, '*batch 3 4']:
    result = poses.clone()
    result[..., :3, 3] /= torch.max(torch.abs(poses[..., :3, 3]))
    return result
