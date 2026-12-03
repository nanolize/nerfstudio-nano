import itertools
import math
from dataclasses import dataclass
from typing import Tuple
import torch
from torch import Tensor
from jaxtyping import Float


@dataclass
class Gaussians:
    mean: Tensor
    cov: Tensor


def compute_3d_gaussian(directions, means, dir_variance, radius_variance):
    outer = directions.unsqueeze(-1) @ directions.unsqueeze(-2)
    length2 = directions.square().sum(-1, keepdim=True).clamp_min(1e-10)
    perpendicular = torch.eye(3, device=directions.device) - outer / length2.unsqueeze(-1)
    return Gaussians(means, outer * dir_variance.unsqueeze(-1) + perpendicular * radius_variance.unsqueeze(-1))


def cylinder_to_gaussian(origins, directions, starts, ends, radius):
    return compute_3d_gaussian(directions, origins + (starts + ends) * directions * .5, (ends - starts).square() / 12, radius.square() * .25)


def conical_frustum_to_gaussian(origins, directions, starts, ends, radius):
    midpoint, half = .5 * (starts + ends), .5 * (ends - starts)
    m2, h2 = midpoint.square(), half.square()
    denom = 3 * m2 + h2
    center = midpoint * (1 + 2 * h2 / denom)
    axial = h2 / 3 - (4 / 15) * h2.square() * (12 * m2 - h2) / denom.square()
    radial = radius.square() * (m2 / 4 + 5 * h2 / 12 - 4 * h2.square() / (15 * denom))
    return compute_3d_gaussian(directions, origins + directions * center, axial, radial)


def expected_sin(x_means: torch.Tensor, x_vars: torch.Tensor) -> torch.Tensor:
    return x_means.sin() * (-x_vars / 2).exp()


def intersect_aabb(origins: torch.Tensor, directions: torch.Tensor, aabb: torch.Tensor, max_bound: float=10000000000.0, invalid_value: float=10000000000.0) -> Tuple[torch.Tensor, torch.Tensor]:
    intervals = (aabb.reshape(2, 3).unsqueeze(1) - origins) / directions
    enter = intervals.amin(0).amax(-1).clamp(0, max_bound)
    leave = intervals.amax(0).amin(-1).clamp(0, max_bound)
    misses = leave <= enter
    return enter.masked_fill(misses, invalid_value), leave.masked_fill(misses, invalid_value)


def intersect_obb(origins, directions, obb, max_bound=1e10, invalid_value=1e10):
    transform = torch.eye(4, device=origins.device, dtype=origins.dtype)
    transform[:3, :3], transform[:3, 3] = obb.R, obb.T
    inv = transform.inverse()
    local_o = origins @ inv[:3, :3].T + inv[:3, 3]
    local_d = directions @ inv[:3, :3].T
    extent = obb.S.to(origins.device) / 2
    return intersect_aabb(local_o, local_d, torch.cat((-extent, extent)), max_bound, invalid_value)


def safe_normalize(vectors, eps=1e-10):
    return vectors / (vectors.norm(dim=-1, keepdim=True) + eps)


def masked_reduction(input_tensor, mask, reduction_type):
    if reduction_type == 'batch':
        count = mask.sum()
        return input_tensor.sum() / count if count != 0 else torch.tensor(0, device=input_tensor.device)
    if reduction_type == 'image':
        indices = mask.nonzero()
        input_tensor[indices] /= mask[indices]
        return input_tensor.mean()
    return input_tensor


def normalized_depth_scale_and_shift(prediction, target, mask):
    moments = [(mask * x).sum((1, 2)) for x in (prediction.square(), prediction, torch.ones_like(prediction), prediction * target, target)]
    aa, ab, bb, ay, by = moments
    det = aa * bb - ab.square()
    good = det != 0
    scale, shift = torch.zeros_like(ay), torch.zeros_like(by)
    scale[good] = ((bb * ay - ab * by) / det)[good]
    shift[good] = ((aa * by - ab * ay) / det)[good]
    return scale, shift


def columnwise_squared_l2_distance(x, y):
    return x.square().sum(0)[:, None] + y.square().sum(0)[None, :] - 2 * (x.T @ y)


def _compute_tesselation_weights(v):
    if v < 1:
        raise ValueError(f'v {v} must be >= 1')
    return torch.tensor([(a, b, v-a-b) for a in range(v+1) for b in range(v-a+1)], dtype=torch.float32) / v


def _tesselate_geodesic(vertices, faces, v, eps=1e-4):
    points = (_compute_tesselation_weights(v)[None] @ vertices[faces]).reshape(-1, 3)
    points = points / points.norm(dim=-1, keepdim=True)
    distance = columnwise_squared_l2_distance(points.T, points.T)
    first = (distance <= eps).to(torch.int32).argmax(-1).unique()
    return points[first]


def generate_polyhedron_basis(basis_shape, angular_tesselation, remove_symmetries=True, eps=1e-4):
    if basis_shape == 'icosahedron':
        phi = (1 + math.sqrt(5)) / 2
        vertices = torch.tensor([(-1,0,phi),(1,0,phi),(-1,0,-phi),(1,0,-phi),(0,phi,1),(0,phi,-1),(0,-phi,1),(0,-phi,-1),(phi,1,0),(-phi,1,0),(phi,-1,0),(-phi,-1,0)]) / math.sqrt(phi+2)
        faces = torch.tensor([(0,4,1),(0,9,4),(9,5,4),(4,5,8),(4,8,1),(8,10,1),(8,3,10),(5,3,8),(5,2,3),(2,7,3),(7,10,3),(7,6,10),(7,11,6),(11,0,6),(0,1,6),(6,1,10),(9,0,11),(9,11,2),(9,2,5),(7,2,11)])
    elif basis_shape == 'octahedron':
        vertices = torch.eye(3).flip(0).repeat_interleave(2, 0) * torch.tensor([-1,1]).repeat(3)[:, None]
        corners = torch.tensor(list(itertools.product((-1.,1.), repeat=3)))
        pair = (columnwise_squared_l2_distance(corners.T, vertices.T) == 2).nonzero()
        faces = pair[:, 1].reshape(3, -1).T.sort(1).values
    points = _tesselate_geodesic(vertices, faces, angular_tesselation)
    if remove_symmetries:
        matches = columnwise_squared_l2_distance(points.T, -points.T) < eps
        points = points[matches.triu().any(1)]
    return points.flip(-1)


def random_quat_tensor(N: int):
    a, b, c = torch.rand(N), torch.rand(N) * (2 * math.pi), torch.rand(N) * (2 * math.pi)
    return torch.stack(((1-a).sqrt()*b.sin(), (1-a).sqrt()*b.cos(), a.sqrt()*c.sin(), a.sqrt()*c.cos()), -1)


def k_nearest_sklearn(x, k, metric='euclidean'):
    from sklearn.neighbors import NearestNeighbors
    data = x.cpu().numpy()
    distance, index = NearestNeighbors(n_neighbors=k+1, metric=metric).fit(data).kneighbors(data)
    return torch.as_tensor(distance[:, 1:], dtype=torch.float32), torch.as_tensor(index[:, 1:], dtype=torch.int64)
