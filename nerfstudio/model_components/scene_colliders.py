from __future__ import annotations
import torch
from torch import Tensor, nn
from jaxtyping import Float
from nerfstudio.cameras.rays import RayBundle
from nerfstudio.data.scene_box import SceneBox


class SceneCollider(nn.Module):
    def __init__(self, **kwargs) -> None:
        super().__init__()
        self.kwargs = kwargs

    def set_nears_and_fars(self, ray_bundle: RayBundle) -> RayBundle:
        raise NotImplementedError

    def forward(self, ray_bundle: RayBundle) -> RayBundle:
        return self.set_nears_and_fars(ray_bundle) if ray_bundle.nears is None or ray_bundle.fars is None else ray_bundle


class AABBBoxCollider(SceneCollider):
    def __init__(self, scene_box: SceneBox, near_plane: float = 0., **kwargs) -> None:
        super().__init__(**kwargs)
        self.scene_box, self.near_plane = scene_box, near_plane

    def _intersect_with_aabb(self, rays_o: Float[Tensor, 'num_rays 3'], rays_d: Float[Tensor, 'num_rays 3'], aabb: Float[Tensor, '2 3']):
        distances = (aabb[:, None] - rays_o[None]) * (rays_d + 1e-6).reciprocal()[None]
        near = distances.amin(0).amax(-1).clamp_min(self.near_plane if self.training else 0)
        far = torch.maximum(distances.amax(0).amin(-1), near + 1e-6)
        return near, far

    def set_nears_and_fars(self, ray_bundle: RayBundle) -> RayBundle:
        near, far = self._intersect_with_aabb(ray_bundle.origins, ray_bundle.directions, self.scene_box.aabb)
        ray_bundle.nears, ray_bundle.fars = near.unsqueeze(-1), far.unsqueeze(-1)
        return ray_bundle


def _intersect_with_sphere(rays_o: torch.Tensor, rays_d: torch.Tensor, center: torch.Tensor, radius: float = 1., near_plane: float = 0.):
    relative = rays_o - center
    a = rays_d.square().sum(-1, keepdim=True)
    half_b = (relative * rays_d).sum(-1, keepdim=True)
    discriminant = half_b.square() - a * (relative.square().sum(-1, keepdim=True) - radius ** 2)
    root = discriminant.sqrt()
    near = ((-half_b - root) / a).clamp_min(near_plane)
    far = torch.maximum((-half_b + root) / a, near + 1e-6)
    return near.nan_to_num(nan=0.), far.nan_to_num(nan=0.)


class SphereCollider(SceneCollider):
    def __init__(self, center: torch.Tensor, radius: float, near_plane: float = 0., **kwargs) -> None:
        super().__init__(**kwargs)
        self.center, self.radius, self.near_plane = center, radius, near_plane

    def set_nears_and_fars(self, ray_bundle: RayBundle) -> RayBundle:
        self.center = self.center.to(ray_bundle.origins.device)
        ray_bundle.nears, ray_bundle.fars = _intersect_with_sphere(ray_bundle.origins, ray_bundle.directions,
            self.center, self.radius, self.near_plane if self.training else 0)
        return ray_bundle


class NearFarCollider(SceneCollider):
    def __init__(self, near_plane: float, far_plane: float, reset_near_plane: bool = True, **kwargs) -> None:
        super().__init__(**kwargs)
        self.near_plane, self.far_plane, self.reset_near_plane = near_plane, far_plane, reset_near_plane

    def set_nears_and_fars(self, ray_bundle: RayBundle) -> RayBundle:
        near = self.near_plane if self.training or not self.reset_near_plane else 0
        ray_bundle.nears = torch.full_like(ray_bundle.origins[..., :1], near)
        ray_bundle.fars = torch.full_like(ray_bundle.origins[..., :1], self.far_plane)
        return ray_bundle
