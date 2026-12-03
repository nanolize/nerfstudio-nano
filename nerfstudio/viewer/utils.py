from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import Any, List, Literal, Optional, Tuple, Type, Union

import numpy as np
import torch
from jaxtyping import Float
from torch import nn
from nerfstudio.cameras.cameras import Cameras, CameraType
from nerfstudio.data.scene_box import SceneBox
from nerfstudio.models.base_model import Model


@dataclass
class CameraState:
    fov: float
    aspect: float
    c2w: Float[torch.Tensor, "3 4"]
    camera_type: Literal[CameraType.PERSPECTIVE, CameraType.EQUIRECTANGULAR, CameraType.FISHEYE]
    time: float = 0.0
    idx: int = 0


def get_camera(camera_state: CameraState, image_height: int, image_width: Optional[Union[int, float]] = None) -> Cameras:
    width = camera_state.aspect * image_height if image_width is None else image_width
    focal = torch.tensor(image_height / (2 * np.tan(camera_state.fov / 2)), dtype=torch.float32)
    panoramic = camera_state.camera_type is CameraType.EQUIRECTANGULAR
    return Cameras(
        camera_to_worlds=camera_state.c2w.float().unsqueeze(0),
        fx=float(width / 2) if panoramic else focal,
        fy=float(image_height) if panoramic else focal,
        cx=width / 2, cy=image_height / 2,
        camera_type=camera_state.camera_type,
        times=torch.tensor([camera_state.time], dtype=torch.float32),
        metadata={"cam_idx": camera_state.idx},
    )


def update_render_aabb(crop_viewport: bool, crop_min: Tuple[float, float, float], crop_max: Tuple[float, float, float], model: Model):
    if not crop_viewport:
        model.render_aabb = None
        return
    bounds = torch.tensor((crop_min, crop_max), dtype=torch.float32)
    if isinstance(model.render_aabb, SceneBox):
        model.render_aabb.aabb[:] = bounds
    else:
        model.render_aabb = SceneBox(aabb=bounds)


def parse_object(obj: Any, type_check: Type[Any], tree_stub: str) -> List[Tuple[str, Any]]:
    found = []

    def walk(current, prefix, ancestors):
        if not hasattr(current, "__dict__"):
            return
        # Avoid evaluating cached properties, including model properties that allocate GPU memory.
        attributes = [(name, getattr(current, name)) for name in dir(current)
                      if not isinstance(getattr(type(current), name, None), cached_property)]
        for name, value in attributes:
            if name.startswith("_"):
                continue
            path = prefix + "/" + name
            if isinstance(value, type_check):
                for index, (old_path, old_value) in enumerate(found):
                    if old_value == value:
                        if path.count("/") < old_path.count("/"):
                            found[index] = (path, value)
                        break
                else:
                    found.append((path, value))
            elif isinstance(value, nn.Module) and id(value) not in ancestors:
                walk(value, path, ancestors | {id(value)})

    walk(obj, tree_stub, {id(obj)})
    return found


def client_camera_state(client, scale):
    import viser.transforms as transforms
    rotation = transforms.SO3(client.camera.wxyz) @ transforms.SO3.from_x_radians(np.pi)
    matrix = torch.empty((3, 4), dtype=torch.float64)
    matrix[:, :3] = torch.as_tensor(rotation.as_matrix())
    matrix[:, 3] = torch.as_tensor(client.camera.position, dtype=torch.float64) / scale
    return CameraState(client.camera.fov, client.camera.aspect, matrix, CameraType.PERSPECTIVE)
