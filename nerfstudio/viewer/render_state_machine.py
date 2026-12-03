from __future__ import annotations

import contextlib
import threading
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, Literal, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from viser import ClientHandle
from nerfstudio.cameras.cameras import Cameras
from nerfstudio.model_components.renderers import background_color_override_context
from nerfstudio.models.splatfacto import SplatfactoModel
from nerfstudio.utils import colormaps, writer
from nerfstudio.utils.writer import GLOBAL_BUFFER, EventName, TimeWriter
from nerfstudio.viewer.utils import CameraState, get_camera
from nerfstudio.viewer_legacy.server import viewer_utils

if TYPE_CHECKING:
    from nerfstudio.viewer.viewer import Viewer

RenderStates = Literal["low_move", "low_static", "high"]
RenderActions = Literal["rerender", "move", "static", "step"]


@dataclass
class RenderAction:
    action: RenderActions
    camera_state: CameraState


class RenderStateMachine(threading.Thread):
    def __init__(self, viewer: Viewer, viser_scale_ratio: float, client: ClientHandle):
        super().__init__(daemon=True)
        self.viewer, self.client, self.viser_scale_ratio = viewer, client, viser_scale_ratio
        self.transitions = {
            "low_move": dict(rerender="low_move", move="low_move", static="low_static", step="low_move"),
            "low_static": dict(rerender="low_static", move="low_move", static="high", step="high"),
            "high": dict(rerender="low_static", move="low_move", static="high", step="high"),
        }
        self.state = "low_static"
        self.next_action = None
        self.interrupt_render_flag = False
        self.render_trigger = threading.Event()
        self.target_fps = 30
        self.output_keys = {}
        self.running = True

    def action(self, action: RenderAction):
        pending = self.next_action
        if pending is not None:
            if action.action == "step" and (self.state == "low_move" or pending.action in ("move", "rerender")):
                return
            if pending.action != "rerender":
                if pending.action == "move" and action.action == "static":
                    return
                self.next_action = action
        else:
            self.next_action = action
        if self.state == "high" and self.next_action.action in ("move", "rerender"):
            self.interrupt_render_flag = True
        self.render_trigger.set()

    def _render_img(self, camera_state: CameraState):
        panel, model = self.viewer.control_panel, self.viewer.get_model()
        region = panel.crop_obb if panel.crop_viewport else None
        if self.viewer.include_time and not self.viewer.render_tab_state.preview_render:
            camera_state.time = panel.time
        camera = get_camera(camera_state, *self._calculate_image_res(camera_state.aspect)).to(model.device)
        assert isinstance(camera, Cameras)
        assert camera is not None, "render called before viewer connected"
        gaussian = isinstance(model, SplatfactoModel)
        with TimeWriter(None, None, write=False) as timer:
            lock = self.viewer.train_lock
            with lock if lock is not None else contextlib.nullcontext():
                rgb = panel.background_color
                if gaussian:
                    model.set_background(torch.tensor([v / 255 for v in rgb], device=model.device))
                restore_training = model.training
                model.eval()
                try:
                    background = contextlib.nullcontext()
                    if panel.crop_viewport:
                        values = [0.0, 0.0, 0.0] if rgb is None else [v / 255 for v in rgb]
                        background = background_color_override_context(torch.tensor(values, device=model.device))
                    with background, torch.no_grad(), viewer_utils.SetTrace(self.check_interrupt):
                        result = model.get_outputs_for_camera(camera, obb_box=region)
                finally:
                    if restore_training:
                        model.train()
            rays = (camera.height * camera.width).item()
            if panel.layer_depth:
                depth = result["depth"]
                if gaussian:
                    assert depth.ndim == 3 and depth.shape[-1] == 1
                    h, w = depth.shape[:2]
                    limit = 512 if self.state == "high" else 128
                    scale = min(limit**2 / max(1, h * w), 1.0)
                    result["gl_z_buf_depth"] = F.interpolate(
                        depth[..., 0][None, None], size=(int(h * scale), int(w * scale)), mode="bilinear"
                    )[0, 0, ..., None]
                else:
                    directions = camera.generate_rays(camera_indices=0, obb_box=region).directions
                    positions = directions * depth
                    rotation = camera.camera_to_worlds[0, :3, :3]
                    # Viewer compositing uses positive depth along the camera's negative Z axis.
                    result["gl_z_buf_depth"] = -(positions.reshape(-1, 3) @ rotation).reshape(directions.shape)[..., 2:3]
        if writer.is_initialized() and timer.duration != 0:
            writer.put_time(name=EventName.VIS_RAYS_PER_SEC, duration=rays / timer.duration,
                            step=self.viewer.step, avg_over_steps=True)
        return result

    def run(self):
        while self.running:
            if not self.viewer.ready:
                time.sleep(0.1)
                continue
            if not self.render_trigger.wait(0.2):
                self.action(RenderAction("static", self.viewer.get_camera_state(self.client)))
            queued = self.next_action
            self.render_trigger.clear()
            if queued is None:
                continue
            self.next_action = None
            if (self.state, queued.action) == ("high", "static"):
                continue
            self.state = self.transitions[self.state][queued.action]
            try:
                output = self._render_img(queued.camera_state)
            except viewer_utils.IOChangeException:
                continue
            self._send_output_to_viewer(output, static_render=queued.action in ("static", "step"))

    def check_interrupt(self, frame, event, arg):
        if self.interrupt_render_flag and event == "line":
            self.interrupt_render_flag = False
            raise viewer_utils.IOChangeException
        return self.check_interrupt

    def _send_output_to_viewer(self, outputs: Dict[str, Any], static_render: bool = True):
        panel = self.viewer.control_panel
        if set(outputs) != self.output_keys:
            self.output_keys = set(outputs)
            panel.update_output_options(list(outputs))
        first = outputs[panel.output_render]
        self.viewer.update_colormap_options(dimensions=first.shape[-1], dtype=first.dtype)
        rgb = colormaps.apply_colormap(image=outputs[panel.output_render], colormap_options=panel.colormap_options)
        if panel.split:
            second = outputs[panel.split_output_render]
            self.viewer.update_split_colormap_options(dimensions=second.shape[-1], dtype=second.dtype)
            other = colormaps.apply_colormap(image=outputs[panel.split_output_render], colormap_options=panel.split_colormap_options)
            boundary = min(int(panel.split_percentage * rgb.shape[1]), rgb.shape[1] - 1)
            rgb = torch.cat((rgb[:, :boundary], other[:, boundary:]), dim=1)
            rgb[:, boundary] = rgb.new_tensor((0.133, 0.157, 0.192))
        image = (255 * rgb).to(torch.uint8).cpu().numpy()
        assert image.shape[-1] == 3
        h, w = image.shape[:2]
        aspect = self.client.camera.aspect
        left = int(max(0, (aspect * h - w) // 2))
        top = int(max(0, (w / aspect - h) // 2))
        if max(left, top) > 5:
            image = np.pad(image, ((top, top), (left, left), (0, 0)), mode="constant", constant_values=0)
        depth = outputs.get("gl_z_buf_depth")
        if depth is not None:
            depth = depth.cpu().numpy() * self.viser_scale_ratio
        quality = self.viewer.config.jpeg_quality if static_render else (75 if self.viewer.render_tab_state.preview_render else 40)
        self.client.scene.set_background_image(image, format=self.viewer.config.image_format, jpeg_quality=quality, depth=depth)
        self.viewer.stats_markdown.content = self.viewer.make_stats_markdown(None, f"{image.shape[1]}x{image.shape[0]}px")

    def _calculate_image_res(self, aspect_ratio: float) -> Tuple[int, int]:
        bound = self.viewer.control_panel.max_res
        height = bound
        if self.state in ("low_move", "low_static"):
            throughput = 100000
            if writer.is_initialized() and EventName.VIS_RAYS_PER_SEC.value in GLOBAL_BUFFER["events"]:
                throughput = GLOBAL_BUFFER["events"][EventName.VIS_RAYS_PER_SEC.value]["avg"]
            height = max(30, min(bound, int(round((throughput / self.target_fps / aspect_ratio) ** 0.5, -1))))
        elif self.state != "high":
            raise ValueError(f"Invalid state: {self.state}")
        width = int(height * aspect_ratio)
        return (int(bound / aspect_ratio), bound) if width > bound else (height, width)
