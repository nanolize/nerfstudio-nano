from collections import defaultdict
from typing import Callable, List, Tuple, get_args

import numpy as np
import torch
import viser
import viser.transforms as vtf
from viser import ViserServer
from nerfstudio.data.scene_box import OrientedBox
from nerfstudio.utils.colormaps import ColormapOptions, Colormaps
from nerfstudio.viewer.viewer_elements import (
    ViewerButtonGroup, ViewerCheckbox, ViewerDropdown, ViewerElement,
    ViewerNumber, ViewerRGB, ViewerSlider, ViewerVec3,
)


class ControlPanel:
    def __init__(self, server: ViserServer, time_enabled: bool, scale_ratio: float,
                 rerender_cb: Callable[[], None], update_output_cb: Callable,
                 update_split_output_cb: Callable, default_composite_depth: bool = True):
        self.server = server
        self.viser_scale_ratio = scale_ratio
        self.default_composite_depth = default_composite_depth
        self._elements_by_tag = defaultdict(list)
        self._time_enabled = time_enabled
        redraw = lambda element: rerender_cb()

        def change_output(callback):
            def changed(element):
                self.update_control_panel()
                callback(element)
                rerender_cb()
            return changed

        def toggle(element):
            self.update_control_panel()
            rerender_cb()

        self._train_speed = ViewerButtonGroup("Train Speed", "Mid", ["Slow", "Mid", "Fast"], cb_hook=lambda _: self._train_speed_cb())
        self._train_util = ViewerSlider("Train Util", 0.85, 0.0, 1, 0.05,
            hint="Target training utilization, 0.0 is slow, 1.0 is fast. Doesn't affect final render quality")
        self._output_render = ViewerDropdown("Output type", "not set", ["not set"],
            cb_hook=change_output(update_output_cb), hint="The output to render")
        self._split_output_render = ViewerDropdown("Output render split", "not set", ["not set"],
            cb_hook=change_output(update_split_output_cb), hint="The second output")

        def color_controls(second=False):
            suffix = " " if second else ""
            extra = " of the second output" if second else ""
            return (
                ViewerDropdown("Colormap" + suffix, "default", ["default"], cb_hook=redraw,
                               hint="Colormap of the second output" if second else "The colormap to use"),
                ViewerCheckbox("Invert" + suffix, False, cb_hook=redraw, hint="Invert the colormap" + extra),
                ViewerCheckbox("Normalize" + suffix, True, cb_hook=redraw, hint="Normalize the colormap" + extra),
                ViewerNumber("Min" + suffix, 0.0, cb_hook=redraw, hint="Min value of the colormap" + extra),
                ViewerNumber("Max" + suffix, 1.0, cb_hook=redraw, hint="Max value of the colormap" + extra),
            )

        self._colormap, self._invert, self._normalize, self._min, self._max = color_controls()
        self._split_colormap, self._split_invert, self._split_normalize, self._split_min, self._split_max = color_controls(True)
        self._split = ViewerCheckbox("Enable", False, cb_hook=toggle, hint="Render two outputs")
        self._split_percentage = ViewerSlider("Split percentage", 0.5, 0.0, 1.0, 0.01, cb_hook=redraw, hint="Where to split")
        self._max_res = ViewerSlider("Max res", 512, 64, 2048, 100, cb_hook=redraw, hint="Maximum resolution to render in viewport")
        self._layer_depth = ViewerCheckbox("Composite depth", default_composite_depth, cb_hook=redraw,
                                           hint="Allow NeRF to occlude 3D browser objects")
        self._crop_viewport = ViewerCheckbox("Enable ", False, cb_hook=toggle, hint="Crop the scene to a specified box")
        self._background_color = ViewerRGB("Background color", (38, 42, 55), cb_hook=redraw, hint="Color of the background")
        self._crop_handle = server.scene.add_transform_controls("Crop", depth_test=False, line_width=4.0)

        def center_changed(element):
            rerender_cb()
            self._crop_handle.position = tuple(scale_ratio * x for x in element.value)

        def rotation_changed(element):
            rerender_cb()
            self._crop_handle.wxyz = vtf.SO3.from_rpy_radians(*element.value).wxyz

        self._crop_center = ViewerVec3("Crop center", (0.0, 0.0, 0.0), step=0.01,
                                      cb_hook=center_changed, hint="Center of the crop box")
        self._crop_rot = ViewerVec3("Crop rotation", (0.0, 0.0, 0.0), step=0.01,
                                   cb_hook=rotation_changed, hint="Rotation of the crop box")
        self._crop_scale = ViewerVec3("Crop scale", (1.0, 1.0, 1.0), step=0.01, cb_hook=redraw, hint="Size of the crop box.")

        @self._crop_handle.on_update
        def crop_moved(event):
            self._crop_center.value = tuple(x / scale_ratio for x in self._crop_handle.position)
            angles = vtf.SO3(self._crop_handle.wxyz).as_rpy_radians()
            self._crop_rot.value = tuple(float(x) for x in (angles.roll, angles.pitch, angles.yaw))

        self._time = ViewerSlider("Time", 0.0, 0.0, 1.0, 0.01, cb_hook=redraw, hint="Time to render")
        for element in (self._train_speed, self._train_util):
            self.add_element(element)
        with server.gui.add_folder("Render Options"):
            for element in (self._max_res, self._output_render, self._colormap, self._layer_depth):
                self.add_element(element)
            for element in (self._invert, self._normalize, self._min, self._max):
                self.add_element(element, ("colormap",))
        with server.gui.add_folder("Split Screen"):
            self.add_element(self._split)
            for element in (self._split_percentage, self._split_output_render, self._split_colormap):
                self.add_element(element, ("split",))
            for element in (self._split_invert, self._split_normalize, self._split_min, self._split_max):
                self.add_element(element, ("split_colormap",))
        with server.gui.add_folder("Crop Viewport"):
            self.add_element(self._crop_viewport)
            for element in (self._background_color, self._crop_center, self._crop_scale, self._crop_rot):
                self.add_element(element, ("crop",))
        self.add_element(self._time, ("time",))
        self._reset_camera = server.gui.add_button(label="Reset Up Direction", color="gray", icon=viser.Icon.ARROW_BIG_UP_LINES,
            hint="Set the up direction of the camera orbit controls to the camera's current up direction.")
        self._reset_camera.on_click(self._reset_camera_cb)

    def _train_speed_cb(self) -> None:
        presets = {"Slow": (0.5, 1024), "Mid": (0.85, 512), "Fast": (0.95, 256)}
        if self._train_speed.value in presets:
            self._train_util.value, self._max_res.value = presets[self._train_speed.value]

    def _reset_camera_cb(self, _) -> None:
        for connected in self.server.get_clients().values():
            connected.camera.up_direction = vtf.SO3(connected.camera.wxyz) @ np.array((0.0, -1.0, 0.0))

    def add_element(self, e: ViewerElement, additional_tags: Tuple[str, ...] = ()) -> None:
        for tag in ("all", *additional_tags):
            self._elements_by_tag[tag].append(e)
        e.install(self.server)

    def update_output_options(self, new_options: List[str]):
        for dropdown in (self._output_render, self._split_output_render):
            dropdown.set_options(new_options)
        self._split_output_render.value = new_options[-1]

    def update_control_panel(self) -> None:
        self._colormap.set_disabled(self.output_render == "rgb")
        self._split_colormap.set_disabled(self.split_output_render == "rgb")
        for tag, hidden in (("colormap", self.output_render == "rgb"),
                            ("split_colormap", not self.split or self.split_output_render == "rgb"),
                            ("crop", not self.crop_viewport), ("split", not self.split)):
            for element in self._elements_by_tag[tag]:
                element.set_hidden(hidden)
        self._time.set_hidden(not self._time_enabled)
        self._crop_handle.visible = self.crop_viewport

    def update_colormap_options(self, dimensions: int, dtype: type) -> None:
        self._colormap.set_options(_get_colormap_options(dimensions, dtype))

    def update_split_colormap_options(self, dimensions: int, dtype: type) -> None:
        self._split_colormap.set_options(_get_colormap_options(dimensions, dtype))

    @property
    def output_render(self) -> str:
        return self._output_render.value

    @property
    def split_output_render(self) -> str:
        return self._split_output_render.value

    @property
    def split(self) -> bool:
        return self._split.value

    @property
    def split_percentage(self) -> float:
        return self._split_percentage.value

    @property
    def train_util(self) -> float:
        return self._train_util.value

    @property
    def max_res(self) -> int:
        return self._max_res.value

    @property
    def crop_viewport(self) -> bool:
        return self._crop_viewport.value

    @crop_viewport.setter
    def crop_viewport(self, value: bool):
        self._crop_viewport.value = value

    @property
    def crop_obb(self):
        return OrientedBox(torch.tensor(vtf.SO3.from_rpy_radians(*self._crop_rot.value).as_matrix()),
                           torch.tensor(self._crop_center.value), torch.tensor(self._crop_scale.value))

    @property
    def background_color(self) -> Tuple[int, int, int]:
        return self._background_color.value

    @background_color.setter
    def background_color(self, value: Tuple[int, int, int]):
        self._background_color.value = value

    @property
    def time(self) -> float:
        return self._time.value

    @time.setter
    def time(self, value: float):
        self._time.value = value

    @property
    def colormap_options(self) -> ColormapOptions:
        return self._color_options(self._colormap, self._normalize, self._min, self._max, self._invert)

    @property
    def split_colormap_options(self) -> ColormapOptions:
        return self._color_options(self._split_colormap, self._split_normalize, self._split_min, self._split_max, self._split_invert)

    @staticmethod
    def _color_options(color, normalize, lower, upper, invert):
        return ColormapOptions(colormap=color.value, normalize=normalize.value,
                               colormap_min=lower.value, colormap_max=upper.value, invert=invert.value)

    @property
    def layer_depth(self):
        return self._layer_depth.value


def _get_colormap_options(dimensions: int, dtype: type) -> List[Colormaps]:
    if dimensions > 3:
        return ["pca"]
    if dimensions == 3:
        return ["default"]
    if dimensions == 1 and dtype in (torch.float64, torch.float32, torch.float16, torch.bfloat16):
        return [name for name in get_args(Colormaps) if name not in {"default", "pca"}]
    return []
