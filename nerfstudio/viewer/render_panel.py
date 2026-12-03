from __future__ import annotations

import colorsys
import dataclasses
import datetime
import json
import threading
import time
from pathlib import Path
from typing import Literal, Optional, Tuple, Union

import numpy as np
import splines
import splines.quaternion
import viser
import viser.transforms as tf
from scipy import interpolate
from nerfstudio.utils.rich_utils import CONSOLE
from nerfstudio.viewer.control_panel import ControlPanel


@dataclasses.dataclass
class Keyframe:
    position: np.ndarray
    wxyz: np.ndarray
    override_fov_enabled: bool
    override_fov_rad: float
    override_time_enabled: bool
    override_time_val: float
    aspect: float
    override_transition_enabled: bool
    override_transition_sec: Optional[float]

    @staticmethod
    def from_camera(camera: viser.CameraHandle, aspect: float) -> Keyframe:
        return Keyframe(position=camera.position, wxyz=camera.wxyz, aspect=aspect,
                        override_fov_rad=camera.fov, override_fov_enabled=False,
                        override_time_enabled=False, override_time_val=0.0,
                        override_transition_enabled=False, override_transition_sec=None)


def _confirm(client, text, operation):
    with client.gui.add_modal("Confirm") as dialog:
        client.gui.add_markdown(text)
        yes = client.gui.add_button("Yes", color="red", icon=viser.Icon.TRASH)
        client.gui.add_button("Cancel").on_click(lambda _: dialog.close())

        @yes.on_click
        def accept(event):
            operation()
            dialog.close()


def _pose(position, wxyz):
    return tf.SE3.from_rotation_and_translation(tf.SO3(wxyz), position)


class CameraPath:
    def __init__(self, server: viser.ViserServer, duration_element: viser.GuiInputHandle[float], time_enabled: bool = False):
        self._server, self._duration_element = server, duration_element
        self._keyframes = {}
        self._keyframe_counter = 0
        self._spline_nodes = []
        self._camera_edit_panel = None
        self._orientation_spline = self._position_spline = self._fov_spline = None
        self._keyframes_visible = True
        self.loop, self.show_spline = False, True
        self.framerate, self.tension = 30.0, 0.5
        self.default_fov = self.default_render_time = self.default_transition_sec = 0.0
        self.time_enabled = time_enabled

    def set_keyframes_visible(self, visible: bool) -> None:
        self._keyframes_visible = visible
        for _, handle in self._keyframes.values():
            handle.visible = visible

    def add_camera(self, keyframe: Keyframe, keyframe_index: Optional[int] = None) -> None:
        index = keyframe_index
        if index is None:
            index = self._keyframe_counter
            self._keyframe_counter += 1
        scene = self._server.scene
        handle = scene.add_camera_frustum(
            f"/render_cameras/{index}", aspect=keyframe.aspect, scale=0.1, color=(200, 10, 30),
            fov=keyframe.override_fov_rad if keyframe.override_fov_enabled else self.default_fov,
            position=keyframe.position, wxyz=keyframe.wxyz, visible=self._keyframes_visible)
        scene.add_icosphere(f"/render_cameras/{index}/sphere", radius=0.03, color=(200, 10, 30))
        handle.on_click(lambda _: self._edit_keyframe(index, keyframe, handle))
        self._keyframes[index] = keyframe, handle

    def _close_editor(self):
        if self._camera_edit_panel is not None:
            self._camera_edit_panel.remove()
            self._camera_edit_panel = None

    def _edit_keyframe(self, index, frame, handle):
        self._close_editor()
        gui = self._server.gui
        with self._server.scene.add_3d_gui_container("/camera_edit_panel", position=frame.position) as editor:
            self._camera_edit_panel = editor
            use_fov = gui.add_checkbox("Override FOV", initial_value=frame.override_fov_enabled)
            fov = gui.add_slider("Override FOV (degrees)", 5.0, 175.0, step=0.1,
                                 initial_value=np.rad2deg(frame.override_fov_rad), disabled=not frame.override_fov_enabled)
            if self.time_enabled:
                use_time = gui.add_checkbox("Override Time", initial_value=frame.override_time_enabled)
                render_time = gui.add_slider("Override Time", 0.0, 1.0, step=0.01,
                                            initial_value=frame.override_time_val, disabled=not frame.override_time_enabled)

                @use_time.on_update
                def set_time_override(event):
                    frame.override_time_enabled = use_time.value
                    render_time.disabled = not use_time.value
                    self.add_camera(frame, index)

                @render_time.on_update
                def set_time(event):
                    frame.override_time_val = render_time.value
                    self.add_camera(frame, index)

            delete = gui.add_button("Delete", color="red", icon=viser.Icon.TRASH)
            go = gui.add_button("Go to")
            gui.add_button("Close").on_click(lambda _: self._close_editor())

        @use_fov.on_update
        def set_override(event):
            frame.override_fov_enabled = use_fov.value
            fov.disabled = not use_fov.value
            self.add_camera(frame, index)

        @fov.on_update
        def set_fov(event):
            frame.override_fov_rad = np.deg2rad(fov.value)
            self.add_camera(frame, index)

        @delete.on_click
        def ask_delete(event):
            assert event.client is not None

            def erase():
                selected = next((i for i, pair in self._keyframes.items() if pair[1] is handle), None)
                assert selected is not None
                del self._keyframes[selected]
                handle.remove()
                self._close_editor()
                self.update_spline()

            _confirm(event.client, "Delete keyframe?", erase)

        @go.on_click
        def go_to(event):
            assert event.client is not None
            client = event.client
            start = _pose(client.camera.position, client.camera.wxyz)
            target = _pose(frame.position, frame.wxyz) @ tf.SE3.from_translation(np.array((0.0, 0.0, -0.5)))
            delta = (start.inverse() @ target).log()
            for fraction in np.linspace(0, 1, 10):
                pose = start @ tf.SE3.exp(delta * fraction)
                with client.atomic():
                    client.camera.wxyz, client.camera.position = pose.rotation().wxyz, pose.translation()
                time.sleep(1 / 30)

    def update_aspect(self, aspect: float) -> None:
        for index, (frame, _) in self._keyframes.items():
            self.add_camera(dataclasses.replace(frame, aspect=aspect), index)

    def get_aspect(self) -> float:
        assert self._keyframes
        return next(iter(self._keyframes.values()))[0].aspect

    def reset(self) -> None:
        for _, handle in self._keyframes.values():
            handle.remove()
        self._keyframes.clear()
        self.update_spline()

    def _transition_length(self, frame):
        return (frame.override_transition_sec
                if frame.override_transition_enabled and frame.override_transition_sec is not None
                else self.default_transition_sec)

    def compute_duration(self) -> float:
        return sum((self._transition_length(frame) for index, (frame, _) in enumerate(self._keyframes.values())
                    if index or self.loop), 0.0)

    def compute_transition_times_cumsum(self) -> np.ndarray:
        frames = [pair[0] for pair in self._keyframes.values()]
        ordered = frames[1:]
        if self.loop:
            ordered.append(next(iter(self._keyframes.values()))[0])
        return np.cumsum([0.0, *(self._transition_length(frame) for frame in ordered)])

    def spline_t_from_t_sec(self, time: np.ndarray) -> np.ndarray:
        knots = self.compute_transition_times_cumsum()
        indices = np.arange(len(knots))
        if self.loop:
            x = np.r_[knots[-2] - knots[-1], knots, knots[-1] + knots[1]]
            y = np.r_[-1, indices, len(indices)]
        else:
            x, y = knots, indices
        return np.clip(interpolate.PchipInterpolator(x, y)(time), 0, indices[-1])

    def _scalar_spline(self, values):
        return splines.KochanekBartels(values, tcb=(self.tension, 0.0, 0.0),
                                      endconditions="closed" if self.loop else "natural")

    def interpolate_pose_and_fov_rad(self, normalized_t: float) -> Optional[Union[Tuple[tf.SE3, float], Tuple[tf.SE3, float, float]]]:
        if len(self._keyframes) < 2:
            return None
        frames = [pair[0] for pair in self._keyframes.values()]
        self._fov_spline = self._scalar_spline([f.override_fov_rad if f.override_fov_enabled else self.default_fov for f in frames])
        self._time_spline = self._scalar_spline([f.override_time_val if f.override_time_enabled else self.default_render_time for f in frames])
        assert self._orientation_spline is not None and self._position_spline is not None and self._fov_spline is not None
        t = float(self.spline_t_from_t_sec(np.array(normalized_t * self.compute_duration())))
        quaternion = self._orientation_spline.evaluate(t)
        assert isinstance(quaternion, splines.quaternion.UnitQuaternion)
        pose = _pose(self._position_spline.evaluate(t), np.r_[quaternion.scalar, quaternion.vector])
        result = (pose, float(self._fov_spline.evaluate(t)))
        return result + (float(self._time_spline.evaluate(t)),) if self.time_enabled else result

    def _clear_spline(self):
        for handle in self._spline_nodes:
            handle.remove()
        self._spline_nodes.clear()

    def update_spline(self) -> None:
        samples = int(self.compute_duration() * self.framerate)
        frames = [pair[0] for pair in self._keyframes.values()]
        if samples <= 0 or not self.show_spline or len(frames) < 2:
            self._clear_spline()
            return
        knots = self.compute_transition_times_cumsum()
        orientations = [splines.quaternion.UnitQuaternion.from_unit_xyzw(np.roll(f.wxyz, -1)) for f in frames]
        self._orientation_spline = splines.quaternion.KochanekBartels(
            orientations, tcb=(self.tension, 0.0, 0.0), endconditions="closed" if self.loop else "natural")
        self._position_spline = self._scalar_spline([f.position for f in frames])
        points = self._position_spline.evaluate(self.spline_t_from_t_sec(np.linspace(0, knots[-1], samples)))
        colors = np.array([colorsys.hls_to_rgb(float(hue), 0.5, 1.0) for hue in np.linspace(0, 1, len(points))])
        self._clear_spline()
        scene = self._server.scene
        self._spline_nodes.extend((
            scene.add_spline_catmull_rom("/render_camera_spline", points=points, color=(220, 220, 220),
                                         closed=self.loop, line_width=1.0, segments=len(points) + 1),
            scene.add_point_cloud("/render_camera_spline/points", points=points, colors=colors, point_size=0.04),
        ))
        for index in range(len(knots) - 1):
            midpoint = float(self.spline_t_from_t_sec((knots[index] + knots[index + 1]) / 2))
            position = self._position_spline.evaluate(midpoint)
            sphere = scene.add_icosphere(f"/render_camera_spline/transition_{index}", radius=0.04,
                                         color=(255, 0, 0), position=position)
            self._spline_nodes.append(sphere)
            sphere.on_click(lambda _, frame=frames[(index + 1) % len(frames)], pos=position: self._edit_transition(frame, pos))

    def _edit_transition(self, frame, position):
        self._close_editor()
        gui = self._server.gui
        with self._server.scene.add_3d_gui_container("/camera_edit_panel", position=position) as editor:
            self._camera_edit_panel = editor
            enabled = gui.add_checkbox("Override transition", initial_value=frame.override_transition_enabled)
            seconds = gui.add_number("Override transition (sec)", min=0.001, max=30.0, step=0.001,
                initial_value=frame.override_transition_sec if frame.override_transition_sec is not None else self.default_transition_sec,
                disabled=not enabled.value)
            gui.add_button("Close").on_click(lambda _: self._close_editor())

        @enabled.on_update
        def toggle(event):
            frame.override_transition_enabled = enabled.value
            seconds.disabled = not enabled.value
            self._duration_element.value = self.compute_duration()

        @seconds.on_update
        def change(event):
            frame.override_transition_sec = seconds.value
            self._duration_element.value = self.compute_duration()


@dataclasses.dataclass
class RenderTabState:
    preview_render: bool
    preview_fov: float
    preview_time: float
    preview_aspect: float
    preview_camera_type: Literal["Perspective", "Fisheye", "Equirectangular"]


def populate_render_tab(server: viser.ViserServer, config_path: Path, datapath: Path,
                        control_panel: Optional[ControlPanel] = None) -> RenderTabState:
    return _RenderPanel(server, config_path, datapath, control_panel).state


class _RenderPanel:
    def __init__(self, server, config_path, datapath, control_panel):
        self.server, self.config_path, self.datapath, self.control = server, config_path, datapath, control_panel
        self.state = RenderTabState(False, 0.0, 0.0, 1.0, "Perspective")
        self.transforms = []
        self.preview_camera = None
        self.backups = {}
        gui = server.gui
        self.fov = gui.add_slider("Default FOV", initial_value=75.0, min=0.1, max=175.0, step=0.01,
            hint="Field-of-view for rendering, which can also be overridden on a per-keyframe basis.")
        self.render_time = None
        if control_panel is not None and control_panel._time_enabled:
            self.render_time = gui.add_slider("Default Time", initial_value=0.0, min=0.0, max=1.0, step=0.01,
                hint="Rendering time step, which can also be overridden on a per-keyframe basis.")
            self.render_time.on_update(lambda _: setattr(self.path, "default_render_time", self.render_time.value))
        self.fov.on_update(self._fov_changed)
        self.resolution = gui.add_vector2("Resolution", initial_value=(1920, 1080), min=(50, 50), max=(10_000, 10_000), step=1,
                                         hint="Render output resolution in pixels.")
        self.resolution.on_update(self._aspect_changed)
        self.camera_type = gui.add_dropdown("Camera type", ("Perspective", "Fisheye", "Equirectangular"),
            initial_value="Perspective", hint="Camera model to render with. This is applied to all keyframes.")
        gui.add_button("Add Keyframe", icon=viser.Icon.PLUS, hint="Add a new keyframe at the current pose.").on_click(self._add)
        gui.add_button("Clear Keyframes", icon=viser.Icon.TRASH,
                       hint="Remove all keyframes from the render path.").on_click(self._clear)
        self.loop = gui.add_checkbox("Loop", False, hint="Add a segment between the first and last keyframes.")
        self.loop.on_update(self._loop_changed)
        self.tension = gui.add_slider("Spline tension", min=0.0, max=1.0, initial_value=0.0, step=0.01,
                                      hint="Tension parameter for adjusting smoothness of spline interpolation.")
        self.tension.on_update(self._tension_changed)
        self.move = gui.add_checkbox("Move keyframes", initial_value=False, hint="Toggle move handles for keyframes in the scene.")
        self.move.on_update(self._move_changed)
        self.show_frames = gui.add_checkbox("Show keyframes", initial_value=True, hint="Show keyframes in the scene.")
        self.show_frames.on_update(lambda _: self.path.set_keyframes_visible(self.show_frames.value))
        self.show_spline = gui.add_checkbox("Show spline", initial_value=True, hint="Show camera path spline in the scene.")
        self.show_spline.on_update(self._spline_changed)
        self.playback_folder = gui.add_folder("Playback")
        with self.playback_folder:
            self.play = gui.add_button("Play", icon=viser.Icon.PLAYER_PLAY)
            self.pause = gui.add_button("Pause", icon=viser.Icon.PLAYER_PAUSE, visible=False)
            self.preview = gui.add_button("Preview Render", hint="Show a preview of the render in the viewport.")
            self.exit_preview = gui.add_button("Exit Render Preview", color="red", visible=False)
            self.transition = gui.add_number("Transition (sec)", min=0.001, max=30.0, step=0.001, initial_value=2.0,
                hint="Time in seconds between each keyframe, which can also be overridden on a per-transition basis.")
            self.fps = gui.add_number("FPS", min=0.1, max=240.0, step=1e-2, initial_value=30.0)
            presets = gui.add_button_group("", ("24", "30", "60"))
            self.duration = gui.add_number("Duration (sec)", min=0.0, max=1e8, step=0.001, initial_value=0.0, disabled=True)
            presets.on_click(lambda _: setattr(self.fps, "value", float(presets.value)))
        self.transition.on_update(self._transition_changed)
        self.preview.on_click(self._start_preview)
        self.exit_preview.on_click(self._stop_preview)
        self.frame = self._new_frame_slider()
        self.duration.on_update(self._duration_changed)
        self.fps.on_update(self._duration_changed)
        self.play.on_click(self._play)
        self.pause.on_click(self._pause)
        gui.add_button("Load Path", icon=viser.Icon.FOLDER_OPEN, hint="Load an existing camera path.").on_click(self._load)
        self.name = gui.add_text("Render name", initial_value=datetime.datetime.now().strftime("%Y-%m-%d-%H-%M-%S"), hint="Name of the render")
        gui.add_button("Generate Command", color="green", icon=viser.Icon.FILE_EXPORT,
            hint="Generate the ns-render command for rendering the camera path.").on_click(self._export)
        gui.add_button("Reset Up Direction", icon=viser.Icon.ARROW_BIG_UP_LINES, color="gray",
            hint="Set the up direction of the camera orbit controls to the camera's current up direction.").on_click(self._reset_up)
        self.path = CameraPath(server, self.duration, control_panel._time_enabled if control_panel is not None else False)
        self.path.tension = self.tension.value
        self.path.default_fov = np.deg2rad(self.fov.value)
        self.path.default_transition_sec = self.transition.value

    def _aspect(self):
        return self.resolution.value[0] / self.resolution.value[1]

    def _fov_changed(self, event):
        radians = np.deg2rad(self.fov.value)
        for client in self.server.get_clients().values():
            client.camera.fov = radians
        self.path.default_fov = radians
        self._aspect_changed(event)

    def _aspect_changed(self, event):
        self.path.update_aspect(self._aspect())
        self._preview_data()

    def _add(self, event):
        assert event.client_id is not None
        self.path.add_camera(Keyframe.from_camera(self.server.get_clients()[event.client_id].camera, self._aspect()))
        self.duration.value = self.path.compute_duration()
        self.path.update_spline()

    def _remove_transforms(self):
        for handle in self.transforms:
            handle.remove()
        self.transforms.clear()

    def _clear(self, event):
        assert event.client_id is not None
        client = self.server.get_clients()[event.client_id]

        def clear():
            self.path.reset()
            self.duration.value = self.path.compute_duration()
            self._remove_transforms()

        with client.atomic():
            _confirm(client, "Clear all keyframes?", clear)

    def _loop_changed(self, event):
        self.path.loop = self.loop.value
        self.duration.value = self.path.compute_duration()

    def _tension_changed(self, event):
        self.path.tension = self.tension.value
        self.path.update_spline()

    def _spline_changed(self, event):
        self.path.show_spline = self.show_spline.value
        self.path.update_spline()

    def _move_changed(self, event):
        if not self.move.value:
            self._remove_transforms()
            return
        assert event.client is not None
        for index, (frame, frustum) in self.path._keyframes.items():
            handle = event.client.scene.add_transform_controls(f"/keyframe_move/{index}", scale=0.4,
                                                               wxyz=frame.wxyz, position=frame.position)
            self.transforms.append(handle)

            @handle.on_update
            def moved(event, frame=frame, frustum=frustum, handle=handle):
                frame.position = frustum.position = handle.position
                frame.wxyz = frustum.wxyz = handle.wxyz
                self.path.update_spline()

    def _transition_changed(self, event):
        self.path.default_transition_sec = self.transition.value
        self.duration.value = self.path.compute_duration()

    def _last_frame(self):
        return max(1, int(self.duration.value * self.fps.value) - 1)

    def _remove_preview(self):
        if self.preview_camera is not None:
            self.preview_camera.remove()
            self.preview_camera = None

    def _preview_data(self):
        if self.frame is None:
            return None
        result = self.path.interpolate_pose_and_fov_rad(self.frame.value / self._last_frame())
        if result is None:
            self._remove_preview()
            return None
        self.state.preview_fov = result[1]
        if len(result) == 3:
            self.state.preview_time = result[2]
        self.state.preview_aspect = self.path.get_aspect()
        self.state.preview_camera_type = self.camera_type.value
        return result

    def _new_frame_slider(self):
        with self.playback_folder:
            frame = self.server.gui.add_slider("Preview frame", min=0, max=self._last_frame(), step=1, initial_value=0,
                order=self.exit_preview.order + 0.01, disabled=self._last_frame() == 1)
            self.play.disabled = self.preview.disabled = frame.disabled
        frame.on_update(self._frame_changed)
        return frame

    def _frame_changed(self, event):
        result = self._preview_data()
        if result is None:
            return
        pose, fov = result[:2]
        self.preview_camera = self.server.scene.add_camera_frustum("/preview_camera", fov=fov, aspect=self._aspect(),
            scale=0.35, wxyz=pose.rotation().wxyz, position=pose.translation(), color=(10, 200, 30))
        if self.state.preview_render:
            self._set_client_poses(pose)

    def _set_client_poses(self, pose):
        for client in self.server.get_clients().values():
            client.camera.wxyz = pose.rotation().wxyz
            client.camera.position = pose.translation()

    def _start_preview(self, event):
        self.state.preview_render = True
        self.preview.visible, self.exit_preview.visible = False, True
        result = self._preview_data()
        if result is None:
            self._remove_preview()
            return
        self.server.scene.set_global_visibility(False)
        for client in self.server.get_clients().values():
            camera = client.camera
            self.backups[client.client_id] = camera.position, camera.look_at, camera.up_direction
        self._set_client_poses(result[0])

    def _stop_preview(self, event):
        self.state.preview_render = False
        self.preview.visible, self.exit_preview.visible = True, False
        for client in self.server.get_clients().values():
            if client.client_id in self.backups:
                camera = client.camera
                camera.position, camera.look_at, camera.up_direction = self.backups.pop(client.client_id)
                client.flush()
        self.server.scene.set_global_visibility(True)

    def _duration_changed(self, event):
        self._remove_preview()
        previous = self.frame
        assert previous is not None
        self.frame = self._new_frame_slider()
        previous.remove()
        self.path.framerate = self.fps.value
        self.path.update_spline()

    def _play(self, event):
        self.play.visible, self.pause.visible = False, True

        def advance():
            while not self.play.visible:
                count = int(self.fps.value * self.duration.value)
                if count > 0:
                    assert self.frame is not None
                    self.frame.value = (self.frame.value + 1) % count
                time.sleep(1 / self.fps.value)

        threading.Thread(target=advance).start()

    def _pause(self, event):
        self.play.visible, self.pause.visible = True, False

    def _reset_up(self, event):
        assert event.client is not None
        camera = event.client.camera
        camera.up_direction = tf.SO3(camera.wxyz) @ np.array((0.0, -1.0, 0.0))

    def _load(self, event):
        assert event.client is not None
        folder = self.datapath / "camera_paths"
        folder.mkdir(parents=True, exist_ok=True)
        filenames = [path.name for path in folder.glob("*.json")]
        gui = event.client.gui
        with gui.add_modal("Load Path") as dialog:
            if filenames:
                gui.add_markdown("Select existing camera path:")
                selected = gui.add_dropdown(label="Camera Path", options=filenames, initial_value=filenames[0])

                @gui.add_button("Load").on_click
                def read(event):
                    path = folder / selected.value
                    data = json.loads(path.read_text())
                    self._load_keyframes(data)
                    self.transition.value = data.get("default_transition_sec", 0.5)
                    self.name.value = path.stem
                    self.path.update_spline()
                    dialog.close()
            else:
                gui.add_markdown("No existing paths found")
            gui.add_button("Cancel").on_click(lambda _: dialog.close())

    def _load_keyframes(self, data):
        from nerfstudio.viewer.viewer import VISER_NERFSTUDIO_SCALE_RATIO
        self.path.reset()
        for item in data["keyframes"]:
            pose = tf.SE3.from_matrix(np.array(item["matrix"]).reshape(4, 4))
            rotation = pose.rotation() @ tf.SO3.from_x_radians(np.pi)
            self.path.add_camera(Keyframe(
                pose.translation() * VISER_NERFSTUDIO_SCALE_RATIO, rotation.wxyz,
                abs(item["fov"] - data.get("default_fov", 0.0)) > 1e-3, np.deg2rad(item["fov"]),
                item.get("override_time_enabled", False), item.get("render_time", None), item["aspect"],
                item.get("override_transition_enabled", None), item.get("override_transition_sec", None)))

    def _export_pose(self, pose):
        from nerfstudio.viewer.viewer import VISER_NERFSTUDIO_SCALE_RATIO
        # JSON camera matrices use model units and the OpenGL camera basis.
        return tf.SE3.from_rotation_and_translation(pose.rotation() @ tf.SO3.from_x_radians(np.pi),
                pose.translation() / VISER_NERFSTUDIO_SCALE_RATIO).as_matrix().flatten().tolist()

    def _path_data(self):
        keyframes = []
        for frame, _ in self.path._keyframes.values():
            item = dict(matrix=self._export_pose(_pose(frame.position, frame.wxyz)),
                fov=np.rad2deg(frame.override_fov_rad) if frame.override_fov_enabled else self.fov.value,
                aspect=frame.aspect, override_transition_enabled=frame.override_transition_enabled,
                override_transition_sec=frame.override_transition_sec)
            if self.render_time is not None:
                item.update(render_time=frame.override_time_val if frame.override_time_enabled else self.render_time.value,
                            override_time_enabled=frame.override_time_enabled)
            keyframes.append(item)
        data = dict(default_fov=self.fov.value)
        if self.render_time is not None:
            data["default_time"] = self.render_time.value
        data.update(default_transition_sec=self.transition.value, keyframes=keyframes,
                    camera_type=self.camera_type.value.lower(), render_height=self.resolution.value[1],
                    render_width=self.resolution.value[0], fps=self.fps.value, seconds=self.duration.value,
                    is_cycle=self.loop.value, smoothness_value=self.tension.value)
        count = int(self.duration.value * self.fps.value)
        trajectory = []
        for index in range(count):
            result = self.path.interpolate_pose_and_fov_rad(index / count)
            if result is None:
                return None
            item = dict(camera_to_world=self._export_pose(result[0]), fov=np.rad2deg(result[1]), aspect=self._aspect())
            if len(result) == 3 and result[2] is not None:
                item["render_time"] = result[2]
            trajectory.append(item)
        data["camera_path"] = trajectory
        if self.control is not None and self.control.crop_viewport:
            box = self.control.crop_obb
            angles = tf.SO3.from_matrix(box.R.numpy()).as_rpy_radians()
            color = self.control.background_color
            data["crop"] = dict(crop_center=box.T.tolist(), crop_scale=box.S.tolist(),
                crop_rot=[angles.roll, angles.pitch, angles.yaw], crop_bg_color=dict(zip(("r", "g", "b"), color)))
        return data

    def _export(self, event):
        assert event.client is not None
        data = self._path_data()
        if data is None:
            return
        filename = f"{self.name.value}.json"
        destination = self.datapath / "camera_paths" / filename
        try:
            destination.parent.mkdir(parents=True, exist_ok=True)
        except Exception:
            CONSOLE.print("[bold yellow]Warning: Failed to write the camera path to the data directory. Saving to the output directory instead.")
            destination = self.config_path.parent / "camera_paths" / filename
            destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.absolute().open("w") as stream:
            json.dump(data, stream)
        command = (f"ns-render camera-path --load-config {self.config_path} "
                   f"--camera-path-filename {destination.absolute()} "
                   f"--output-path renders/{self.datapath.name}/{self.name.value}.mp4")
        with event.client.gui.add_modal("Render Command") as dialog:
            event.client.gui.add_markdown(f"To render the trajectory, run the following from the command line:\n\n```\n{command}\n```")
            event.client.gui.add_button("Close").on_click(lambda _: dialog.close())


if __name__ == "__main__":
    populate_render_tab(viser.ViserServer(), Path("."), Path("."))
    while True:
        time.sleep(10.0)
