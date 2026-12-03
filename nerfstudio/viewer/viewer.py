from __future__ import annotations

import contextlib
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Literal, Optional

import numpy as np
import torch
import viser
import viser.theme
import viser.transforms as vtf
from typing_extensions import assert_never
from nerfstudio.cameras.camera_optimizers import CameraOptimizer
from nerfstudio.cameras.cameras import CameraType
from nerfstudio.configs import base_config as cfg
from nerfstudio.data.datasets.base_dataset import InputDataset
from nerfstudio.models.base_model import Model
from nerfstudio.models.splatfacto import SplatfactoModel
from nerfstudio.pipelines.base_pipeline import Pipeline
from nerfstudio.utils.decorators import check_main_thread, decorate_all
from nerfstudio.utils.writer import GLOBAL_BUFFER, EventName
from nerfstudio.viewer.control_panel import ControlPanel
from nerfstudio.viewer.export_panel import populate_export_tab
from nerfstudio.viewer.render_panel import populate_render_tab
from nerfstudio.viewer.render_state_machine import RenderAction, RenderStateMachine
from nerfstudio.viewer.utils import CameraState, client_camera_state, parse_object
from nerfstudio.viewer.viewer_elements import ViewerControl, ViewerElement
from nerfstudio.viewer_legacy.server import viewer_utils

if TYPE_CHECKING:
    from nerfstudio.engine.trainer import Trainer

VISER_NERFSTUDIO_SCALE_RATIO: float = 10.0


def _theme(server):
    theme = viser.theme
    buttons = tuple(theme.TitlebarButton(text=text, icon=icon, href=url) for text, icon, url in (
        ("Getting Started", None, "https://nerf.studio"),
        ("Github", "GitHub", "https://github.com/nerfstudio-project/nerfstudio"),
        ("Documentation", "Description", "https://docs.nerf.studio"),
    ))
    logo = theme.TitlebarImage(image_url_light="https://docs.nerf.studio/_static/imgs/logo.png",
        image_url_dark="https://docs.nerf.studio/_static/imgs/logo-dark.png",
        image_alt="NerfStudio Logo", href="https://docs.nerf.studio/")
    server.gui.configure_theme(titlebar_content=theme.TitlebarConfig(buttons=buttons, image=logo),
                               control_layout="collapsible", dark_mode=True, brand_color=(255, 211, 105))


@decorate_all([check_main_thread])
class Viewer:
    viewer_info: List[str]
    viser_server: viser.ViserServer

    def __init__(self, config: cfg.ViewerConfig, log_filename: Path, datapath: Path, pipeline: Pipeline,
                 trainer: Optional[Trainer] = None, train_lock: Optional[threading.Lock] = None, share: bool = False):
        self.ready = False
        self.config, self.pipeline, self.trainer, self.train_lock = config, pipeline, trainer, train_lock
        self.log_filename = log_filename
        self.datapath = datapath.parent if datapath.is_file() else datapath
        self.include_time = pipeline.datamanager.includes_time
        self.step = self.last_step = self.last_move_time = self.current_camera_idx = 0
        self.output_type_changed = self.output_split_type_changed = True
        self.train_btn_state = "training" if trainer is None else trainer.training_state
        self._prev_train_state = self.train_btn_state
        port = config.websocket_port
        if port is None:
            port = viewer_utils.get_free_port(default_port=config.websocket_port_default)
        log_filename.parent.mkdir(exist_ok=True)
        self.viser_server = viser.ViserServer(host=config.websocket_host, port=port)
        server = self.viser_server
        url = server.request_share_url() if share else None
        if share and url is None:
            print("Couldn't make share URL!")
        if url is not None:
            banner = f"Viewer at: http://localhost:{port} or {url}"
        elif config.websocket_host == "0.0.0.0":
            banner = f"Viewer running locally at: http://localhost:{port} (listening on 0.0.0.0)"
        else:
            banner = f"Viewer running locally at: http://{config.websocket_host}:{port}"
        self.viewer_info = [banner]
        _theme(server)
        self.render_statemachines: Dict[int, RenderStateMachine] = {}
        server.on_client_disconnect(self.handle_disconnect)
        server.on_client_connect(self.handle_new_client)
        self._header()
        tabs = server.gui.add_tab_group()
        control = tabs.add_tab("Control", viser.Icon.SETTINGS)
        with control:
            self.control_panel = ControlPanel(server, self.include_time, VISER_NERFSTUDIO_SCALE_RATIO,
                self._trigger_rerender, self._output_type_change, self._output_split_type_change,
                default_composite_depth=config.default_composite_depth)
        path = log_filename.parent / "config.yml"
        with tabs.add_tab("Render", viser.Icon.CAMERA):
            self.render_tab_state = populate_render_tab(server, path, self.datapath, self.control_panel)
        with tabs.add_tab("Export", viser.Icon.PACKAGE_EXPORT):
            populate_export_tab(server, self.control_panel, path, pipeline.model)
        with control:
            self._custom_controls()
        if isinstance(pipeline.model, SplatfactoModel):
            server.scene.add_point_cloud("/gaussian_splatting_initial_points",
                points=pipeline.model.means.numpy(force=True) * VISER_NERFSTUDIO_SCALE_RATIO,
                colors=(255, 0, 0), point_size=0.01, point_shape="circle", visible=False)
        self.ready = True

    def _header(self):
        gui = self.viser_server.gui
        self.pause_train = gui.add_button(label="Pause Training", disabled=False, icon=viser.Icon.PLAYER_PAUSE_FILLED)
        self.resume_train = gui.add_button(label="Resume Training", disabled=False, icon=viser.Icon.PLAYER_PLAY_FILLED)
        for button in (self.pause_train, self.resume_train):
            button.on_click(lambda _: self.toggle_pause_button())
            button.on_click(self._toggle_training_state)
        self.pause_train.visible = self.train_btn_state == "training"
        self.resume_train.visible = self.train_btn_state != "training"
        self.hide_images = gui.add_button(label="Hide Train Cams", disabled=False, icon=viser.Icon.EYE_OFF, color=None)
        self.show_images = gui.add_button(label="Show Train Cams", disabled=False, icon=viser.Icon.EYE, color=None)
        self.hide_images.on_click(lambda _: self.set_camera_visibility(False))
        self.show_images.on_click(lambda _: self.set_camera_visibility(True))
        for button in (self.hide_images, self.show_images):
            button.on_click(lambda _: self.toggle_cameravis_button())
        self.show_images.visible = False
        self.stats_markdown = gui.add_markdown(self.make_stats_markdown(0, "0x0px"))

    def _custom_controls(self):
        from nerfstudio.viewer_legacy.server.viewer_elements import ViewerElement as LegacyViewerElement
        from nerfstudio.utils.rich_utils import CONSOLE
        if parse_object(self.pipeline, LegacyViewerElement, "Custom Elements"):
            CONSOLE.print("Legacy ViewerElements detected in model, please import nerfstudio.viewer.viewer_elements instead",
                          style="bold yellow")
        folders = {}
        self.viewer_elements = parse_object(self.pipeline, ViewerElement, "Custom Elements")
        for path, element in self.viewer_elements:
            pieces = path.split("/")[:-1]
            with contextlib.ExitStack() as stack:
                for index, label in enumerate(pieces):
                    folder_path = "/".join(pieces[:index + 1])
                    if folder_path not in folders:
                        folders[folder_path] = self.viser_server.gui.add_folder(label)
                    stack.enter_context(folders[folder_path])
                element.install(self.viser_server)
            previous = element.cb_hook

            def dispatch(element, previous=previous):
                with self.train_lock if self.train_lock is not None else contextlib.nullcontext():
                    previous(element)
                self._trigger_rerender()

            element.cb_hook = dispatch
        self.viewer_controls: List[ViewerControl] = [element for _, element in parse_object(self.pipeline, ViewerControl, "Custom Elements")]
        for control in self.viewer_controls:
            control._setup(self)

    def toggle_pause_button(self) -> None:
        for button in (self.pause_train, self.resume_train):
            button.visible = not button.visible

    def toggle_cameravis_button(self) -> None:
        for button in (self.hide_images, self.show_images):
            button.visible = not button.visible

    def make_stats_markdown(self, step: Optional[int], res: Optional[str]) -> str:
        if step is None or res is None:
            lines = self.stats_markdown.content.splitlines()
            if step is None:
                step = int(lines[0].split(": ")[1])
            if res is None:
                res = lines[1].split(": ")[1].strip()
        return f"Step: {step}  \nResolution: {res}"

    def update_step(self, step):
        self.stats_markdown.content = self.make_stats_markdown(step, None)

    def get_camera_state(self, client: viser.ClientHandle) -> CameraState:
        state = client_camera_state(client, VISER_NERFSTUDIO_SCALE_RATIO)
        state.idx = self.current_camera_idx
        if self.ready and self.render_tab_state.preview_render:
            preview = self.render_tab_state
            types = {"Perspective": CameraType.PERSPECTIVE, "Fisheye": CameraType.FISHEYE,
                     "Equirectangular": CameraType.EQUIRECTANGULAR}
            if preview.preview_camera_type not in types:
                assert_never(preview.preview_camera_type)
            state.camera_type = types[preview.preview_camera_type]
            state.fov, state.aspect, state.time = preview.preview_fov, preview.preview_aspect, preview.preview_time
        return state

    def handle_disconnect(self, client: viser.ClientHandle) -> None:
        machine = self.render_statemachines.pop(client.client_id)
        machine.running = False

    def handle_new_client(self, client: viser.ClientHandle) -> None:
        machine = RenderStateMachine(self, VISER_NERFSTUDIO_SCALE_RATIO, client)
        self.render_statemachines[client.client_id] = machine
        machine.start()

        @client.camera.on_update
        def moved(event):
            if self.ready:
                self.last_move_time = time.time()
                with self.viser_server.atomic():
                    self.render_statemachines[client.client_id].action(RenderAction("move", self.get_camera_state(client)))

    def set_camera_visibility(self, visible: bool) -> None:
        with self.viser_server.atomic():
            for camera in self.camera_handles.values():
                camera.visible = visible

    def update_camera_poses(self):
        assert self.camera_handles is not None
        if not hasattr(self.pipeline.model, "camera_optimizer"):
            return
        optimizer = self.pipeline.model.camera_optimizer
        indices = list(self.camera_handles)
        with torch.no_grad():
            assert isinstance(optimizer, CameraOptimizer)
            deltas = optimizer(torch.tensor(indices, device=optimizer.device)).cpu().numpy()
        for index, delta in zip(indices, deltas):
            full_delta = np.vstack((delta, (0, 0, 0, 1)))
            pose = self.original_c2w[index] @ full_delta
            handle = self.camera_handles[index]
            handle.position = pose[:3, 3] * VISER_NERFSTUDIO_SCALE_RATIO
            handle.wxyz = (vtf.SO3.from_matrix(pose[:3, :3]) @ vtf.SO3.from_x_radians(np.pi)).wxyz

    def _trigger_rerender(self) -> None:
        if self.ready:
            for key, client in self.viser_server.get_clients().items():
                self.render_statemachines[key].action(RenderAction("move", self.get_camera_state(client)))

    def _toggle_training_state(self, _) -> None:
        if self.trainer is not None:
            state = self.trainer.training_state
            if state in ("training", "paused"):
                self.trainer.training_state = "paused" if state == "training" else "training"

    def _output_type_change(self, _):
        self.output_type_changed = True

    def _output_split_type_change(self, _):
        self.output_split_type_changed = True

    def _pick_drawn_image_idxs(self, total_num: int) -> list[int]:
        count = total_num if self.config.max_num_display_images < 0 else min(total_num, self.config.max_num_display_images)
        return np.linspace(0, total_num - 1, count, dtype=np.int32).tolist()

    def init_scene(self, train_dataset: InputDataset, train_state: Literal["training", "paused", "completed"],
                   eval_dataset: Optional[InputDataset] = None) -> None:
        self.camera_handles, self.original_c2w = {}, {}
        for index in self._pick_drawn_image_idxs(len(train_dataset)):
            import torchvision
            camera = train_dataset.cameras[index]
            image = (train_dataset[index]["image"] * 255).detach().to(torch.uint8).permute(2, 0, 1)
            image = torchvision.transforms.functional.resize(image, 100, antialias=None).permute(1, 2, 0).cpu().numpy()
            pose = camera.camera_to_worlds.cpu().numpy()
            orientation = vtf.SO3.from_matrix(pose[:3, :3]) @ vtf.SO3.from_x_radians(np.pi)
            handle = self.viser_server.scene.add_camera_frustum(name=f"/cameras/camera_{index:05d}",
                fov=float(2 * np.arctan((camera.cx / camera.fx[0]).cpu())), scale=self.config.camera_frustum_scale,
                aspect=float((camera.cx[0] / camera.cy[0]).cpu()), image=image,
                wxyz=orientation.wxyz, position=pose[:3, 3] * VISER_NERFSTUDIO_SCALE_RATIO)

            @handle.on_click
            def select(event, selected=index):
                with event.client.atomic():
                    event.client.camera.position = event.target.position
                    event.client.camera.wxyz = event.target.wxyz
                    self.current_camera_idx = selected

            self.camera_handles[index], self.original_c2w[index] = handle, pose
        self.train_state, self.train_util = train_state, 0.9

    def update_scene(self, step: int, num_rays_per_batch: Optional[int] = None) -> None:
        self.step = step
        if not self.render_statemachines:
            return
        while time.time() - self.last_move_time < 0.1:
            time.sleep(0.05)
        if self.trainer is None or self.trainer.training_state != "training" or self.train_util == 1:
            return
        events = GLOBAL_BUFFER["events"]
        frequency = 30
        if EventName.TRAIN_RAYS_PER_SEC.value in events and EventName.VIS_RAYS_PER_SEC.value in events:
            training_time = num_rays_per_batch / events[EventName.TRAIN_RAYS_PER_SEC.value]["avg"]
            rendering_time = self.control_panel.max_res**2 / events[EventName.VIS_RAYS_PER_SEC.value]["avg"]
            frequency = self.train_util * rendering_time / (training_time - self.train_util * training_time)
        if step <= self.last_step + frequency:
            return
        self.last_step = step
        for index, client in self.viser_server.get_clients().items():
            state = self.get_camera_state(client)
            if state is not None:
                self.render_statemachines[index].action(RenderAction("step", state))
        self.update_camera_poses()
        self.update_step(step)

    def update_colormap_options(self, dimensions: int, dtype: type) -> None:
        if self.output_type_changed:
            self.control_panel.update_colormap_options(dimensions, dtype)
            self.output_type_changed = False

    def update_split_colormap_options(self, dimensions: int, dtype: type) -> None:
        if self.output_split_type_changed:
            self.control_panel.update_split_colormap_options(dimensions, dtype)
            self.output_split_type_changed = False

    def get_model(self) -> Model:
        return self.pipeline.model

    def training_complete(self) -> None:
        self.training_state = "completed"
