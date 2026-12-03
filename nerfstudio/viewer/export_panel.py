from __future__ import annotations

from pathlib import Path
from typing import Literal
import viser
import viser.transforms as vtf
from nerfstudio.data.scene_box import OrientedBox
from nerfstudio.models.base_model import Model
from nerfstudio.models.splatfacto import SplatfactoModel
from nerfstudio.viewer.control_panel import ControlPanel


def populate_export_tab(server: viser.ViserServer, control_panel: ControlPanel, config_path: Path, viewer_model: Model) -> None:
    splat = isinstance(viewer_model, SplatfactoModel)
    if not splat:
        use_crop = server.gui.add_checkbox("Use Crop", False)
        use_crop.on_update(lambda _: setattr(control_panel, "crop_viewport", use_crop.value))
    for title, populate in (("Splat", populate_splat_tab), ("Point Cloud", populate_point_cloud_tab), ("Mesh", populate_mesh_tab)):
        with server.gui.add_folder(title):
            populate(server, control_panel, config_path, splat)


def show_command_modal(client: viser.ClientHandle, what: Literal["mesh", "point cloud", "splat"], command: str) -> None:
    with client.gui.add_modal(what.title() + " Export") as dialog:
        client.gui.add_markdown(f"To export a {what}, run the following from the command line:\n\n```\n{command}\n```")
        client.gui.add_button("Close").on_click(lambda _: dialog.close())


def get_crop_string(obb: OrientedBox, crop_viewport: bool):
    if not crop_viewport:
        return ""
    angles = vtf.SO3.from_matrix(obb.R.numpy(force=True)).as_rpy_radians()
    fields = (("center", obb.T.squeeze().tolist()), ("rotation", (angles.roll, angles.pitch, angles.yaw)),
              ("scale", obb.S.squeeze().tolist()))
    return " ".join("--obb_" + name + " " + " ".join(format(value, ".10f") for value in values)
                    for name, values in fields)


def _command_button(server, panel, config, directory, mode, what, arguments):
    button = server.gui.add_button("Generate Command", icon=viser.Icon.TERMINAL_2)

    @button.on_click
    def generate(event):
        assert event.client is not None
        command = [f"ns-export {mode}", f"--load-config {config}", f"--output-dir {directory.value}"]
        command.extend(f"--{name} {handle.value}" for name, handle in arguments)
        command.append(get_crop_string(panel.crop_obb, panel.crop_viewport))
        show_command_modal(event.client, what, " ".join(command))


def populate_point_cloud_tab(server: viser.ViserServer, control_panel: ControlPanel, config_path: Path, viewing_gsplat: bool) -> None:
    gui = server.gui
    if viewing_gsplat:
        gui.add_markdown("<small>Point cloud export is not currently supported with Gaussian Splatting</small>")
        return
    gui.add_markdown("<small>Render depth, project to an oriented point cloud, and filter</small> ")
    points = gui.add_number("# Points", initial_value=1_000_000, min=1, max=None, step=1)
    world = gui.add_checkbox("Save in world frame", False,
        hint="If checked, saves the point cloud in the same frame as the original dataset. Otherwise, uses the "
             "scaled and reoriented coordinate space expected by the NeRF models.")
    outliers = gui.add_checkbox("Remove outliers", True)
    normals = gui.add_dropdown("Normals", ("open3d", "model_output"), initial_value="open3d", hint="Normal map source.")
    directory = gui.add_text("Output Directory", initial_value="exports/pcd/")
    _command_button(server, control_panel, config_path, directory, "pointcloud", "point cloud",
        (("num-points", points), ("remove-outliers", outliers), ("normal-method", normals), ("save-world-frame", world)))


def populate_mesh_tab(server: viser.ViserServer, control_panel: ControlPanel, config_path: Path, viewing_gsplat: bool) -> None:
    gui = server.gui
    if viewing_gsplat:
        gui.add_markdown("<small>Mesh export is not currently supported with Gaussian Splatting</small>")
        return
    gui.add_markdown("<small>Render depth, project to an oriented point cloud, and run Poisson surface reconstruction</small>")
    normals = gui.add_dropdown("Normals", ("open3d", "model_output"), initial_value="open3d", hint="Source for normal maps.")
    faces = gui.add_number("# Faces", initial_value=50_000, min=1)
    texture = gui.add_number("Texture Resolution", min=8, initial_value=2048)
    directory = gui.add_text("Output Directory", initial_value="exports/mesh/")
    points = gui.add_number("# Points", initial_value=1_000_000, min=1, max=None, step=1)
    outliers = gui.add_checkbox("Remove outliers", True)
    _command_button(server, control_panel, config_path, directory, "poisson", "mesh",
        (("target-num-faces", faces), ("num-pixels-per-side", texture), ("num-points", points),
         ("remove-outliers", outliers), ("normal-method", normals)))


def populate_splat_tab(server: viser.ViserServer, control_panel: ControlPanel, config_path: Path, viewing_gsplat: bool) -> None:
    if viewing_gsplat:
        server.gui.add_markdown("<small>Generate ply export of Gaussian Splat</small>")
        directory = server.gui.add_text("Output Directory", initial_value="exports/splat/")
        _command_button(server, control_panel, config_path, directory, "gaussian-splat", "splat", ())
    else:
        server.gui.add_markdown("<small>Splat export is only supported with Gaussian Splatting methods</small>")
