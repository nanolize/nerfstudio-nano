"""Record CLI overrides and the zero-device validation boundary."""

import runpy
import sys
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO

import yaml

from nerfstudio.engine.trainer import TrainerConfig


def scenario_cpu_zero_devices_with_blender_overrides(tmp_path):
    previous = sys.argv
    sys.argv = [
        "ns-train",
        "vanilla-nerf",
        "--machine.device-type",
        "cpu",
        "--machine.num-devices",
        "0",
        "--output-dir",
        str(tmp_path),
        "--experiment-name",
        "cli-scene",
        "--timestamp",
        "fixed",
        "--max-num-iterations",
        "1",
        "--steps-per-save",
        "0",
        "--mixed-precision",
        "False",
        "--data",
        str(tmp_path / "local-data"),
        "blender-data",
        "--scale-factor",
        "0.25",
        "--alpha-color",
        "black",
    ]
    failure = None
    try:
        with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            try:
                runpy.run_path("nerfstudio/scripts/train.py", run_name="__main__")
            except ValueError as error:
                failure = str(error)
    finally:
        sys.argv = previous
    path = tmp_path / "cli-scene" / "vanilla-nerf" / "fixed" / "config.yml"
    with path.open(encoding="utf-8", newline="") as stream:
        config = yaml.load(stream, Loader=yaml.Loader)
    return {
        "error": failure,
        "trainer_config": isinstance(config, TrainerConfig),
        "method": config.method_name,
        "experiment": config.experiment_name,
        "timestamp": config.timestamp,
        "iterations": config.max_num_iterations,
        "save_every": config.steps_per_save,
        "mixed_precision": config.mixed_precision,
        "device": config.machine.device_type,
        "num_devices": config.machine.num_devices,
        "data_alias_applied": config.pipeline.datamanager.data == tmp_path / "local-data",
        "scale_factor": config.pipeline.datamanager.dataparser.scale_factor,
        "alpha_color": config.pipeline.datamanager.dataparser.alpha_color,
        "saved_files": sorted(item.name for item in path.parent.iterdir()),
    }
