"""Record evaluation options and rejected configuration inputs."""

import runpy
import sys

import yaml

from nerfstudio.engine.trainer import TrainerConfig


def run_eval(arguments):
    previous = sys.argv
    sys.argv = ["ns-eval", *arguments]
    try:
        runpy.run_path("nerfstudio/scripts/eval.py", run_name="__main__")
    finally:
        sys.argv = previous


def scenario_help_option():
    return run_eval(["--help"])


def scenario_empty_arguments():
    return run_eval([])


def scenario_missing_config_file(tmp_path):
    output = tmp_path / "result.json"
    renders = tmp_path / "renders"
    try:
        run_eval(
            [
                "--load-config",
                str(tmp_path / "missing.yml"),
                "--output-path",
                str(output),
                "--render-output-path",
                str(renders),
            ]
        )
    except FileNotFoundError as error:
        return {"errno": error.errno, "output_exists": output.exists(), "renders_exist": renders.exists()}


def scenario_empty_yaml_config(tmp_path):
    path = tmp_path / "config.yml"
    path.write_text("", encoding="utf-8", newline="\n")
    return run_eval(["--load-config", str(path), "--output-path", str(tmp_path / "result.json")])


def scenario_plain_mapping_yaml_config(tmp_path):
    path = tmp_path / "config.yml"
    path.write_text("method_name: vanilla-nerf\n", encoding="utf-8", newline="\n")
    return run_eval(["--load-config", str(path), "--output-path", str(tmp_path / "result.json")])


def scenario_trainer_config_without_method_name(tmp_path):
    path = tmp_path / "config.yml"
    config = TrainerConfig(output_dir=tmp_path, timestamp="fixed")
    path.write_text(yaml.dump(config), encoding="utf-8", newline="\n")
    return run_eval(["--load-config", str(path), "--output-path", str(tmp_path / "result.json")])
