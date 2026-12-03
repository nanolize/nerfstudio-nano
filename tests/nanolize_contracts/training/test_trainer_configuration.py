"""Experiment names, output paths, visualization choices and saved YAML."""

from pathlib import Path

import pytest
import yaml

from nerfstudio.data.datamanagers.base_datamanager import VanillaDataManagerConfig
from nerfstudio.engine.trainer import TrainerConfig
from nerfstudio.pipelines.base_pipeline import VanillaPipelineConfig


@pytest.mark.parametrize(
    ("vis", "enabled"),
    [
        ("viewer", (True, False, False, False, False)),
        ("viewer_legacy", (False, True, False, False, False)),
        ("wandb", (False, False, True, False, False)),
        ("tensorboard", (False, False, False, True, False)),
        ("comet", (False, False, False, False, True)),
        ("viewer+wandb", (True, False, True, False, False)),
        ("viewer+tensorboard", (True, False, False, True, False)),
        ("viewer+comet", (True, False, False, False, True)),
        ("", (False, False, False, False, False)),
    ],
)
def test_visualization_selection(vis, enabled):
    config = TrainerConfig(vis=vis)
    assert (
        config.is_viewer_enabled(),
        config.is_viewer_legacy_enabled(),
        config.is_wandb_enabled(),
        config.is_tensorboard_enabled(),
        config.is_comet_enabled(),
    ) == enabled


@pytest.mark.parametrize("source", ["unset", "directory", "file", "nonexistent"])
def test_inferred_experiment_name_and_repeated_path_queries(tmp_path, source):
    scene_dir = tmp_path / "scene.v2"
    scene_dir.mkdir()
    manifest = scene_dir / "transforms.json"
    manifest.write_text("{}", encoding="utf-8", newline="\n")
    sources = {
        "unset": (None, "unnamed"),
        "directory": (scene_dir, "scene"),
        "file": (manifest, "scene"),
        "nonexistent": (tmp_path / "future.scene", "future"),
    }
    data, expected_name = sources[source]
    config = TrainerConfig(
        output_dir=tmp_path / "outputs",
        method_name="vanilla-nerf",
        timestamp="2024-03-04_050607",
        pipeline=VanillaPipelineConfig(datamanager=VanillaDataManagerConfig(data=data)),
    )
    expected = tmp_path / "outputs" / expected_name / "vanilla-nerf" / "2024-03-04_050607"
    assert config.get_base_dir() == expected
    assert config.experiment_name == expected_name
    assert config.get_checkpoint_dir() == expected / "nerfstudio_models"
    config.set_experiment_name()
    config.set_timestamp()
    assert config.get_base_dir() == expected
    assert config.get_checkpoint_dir() == expected / "nerfstudio_models"


@pytest.mark.parametrize("name", ["", "chosen.scene"])
def test_explicit_name_is_preserved(tmp_path, name):
    config = TrainerConfig(
        output_dir=tmp_path,
        method_name="nerfacto",
        experiment_name=name,
        timestamp="fixed",
        relative_model_dir=Path("weights/snapshots"),
        pipeline=VanillaPipelineConfig(datamanager=VanillaDataManagerConfig(data=Path("ignored/data"))),
    )
    config.set_experiment_name()
    config.set_timestamp()
    assert config.experiment_name == name
    assert config.timestamp == "fixed"
    assert config.get_base_dir() == tmp_path / name / "nerfacto" / "fixed"
    assert config.get_checkpoint_dir() == tmp_path / name / "nerfacto" / "fixed" / "weights/snapshots"


def test_missing_method_name_is_rejected():
    config = TrainerConfig(timestamp="fixed")
    for operation in (config.get_base_dir, config.get_checkpoint_dir):
        with pytest.raises(AssertionError, match="^Please set method name in config or via the cli$"):
            operation()


def test_default_training_schedule():
    config = TrainerConfig()
    assert (
        config.steps_per_save,
        config.steps_per_eval_batch,
        config.steps_per_eval_image,
        config.steps_per_eval_all_images,
        config.max_num_iterations,
    ) == (1000, 500, 500, 25000, 1000000)
    assert config.mixed_precision is False
    assert config.use_grad_scaler is False
    assert config.save_only_latest_checkpoint is True
    assert config.load_scheduler is True
    assert config.load_dir is None
    assert config.load_step is None
    assert config.load_checkpoint is None
    assert config.load_config is None
    assert config.gradient_accumulation_steps == {}
    assert config.start_paused is False


def test_save_config_yaml_and_overwrite(tmp_path):
    config = TrainerConfig(
        output_dir=tmp_path,
        method_name="vanilla-nerf",
        experiment_name="tiny scene",
        timestamp="fixed",
        steps_per_save=7,
        steps_per_eval_batch=0,
        max_num_iterations=11,
        gradient_accumulation_steps={"fields": 3},
        load_step=0,
    )
    config.save_config()
    path = tmp_path / "tiny scene" / "vanilla-nerf" / "fixed" / "config.yml"
    with path.open(encoding="utf-8", newline="") as stream:
        text = stream.read()
    assert text.splitlines()[0] == "!!python/object:nerfstudio.engine.trainer.TrainerConfig"
    assert "steps_per_save: 7" in text.splitlines()
    assert "steps_per_eval_batch: 0" in text.splitlines()
    restored = yaml.load(text, Loader=yaml.Loader)
    assert isinstance(restored, TrainerConfig)
    assert isinstance(restored.pipeline, VanillaPipelineConfig)
    assert restored.method_name == "vanilla-nerf"
    assert restored.experiment_name == "tiny scene"
    assert restored.max_num_iterations == 11
    assert restored.gradient_accumulation_steps == {"fields": 3}
    assert restored.load_step == 0
    assert restored.get_checkpoint_dir() == path.parent / "nerfstudio_models"
    path.write_text("stale: true\n", encoding="utf-8", newline="\n")
    config.save_config()
    with path.open(encoding="utf-8", newline="") as stream:
        assert stream.read() == text
    assert sorted(item.name for item in path.parent.iterdir()) == ["config.yml"]
