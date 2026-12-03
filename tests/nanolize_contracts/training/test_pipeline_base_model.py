"""Exercise a real CPU pipeline with the public, unextended base model."""

import json

import pytest
import torch
from PIL import Image

from nerfstudio.data.datamanagers.base_datamanager import VanillaDataManagerConfig
from nerfstudio.data.dataparsers.blender_dataparser import BlenderDataParserConfig
from nerfstudio.pipelines.base_pipeline import ModelConfig, VanillaPipeline, VanillaPipelineConfig


def make_scene(path):
    Image.new("RGB", (2, 2), (32, 64, 128)).save(path / "frame.png")
    transforms = {
        "camera_angle_x": 0.7,
        "frames": [
            {
                "file_path": "./frame",
                "transform_matrix": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 4], [0, 0, 0, 1]],
            }
        ],
    }
    for split in ("train", "val", "test"):
        (path / f"transforms_{split}.json").write_text(json.dumps(transforms), encoding="utf-8", newline="\n")
    return VanillaPipelineConfig(
        datamanager=VanillaDataManagerConfig(
            dataparser=BlenderDataParserConfig(data=path),
            train_num_rays_per_batch=1,
            eval_num_rays_per_batch=1,
        ),
        model=ModelConfig(),
    )


@pytest.mark.parametrize("test_mode", ["val", "test", "inference"])
def test_cpu_device_and_forward_rejection(tmp_path, test_mode):
    pipeline = VanillaPipeline(make_scene(tmp_path), device="cpu", test_mode=test_mode)
    assert pipeline.device == torch.device("cpu")
    with pytest.raises(NotImplementedError):
        pipeline.forward()
    assert pipeline.device == torch.device("cpu")


def test_base_model_batches_and_empty_evaluation_recovery(tmp_path):
    pipeline = VanillaPipeline(make_scene(tmp_path), device="cpu")
    assert pipeline.get_train_loss_dict(0) == (None, None, {})
    assert pipeline.get_eval_loss_dict(0) == (None, None, {})
    assert pipeline.training is True
    with pytest.raises(IndexError):
        pipeline.get_average_image_metrics([], image_prefix="empty")
    assert pipeline.training is False
    assert pipeline.get_eval_loss_dict(1) == (None, None, {})
    assert pipeline.training is True
    assert pipeline.get_train_loss_dict(2) == (None, None, {})


def test_missing_scene_is_rejected(tmp_path):
    config = VanillaPipelineConfig(
        datamanager=VanillaDataManagerConfig(dataparser=BlenderDataParserConfig(data=tmp_path)),
        model=ModelConfig(),
    )
    with pytest.raises(FileNotFoundError):
        VanillaPipeline(config, device="cpu")


def test_inference_mode_requires_evaluation_loader_for_image_metrics(tmp_path):
    pipeline = VanillaPipeline(make_scene(tmp_path), device="cpu", test_mode="inference")
    with pytest.raises(AssertionError, match="^datamanager must have 'fixed_indices_eval_dataloader' attribute$"):
        pipeline.get_average_eval_image_metrics()
    assert pipeline.device == torch.device("cpu")
