"""Record the public checkpoint loader's diagnostics for malformed inputs."""

import torch

from nerfstudio.cameras.cameras import Cameras
from nerfstudio.data.datasets.base_dataset import DataparserOutputs
from nerfstudio.pipelines.base_pipeline import Model, ModelConfig


def model():
    cameras = Cameras(
        camera_to_worlds=torch.eye(4, device="cpu")[:3].unsqueeze(0),
        fx=1.0,
        fy=1.0,
        cx=0.5,
        cy=0.5,
        width=1,
        height=1,
    )
    scene = DataparserOutputs(image_filenames=[], cameras=cameras).scene_box
    return Model(ModelConfig(), scene, num_train_data=0).to("cpu")


def scenario_checkpoint_without_model_entry():
    return model().load_model({})


def scenario_checkpoint_with_empty_model_mapping():
    return model().load_model({"model": {}})


def scenario_checkpoint_with_none_instead_of_model_mapping():
    return model().load_model({"model": None})


def scenario_checkpoint_with_unexpected_prefixed_weight():
    scene_model = model()
    checkpoint = {"module." + name: value.clone() for name, value in scene_model.state_dict().items()}
    checkpoint["module.extra_weight"] = torch.ones(1, device="cpu")
    return scene_model.load_model({"model": checkpoint})


def scenario_checkpoint_with_wrong_tensor_shape():
    scene_model = model()
    checkpoint = {name: torch.ones(1, device="cpu") for name in scene_model.state_dict()}
    return scene_model.load_model({"model": checkpoint})
