"""Public model construction, ray bounds, and checkpoint behavior on CPU."""

import pytest
import torch

from nerfstudio.cameras.cameras import Cameras
from nerfstudio.cameras.rays import RayBundle
from nerfstudio.data.datasets.base_dataset import DataparserOutputs
from nerfstudio.models.vanilla_nerf import VanillaModelConfig
from nerfstudio.pipelines.base_pipeline import Model, ModelConfig


def scene_box():
    cameras = Cameras(
        camera_to_worlds=torch.eye(4, device="cpu")[:3].unsqueeze(0),
        fx=1.0,
        fy=1.0,
        cx=0.5,
        cy=0.5,
        width=1,
        height=1,
    )
    return DataparserOutputs(image_filenames=[], cameras=cameras).scene_box


def rays(count=2, nears=None, fars=None):
    return RayBundle(
        origins=torch.zeros((count, 3), device="cpu"),
        directions=torch.tensor([[0.0, 0.0, -1.0]], device="cpu").expand(count, 3),
        pixel_area=torch.ones((count, 1), device="cpu"),
        nears=nears,
        fars=fars,
    )


def test_configuration_defaults_and_constructor_overrides():
    base = ModelConfig()
    assert base.enable_collider is True
    assert base.collider_params == {"near_plane": 2.0, "far_plane": 6.0}
    assert base.loss_coefficients == {"rgb_loss_coarse": 1.0, "rgb_loss_fine": 1.0}
    assert base.eval_num_rays_per_chunk == 4096
    assert base.prompt is None

    vanilla = VanillaModelConfig()
    assert isinstance(vanilla, ModelConfig)
    assert vanilla.num_coarse_samples == 64
    assert vanilla.num_importance_samples == 128
    assert vanilla.background_color == "white"
    assert vanilla.enable_temporal_distortion is False
    assert vanilla.use_gradient_scaling is False
    assert vanilla.collider_params == {"near_plane": 2.0, "far_plane": 6.0}
    assert vanilla.loss_coefficients == {"rgb_loss_coarse": 1.0, "rgb_loss_fine": 1.0}
    assert vanilla.eval_num_rays_per_chunk == 4096

    custom = ModelConfig(
        enable_collider=False,
        collider_params=None,
        eval_num_rays_per_chunk=1,
        loss_coefficients={"rgb_loss_coarse": 0.25},
        prompt="a red sphere",
    )
    assert custom.loss_coefficients == {"rgb_loss_coarse": 0.25}
    assert custom.prompt == "a red sphere"
    assert custom.eval_num_rays_per_chunk == 1
    model = custom.setup(scene_box=scene_box(), num_train_data=0)
    assert isinstance(model, Model)
    assert model.device == torch.device("cpu")
    bundle = rays()
    model.forward(bundle)
    assert bundle.nears is None
    assert bundle.fars is None


@pytest.mark.parametrize("count", [0, 1, 3])
@pytest.mark.parametrize("near,far", [(2.0, 6.0), (0.0, 0.0), (0.25, 9.5)])
def test_forward_applies_configured_bounds(count, near, far):
    config = ModelConfig(collider_params={"near_plane": near, "far_plane": far})
    model = Model(config, scene_box(), num_train_data=1).to("cpu")
    bundle = rays(count)
    model.forward(bundle)
    torch.testing.assert_close(bundle.nears, torch.full((count, 1), near))
    torch.testing.assert_close(bundle.fars, torch.full((count, 1), far))
    model.forward(bundle)
    torch.testing.assert_close(bundle.nears, torch.full((count, 1), near))
    torch.testing.assert_close(bundle.fars, torch.full((count, 1), far))


def test_train_eval_train_sequence_and_already_bounded_rays():
    model = Model(ModelConfig(), scene_box(), num_train_data=2).to("cpu")
    training_bundle = rays()
    model(training_bundle)
    torch.testing.assert_close(training_bundle.nears, torch.full((2, 1), 2.0))
    torch.testing.assert_close(training_bundle.fars, torch.full((2, 1), 6.0))

    model.eval()
    model(training_bundle)
    torch.testing.assert_close(training_bundle.nears, torch.full((2, 1), 2.0))
    evaluation_bundle = rays()
    model(evaluation_bundle)
    torch.testing.assert_close(evaluation_bundle.nears, torch.zeros((2, 1)))
    torch.testing.assert_close(evaluation_bundle.fars, torch.full((2, 1), 6.0))

    model.train()
    model(evaluation_bundle)
    torch.testing.assert_close(evaluation_bundle.nears, torch.zeros((2, 1)))
    fresh_bundle = rays()
    model(fresh_bundle)
    torch.testing.assert_close(fresh_bundle.nears, torch.full((2, 1), 2.0))
    torch.testing.assert_close(fresh_bundle.fars, torch.full((2, 1), 6.0))


@pytest.mark.parametrize("have_near,have_far", [(True, True), (True, False), (False, True)])
def test_forward_preserves_complete_bounds_and_replaces_partial_bounds(have_near, have_far):
    model = Model(ModelConfig(), scene_box(), num_train_data=0).to("cpu")
    near = torch.tensor([[0.1], [0.3]]) if have_near else None
    far = torch.tensor([[0.7], [0.9]]) if have_far else None
    bundle = rays(nears=near, fars=far)
    model.forward(bundle)
    expected_near = torch.tensor([[0.1], [0.3]]) if have_near and have_far else torch.full((2, 1), 2.0)
    expected_far = torch.tensor([[0.7], [0.9]]) if have_near and have_far else torch.full((2, 1), 6.0)
    torch.testing.assert_close(bundle.nears, expected_near)
    torch.testing.assert_close(bundle.fars, expected_far)


def test_disabled_collider_preserves_supplied_bounds():
    model = Model(ModelConfig(enable_collider=False, collider_params=None), scene_box(), num_train_data=0)
    bundle = rays(nears=torch.tensor([[1.0], [3.0]]), fars=torch.tensor([[4.0], [5.0]]))
    model.forward(bundle)
    torch.testing.assert_close(bundle.nears, torch.tensor([[1.0], [3.0]]))
    torch.testing.assert_close(bundle.fars, torch.tensor([[4.0], [5.0]]))


def test_enabled_collider_requires_parameters():
    with pytest.raises(AssertionError):
        Model(ModelConfig(collider_params=None), scene_box(), num_train_data=0)
    with pytest.raises(KeyError, match="near_plane"):
        Model(ModelConfig(collider_params={"far_plane": 6.0}), scene_box(), num_train_data=0)
    with pytest.raises(KeyError, match="far_plane"):
        Model(ModelConfig(collider_params={"near_plane": 2.0}), scene_box(), num_train_data=0)


def test_base_metrics_and_step_updates_remain_empty():
    model = Model(ModelConfig(), scene_box(), num_train_data=0).to("cpu")
    assert model.get_metrics_dict({}, {}) == {}
    assert model.get_training_callbacks(None) == []
    for step in (0, 1, 1000000, 0):
        assert model.update_to_step(step) is None
        assert model.get_metrics_dict({"rgb": torch.ones((1, 3))}, {"image": torch.zeros((1, 3))}) == {}
        assert model.get_training_callbacks(None) == []
        bundle = rays(1)
        model.forward(bundle)
        torch.testing.assert_close(bundle.nears, torch.tensor([[2.0]]))
        torch.testing.assert_close(bundle.fars, torch.tensor([[6.0]]))


@pytest.mark.parametrize("output_name", ["rgb", "rgb_coarse", "rgb_fine"])
def test_rgba_reports_missing_accumulation(output_name):
    model = Model(ModelConfig(), scene_box(), num_train_data=0)
    for outputs in ({}, {output_name: torch.zeros((1, 3))}):
        with pytest.raises(NotImplementedError) as error:
            model.get_rgba_image(outputs, output_name=output_name)
        assert str(error.value) == "get_rgba_image is not implemented for model Model"


def test_checkpoint_prefixes_repeated_loads_and_recovery_after_failure():
    class ScaledDirectionModel(Model):
        def populate_modules(self):
            super().populate_modules()
            self.register_parameter("scale", torch.nn.Parameter(torch.tensor([1.0, 2.0, 3.0], device="cpu")))

        def get_outputs(self, ray_bundle):
            return {"direction": ray_bundle.directions * self.scale}

    model = ScaledDirectionModel(ModelConfig(), scene_box(), num_train_data=0).to("cpu")
    state = {name: value.clone() for name, value in model.state_dict().items()}
    torch.testing.assert_close(model.forward(rays(1))["direction"], torch.tensor([[0.0, 0.0, -3.0]]))
    for prefix, scale in (("", 0.25), ("module.", -1.5), ("module.module.", 2.0)):
        expected = {name: torch.full_like(value, scale) for name, value in state.items()}
        checkpoint = {"model": {prefix + name: value.clone() for name, value in expected.items()}}
        assert model.load_model(checkpoint) is None
        restored = model.state_dict()
        assert set(restored) == set(state)
        for name, value in expected.items():
            torch.testing.assert_close(restored[name], value)
        torch.testing.assert_close(model.forward(rays(1))["direction"], torch.tensor([[0.0, 0.0, -scale]]))
    with pytest.raises(KeyError, match="model"):
        model.load_model({})
    with pytest.raises(RuntimeError, match="Unexpected key"):
        model.load_model({"model": {**state, "unknown_weight": torch.ones(1)}})
    with pytest.raises(RuntimeError, match="Missing key"):
        model.load_model({"model": {}})
    assert model.load_model(checkpoint) is None
    torch.testing.assert_close(model.forward(rays(1))["direction"], torch.tensor([[0.0, 0.0, -2.0]]))
    assert model.load_model({"model": state}) is None
    restored = model.state_dict()
    assert set(restored) == set(state)
    for name, value in state.items():
        torch.testing.assert_close(restored[name], value)
    bundle = rays(1)
    torch.testing.assert_close(model.forward(bundle)["direction"], torch.tensor([[0.0, 0.0, -3.0]]))
    torch.testing.assert_close(bundle.nears, torch.tensor([[2.0]]))
    torch.testing.assert_close(bundle.fars, torch.tensor([[6.0]]))
