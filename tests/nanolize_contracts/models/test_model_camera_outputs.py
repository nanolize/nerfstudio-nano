"""Exercise Model's public rendering protocol with an analytic user model."""

import pytest
import torch

from nerfstudio.cameras.cameras import Cameras
from nerfstudio.cameras.rays import RayBundle
from nerfstudio.data.datasets.base_dataset import DataparserOutputs
from nerfstudio.pipelines.base_pipeline import Model, ModelConfig


class RayCoordinatesModel(Model):
    """A model defined through the public get_outputs extension point."""

    def get_outputs(self, ray_bundle):
        return {
            "position": ray_bundle.origins + ray_bundle.directions * ray_bundle.nears,
            "direction": ray_bundle.directions * 1.0,
            "depth": ray_bundle.fars - ray_bundle.nears,
            "labels": ["analytic"],
        }


def camera(width=2, height=2):
    return Cameras(
        camera_to_worlds=torch.tensor([[[1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 2.0], [0.0, 0.0, 1.0, 3.0]]]),
        fx=1.0,
        fy=1.0,
        cx=width / 2.0,
        cy=height / 2.0,
        width=width,
        height=height,
    )


def model_for(config):
    scene = DataparserOutputs(image_filenames=[], cameras=camera()).scene_box
    return RayCoordinatesModel(config, scene, num_train_data=0).to("cpu")


@pytest.mark.parametrize("chunk_size", [1, 2, 4, 6, 7, 4096])
def test_chunked_images_preserve_row_order_shape_values_and_tensor_outputs(chunk_size):
    model = model_for(ModelConfig(enable_collider=False, eval_num_rays_per_chunk=chunk_size))
    bundle = RayBundle(
        origins=torch.arange(18, dtype=torch.float32).reshape(2, 3, 3).requires_grad_(),
        directions=torch.tensor([0.0, 0.0, -1.0]).expand(2, 3, 3),
        pixel_area=torch.ones((2, 3, 1)),
        nears=torch.tensor([[[0.0], [1.0], [2.0]], [[3.0], [4.0], [5.0]]]),
        fars=torch.full((2, 3, 1), 10.0),
    )
    expected_positions = torch.tensor(
        [
            [[0.0, 1.0, 2.0], [3.0, 4.0, 4.0], [6.0, 7.0, 6.0]],
            [[9.0, 10.0, 8.0], [12.0, 13.0, 10.0], [15.0, 16.0, 12.0]],
        ]
    )
    for _ in range(2):
        outputs = model.get_outputs_for_camera_ray_bundle(bundle)
        assert set(outputs) == {"position", "direction", "depth"}
        torch.testing.assert_close(outputs["position"], expected_positions)
        torch.testing.assert_close(outputs["direction"], torch.tensor([0.0, 0.0, -1.0]).expand(2, 3, 3))
        torch.testing.assert_close(outputs["depth"], torch.tensor([[[10.0], [9.0], [8.0]], [[7.0], [6.0], [5.0]]]))
        assert outputs["position"].requires_grad is False
        assert outputs["position"].device == torch.device("cpu")
    torch.testing.assert_close(bundle.origins, torch.arange(18, dtype=torch.float32).reshape(2, 3, 3))


def test_forward_uses_collider_then_calls_the_public_output_extension():
    model = model_for(ModelConfig(collider_params={"near_plane": 0.5, "far_plane": 3.0}))
    bundle = RayBundle(
        origins=torch.tensor([[1.0, 2.0, 3.0]]),
        directions=torch.tensor([[0.0, 0.0, -1.0]]),
        pixel_area=torch.ones((1, 1)),
    )
    outputs = model.forward(bundle)
    assert set(outputs) == {"position", "direction", "depth", "labels"}
    assert outputs["labels"] == ["analytic"]
    torch.testing.assert_close(outputs["position"], torch.tensor([[1.0, 2.0, 2.5]]))
    torch.testing.assert_close(outputs["direction"], torch.tensor([[0.0, 0.0, -1.0]]))
    torch.testing.assert_close(outputs["depth"], torch.tensor([[2.5]]))


def test_camera_generation_one_pixel_and_train_eval_sequence():
    model = model_for(ModelConfig(eval_num_rays_per_chunk=1))
    one_pixel = camera(width=1, height=1)
    outputs = model.get_outputs_for_camera(one_pixel)
    assert set(outputs) == {"position", "direction", "depth"}
    torch.testing.assert_close(outputs["position"], torch.tensor([[[1.0, 2.0, 1.0]]]))
    torch.testing.assert_close(outputs["direction"], torch.tensor([[[0.0, 0.0, -1.0]]]))
    torch.testing.assert_close(outputs["depth"], torch.tensor([[[4.0]]]))

    model.eval()
    outputs = model.get_outputs_for_camera(one_pixel)
    torch.testing.assert_close(outputs["position"], torch.tensor([[[1.0, 2.0, 3.0]]]))
    torch.testing.assert_close(outputs["depth"], torch.tensor([[[6.0]]]))
    model.train()
    outputs = model.get_outputs_for_camera(one_pixel)
    torch.testing.assert_close(outputs["position"], torch.tensor([[[1.0, 2.0, 1.0]]]))
    torch.testing.assert_close(outputs["depth"], torch.tensor([[[4.0]]]))


def test_camera_generation_two_by_two_pins_directions_and_pixel_order():
    model = model_for(ModelConfig(eval_num_rays_per_chunk=3))
    outputs = model.get_outputs_for_camera(camera())
    expected_directions = torch.tensor(
        [
            [[-0.40824829, 0.40824829, -0.81649658], [0.40824829, 0.40824829, -0.81649658]],
            [[-0.40824829, -0.40824829, -0.81649658], [0.40824829, -0.40824829, -0.81649658]],
        ]
    )
    torch.testing.assert_close(outputs["direction"], expected_directions, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(
        outputs["position"],
        torch.tensor(
            [
                [[0.18350342, 2.81649658, 1.36700684], [1.81649658, 2.81649658, 1.36700684]],
                [[0.18350342, 1.18350342, 1.36700684], [1.81649658, 1.18350342, 1.36700684]],
            ]
        ),
        atol=1e-6,
        rtol=1e-6,
    )
    torch.testing.assert_close(outputs["depth"], torch.full((2, 2, 1), 4.0))


@pytest.mark.parametrize("height,width", [(0, 0), (0, 3), (2, 0)])
def test_empty_image_bundle_returns_no_outputs(height, width):
    model = model_for(ModelConfig(eval_num_rays_per_chunk=1))
    bundle = RayBundle(
        origins=torch.empty((height, width, 3)),
        directions=torch.empty((height, width, 3)),
        pixel_area=torch.empty((height, width, 1)),
    )
    assert model.get_outputs_for_camera_ray_bundle(bundle) == {}


def test_zero_chunk_size_is_rejected():
    model = model_for(ModelConfig(eval_num_rays_per_chunk=0))
    with pytest.raises(ValueError):
        model.get_outputs_for_camera(camera(width=1, height=1))
