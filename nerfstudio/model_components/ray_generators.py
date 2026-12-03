from torch import Tensor, nn
from jaxtyping import Int
from nerfstudio.cameras.cameras import Cameras
from nerfstudio.cameras.rays import RayBundle


class RayGenerator(nn.Module):
    image_coords: Tensor

    def __init__(self, cameras: Cameras) -> None:
        super().__init__()
        self.cameras = cameras
        self.register_buffer('image_coords', cameras.get_image_coords(), persistent=False)

    def forward(self, ray_indices: Int[Tensor, 'num_rays 3']) -> RayBundle:
        camera, row, column = ray_indices.unbind(-1)
        return self.cameras.generate_rays(camera_indices=camera[:, None], coords=self.image_coords[row, column])
