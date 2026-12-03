from nerfstudio.models.vanilla_nerf import NeRFModel, VanillaModelConfig

class MipNerfModel(NeRFModel):
    integrated = True

    def __init__(self, config: VanillaModelConfig, **kwargs) -> None:
        self.field = None
        assert config.collider_params is not None, 'MipNeRF model requires bounding box collider parameters.'
        super().__init__(config=config, **kwargs)
        assert self.config.collider_params is not None, 'mip-NeRF requires collider parameters to be set.'
