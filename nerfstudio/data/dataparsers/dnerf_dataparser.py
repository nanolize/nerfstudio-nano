from dataclasses import dataclass, field
from pathlib import Path
from typing import Type
from nerfstudio.data.dataparsers.base_dataparser import DataParser, DataParserConfig
from nerfstudio.data.dataparsers.blender_dataparser import Blender
from nerfstudio.utils.colors import get_color


@dataclass
class DNeRFDataParserConfig(DataParserConfig):
    _target: Type = field(default_factory=lambda: DNeRF)
    data: Path = Path('data/dnerf/lego')
    scale_factor: float = 1.0
    alpha_color: str = 'white'


@dataclass
class DNeRF(Blender):
    config: DNeRFDataParserConfig
    includes_time: bool = True

    def __init__(self, config: DNeRFDataParserConfig):
        DataParser.__init__(self, config)
        self.data, self.scale_factor, self.alpha_color = config.data, config.scale_factor, config.alpha_color

    def _generate_dataparser_outputs(self, split='train'):
        self.alpha_color_tensor = None if self.alpha_color is None else get_color(self.alpha_color)
        return super()._generate_dataparser_outputs(split)
