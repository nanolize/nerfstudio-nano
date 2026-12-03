from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional
import tyro
from nerfstudio.exporter import texture_utils
from nerfstudio.exporter.exporter_utils import get_mesh_from_filename
from nerfstudio.utils.eval_utils import eval_setup


@dataclass
class TextureMesh:
    load_config: Path
    output_dir: Path
    input_mesh_filename: Path
    px_per_uv_triangle: int = 4
    unwrap_method: Literal['xatlas', 'custom'] = 'xatlas'
    num_pixels_per_side: int = 2048
    target_num_faces: Optional[int] = 50000

    def main(self) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        mesh = get_mesh_from_filename(str(self.input_mesh_filename), target_num_faces=self.target_num_faces)
        pipeline = eval_setup(self.load_config, test_mode='inference')[1]
        texture_utils.export_textured_mesh(mesh=mesh, pipeline=pipeline, output_dir=self.output_dir, px_per_uv_triangle=self.px_per_uv_triangle, unwrap_method=self.unwrap_method, num_pixels_per_side=self.num_pixels_per_side)


def entrypoint():
    tyro.extras.set_accent_color('bright_yellow')
    tyro.cli(tyro.conf.FlagConversionOff[TextureMesh]).main()


def get_parser_fn():
    return tyro.extras.get_parser(TextureMesh)


if __name__ == '__main__':
    entrypoint()
