from __future__ import annotations
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Optional
import tyro
from nerfstudio.utils.eval_utils import eval_setup
from nerfstudio.utils.rich_utils import CONSOLE

_DESCRIPTION = 'Load a checkpoint, compute some PSNR metrics, and save it to a JSON file.'


@dataclass
class ComputePSNR:
    load_config: Annotated[Path, tyro.conf.arg(help='Path to config YAML file.')]
    output_path: Annotated[Path, tyro.conf.arg(help='Name of the output file.')] = Path('output.json')
    render_output_path: Annotated[Optional[Path], tyro.conf.arg(help='Optional path to save rendered outputs to.')] = None

    def main(self) -> None:
        config, pipeline, checkpoint, _ = eval_setup(self.load_config)
        assert self.output_path.suffix == '.json'
        if self.render_output_path is not None:
            self.render_output_path.mkdir(parents=True, exist_ok=True)
        results = pipeline.get_average_eval_image_metrics(output_path=self.render_output_path, get_std=True)
        payload = dict(experiment_name=config.experiment_name, method_name=config.method_name, checkpoint=str(checkpoint), results=results)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.output_path.write_text(json.dumps(payload, indent=2), encoding='utf8')
        CONSOLE.print(f'Saved results to: {self.output_path}')


def entrypoint():
    tyro.extras.set_accent_color('bright_yellow')
    tyro.cli(ComputePSNR, description=_DESCRIPTION).main()


def get_parser_fn():
    return tyro.extras.get_parser(ComputePSNR, description=_DESCRIPTION)


if __name__ == '__main__':
    entrypoint()
