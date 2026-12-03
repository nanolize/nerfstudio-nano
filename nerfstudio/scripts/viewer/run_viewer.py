from __future__ import annotations

import time
from dataclasses import dataclass, field, fields
from pathlib import Path
from threading import Lock
from typing import Literal
import tyro
from nerfstudio.configs.base_config import ViewerConfig
from nerfstudio.engine.trainer import TrainerConfig
from nerfstudio.pipelines.base_pipeline import Pipeline
from nerfstudio.utils import writer
from nerfstudio.utils.eval_utils import eval_setup
from nerfstudio.viewer.viewer import Viewer as ViewerState
from nerfstudio.viewer_legacy.server.viewer_state import ViewerLegacyState


@dataclass
class ViewerConfigWithoutNumRays(ViewerConfig):
    num_rays_per_chunk: tyro.conf.Suppress[int] = -1

    def as_viewer_config(self):
        values = {item.name: getattr(self, item.name) for item in fields(self)}
        return ViewerConfig(**values)


@dataclass
class RunViewer:
    load_config: Path
    viewer: ViewerConfigWithoutNumRays = field(default_factory=ViewerConfigWithoutNumRays)
    vis: Literal["viewer", "viewer_legacy"] = "viewer"

    def main(self) -> None:
        config, pipeline, _, step = eval_setup(self.load_config, eval_num_rays_per_chunk=None, test_mode="test")
        chunk = config.viewer.num_rays_per_chunk
        assert self.viewer.num_rays_per_chunk == -1
        config.vis, config.viewer = self.vis, self.viewer.as_viewer_config()
        config.viewer.num_rays_per_chunk = chunk
        _start_viewer(config, pipeline, step)

    def save_checkpoint(self, *args, **kwargs):
        pass


def _start_viewer(config: TrainerConfig, pipeline: Pipeline, step: int):
    lock = Lock()
    options = dict(log_filename=config.get_base_dir() / config.viewer.relative_log_filename,
                   datapath=pipeline.datamanager.get_datapath(), pipeline=pipeline, train_lock=lock)
    state, banner = None, None
    if config.vis == "viewer":
        state = ViewerState(config.viewer, **options, share=config.viewer.make_share_url)
        banner = state.viewer_info
    elif config.vis == "viewer_legacy":
        state = ViewerLegacyState(config.viewer, **options)
        banner = [f"Legacy viewer at: {state.viewer_url}"]
    config.logging.local_writer.enable = False
    writer.setup_local_writer(config.logging, max_iter=config.max_num_iterations, banner_messages=banner)
    assert state and pipeline.datamanager.train_dataset
    state.init_scene(train_dataset=pipeline.datamanager.train_dataset, train_state="completed",
                     eval_dataset=pipeline.datamanager.eval_dataset)
    if isinstance(state, ViewerLegacyState):
        state.viser_server.set_training_state("completed")
    state.update_scene(step=step)
    while True:
        time.sleep(0.01)


def entrypoint():
    tyro.extras.set_accent_color("bright_yellow")
    tyro.cli(tyro.conf.FlagConversionOff[RunViewer]).main()


def get_parser_fn():
    return tyro.extras.get_parser(tyro.conf.FlagConversionOff[RunViewer])


if __name__ == "__main__":
    entrypoint()
