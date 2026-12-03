from __future__ import annotations
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Literal, Optional
import yaml
from nerfstudio.configs.base_config import InstantiateConfig, LoggingConfig, MachineConfig, ViewerConfig
from nerfstudio.configs.config_utils import to_immutable_dict
from nerfstudio.engine.optimizers import OptimizerConfig
from nerfstudio.engine.schedulers import SchedulerConfig
from nerfstudio.pipelines.base_pipeline import VanillaPipelineConfig
from nerfstudio.utils.rich_utils import CONSOLE


@dataclass
class ExperimentConfig(InstantiateConfig):
    output_dir: Path = Path('outputs')
    method_name: Optional[str] = None
    experiment_name: Optional[str] = None
    project_name: Optional[str] = 'nerfstudio-project'
    timestamp: str = '{timestamp}'
    machine: MachineConfig = field(default_factory=MachineConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    viewer: ViewerConfig = field(default_factory=ViewerConfig)
    pipeline: VanillaPipelineConfig = field(default_factory=VanillaPipelineConfig)
    optimizers: Dict[str, Any] = to_immutable_dict({'fields': dict(optimizer=OptimizerConfig(), scheduler=SchedulerConfig())})
    vis: Literal['viewer', 'wandb', 'tensorboard', 'comet', 'viewer+wandb', 'viewer+tensorboard', 'viewer+comet', 'viewer_legacy'] = 'wandb'
    data: Optional[Path] = None
    prompt: Optional[str] = None
    relative_model_dir: Path = Path('nerfstudio_models/')
    load_scheduler: bool = True

    def is_viewer_legacy_enabled(self) -> bool:
        return self.vis == 'viewer_legacy'

    def is_viewer_enabled(self) -> bool:
        return self.vis in ('viewer', 'viewer+wandb', 'viewer+tensorboard', 'viewer+comet')

    def is_wandb_enabled(self) -> bool:
        return self.vis in ('wandb', 'viewer+wandb')

    def is_tensorboard_enabled(self) -> bool:
        return self.vis in ('tensorboard', 'viewer+tensorboard')

    def is_comet_enabled(self) -> bool:
        return self.vis in ('comet', 'viewer+comet')

    def set_timestamp(self) -> None:
        if self.timestamp == '{timestamp}':
            self.timestamp = datetime.now().strftime('%Y-%m-%d_%H%M%S')

    def set_experiment_name(self) -> None:
        if self.experiment_name is None:
            path = self.pipeline.datamanager.data
            self.experiment_name = 'unnamed' if path is None else str((path.parent if path.is_file() else path).stem)

    def get_base_dir(self) -> Path:
        assert self.method_name is not None, 'Please set method name in config or via the cli'
        self.set_experiment_name()
        return Path(f'{self.output_dir}/{self.experiment_name}/{self.method_name}/{self.timestamp}')

    def get_checkpoint_dir(self) -> Path:
        return self.get_base_dir() / self.relative_model_dir

    def print_to_terminal(self) -> None:
        CONSOLE.rule('Config')
        CONSOLE.print(self)
        CONSOLE.rule('')

    def save_config(self) -> None:
        destination = self.get_base_dir() / 'config.yml'
        destination.parent.mkdir(parents=True, exist_ok=True)
        CONSOLE.log(f'Saving config to: {destination}')
        destination.write_text(yaml.dump(self), encoding='utf8')
