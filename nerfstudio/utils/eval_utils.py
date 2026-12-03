from __future__ import annotations
import os
import sys
from pathlib import Path
from typing import Callable, Literal, Optional, Tuple
import torch
import yaml
from nerfstudio.utils.rich_utils import CONSOLE
from nerfstudio.configs.method_configs import all_methods
from nerfstudio.engine.trainer import TrainerConfig
from nerfstudio.pipelines.base_pipeline import Pipeline


def eval_load_checkpoint(config: TrainerConfig, pipeline: Pipeline) -> Tuple[Path,int]:
    assert config.load_dir is not None
    step = config.load_step
    if step is None:
        CONSOLE.print('Loading latest checkpoint from load_dir')
        if not os.path.exists(config.load_dir):
            CONSOLE.rule('Error',style='red')
            CONSOLE.print(f'No checkpoint directory found at {config.load_dir}, ',justify='center')
            CONSOLE.print('Please make sure the checkpoint exists, they should be generated periodically during training',justify='center')
            sys.exit(1)
        step = max(int(name[name.find('-')+1:name.find('.')]) for name in os.listdir(config.load_dir))
    path = config.load_dir / f'step-{step:09d}.ckpt'
    assert path.exists(), f'Checkpoint {path} does not exist'
    state = torch.load(path,map_location='cpu')
    pipeline.load_pipeline(state['pipeline'],state['step'])
    CONSOLE.print(f':white_check_mark: Done loading checkpoint from {path}')
    return path,step


def eval_setup(config_path: Path, eval_num_rays_per_chunk: Optional[int]=None, test_mode: Literal['test','val','inference']='test', update_config_callback: Optional[Callable[[TrainerConfig],TrainerConfig]]=None) -> Tuple[TrainerConfig,Pipeline,Path,int]:
    configuration = yaml.load(config_path.read_text(),Loader=yaml.Loader)
    assert isinstance(configuration,TrainerConfig)
    configuration.pipeline.datamanager._target = all_methods[configuration.method_name].pipeline.datamanager._target
    if eval_num_rays_per_chunk:
        configuration.pipeline.model.eval_num_rays_per_chunk = eval_num_rays_per_chunk
    if update_config_callback:
        configuration = update_config_callback(configuration)
    configuration.load_dir = configuration.get_checkpoint_dir()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    pipeline = configuration.pipeline.setup(device=device,test_mode=test_mode)
    assert isinstance(pipeline,Pipeline)
    pipeline.eval()
    path,step = eval_load_checkpoint(configuration,pipeline)
    return configuration,pipeline,path,step
