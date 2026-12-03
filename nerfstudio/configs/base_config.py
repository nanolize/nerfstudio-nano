from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, List, Literal, Optional, Tuple, Type
from nerfstudio.utils import writer


class PrintableConfig:
    def __str__(self):
        rows = [type(self).__name__ + ':']
        for name, value in vars(self).items():
            text = '[' + '\n'.join(map(str, value)) + ']' if isinstance(value, tuple) else str(value)
            rows.extend((name + ': ' + text).split('\n'))
        return '\n    '.join(rows)


@dataclass
class InstantiateConfig(PrintableConfig):
    _target: Type

    def setup(self, **kwargs) -> Any:
        return self._target(self, **kwargs)


@dataclass
class MachineConfig(PrintableConfig):
    seed: int = 42
    num_devices: int = 1
    num_machines: int = 1
    machine_rank: int = 0
    dist_url: str = 'auto'
    device_type: Literal['cpu', 'cuda', 'mps'] = 'cuda'


@dataclass
class LocalWriterConfig(InstantiateConfig):
    _target: Type = writer.LocalWriter
    enable: bool = False
    stats_to_track: Tuple[writer.EventName, ...] = (writer.EventName.ITER_TRAIN_TIME, writer.EventName.TRAIN_RAYS_PER_SEC, writer.EventName.CURR_TEST_PSNR, writer.EventName.VIS_RAYS_PER_SEC, writer.EventName.TEST_RAYS_PER_SEC, writer.EventName.ETA)
    max_log_size: int = 10

    def setup(self, banner_messages: Optional[List[str]] = None, **kwargs) -> Any:
        return super().setup(banner_messages=banner_messages, **kwargs)


@dataclass
class LoggingConfig(PrintableConfig):
    relative_log_dir: Path = Path('./')
    steps_per_log: int = 10
    max_buffer_size: int = 20
    local_writer: LocalWriterConfig = field(default_factory=lambda: LocalWriterConfig(enable=True))
    profiler: Literal['none', 'basic', 'pytorch'] = 'basic'


@dataclass
class ViewerConfig(PrintableConfig):
    relative_log_filename: str = 'viewer_log_filename.txt'
    websocket_port: Optional[int] = None
    websocket_port_default: int = 7007
    websocket_host: str = '0.0.0.0'
    num_rays_per_chunk: int = 32768
    max_num_display_images: int = 512
    quit_on_train_completion: bool = False
    image_format: Literal['jpeg', 'png'] = 'jpeg'
    jpeg_quality: int = 75
    make_share_url: bool = False
    camera_frustum_scale: float = 0.1
    default_composite_depth: bool = True
