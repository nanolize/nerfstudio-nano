import sys
import typing as t
from dataclasses import dataclass
from rich.progress import Console
from nerfstudio.data.dataparsers.base_dataparser import DataParserConfig
from nerfstudio.plugins._discovery import discover
if sys.version_info >= (3, 10):
    from importlib.metadata import entry_points
else:
    from importlib_metadata import entry_points
CONSOLE = Console(width=120)


@dataclass
class DataParserSpecification:
    config: DataParserConfig
    description: t.Optional[str] = None


def discover_dataparsers() -> t.Tuple[t.Dict[str, DataParserConfig], t.Dict[str, str]]:
    return discover(entry_points, 'nerfstudio.dataparser_configs', 'NERFSTUDIO_DATAPARSER_CONFIGS', DataParserSpecification, CONSOLE)
