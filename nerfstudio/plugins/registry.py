import sys
import typing as t
if sys.version_info >= (3, 10):
    from importlib.metadata import entry_points
else:
    from importlib_metadata import entry_points
from nerfstudio.engine.trainer import TrainerConfig
from nerfstudio.plugins.types import MethodSpecification
from nerfstudio.plugins._discovery import discover
from nerfstudio.utils.rich_utils import CONSOLE


def discover_methods() -> t.Tuple[t.Dict[str, TrainerConfig], t.Dict[str, str]]:
    return discover(entry_points, 'nerfstudio.method_configs', 'NERFSTUDIO_METHOD_CONFIGS', MethodSpecification, CONSOLE, method_names=True)
