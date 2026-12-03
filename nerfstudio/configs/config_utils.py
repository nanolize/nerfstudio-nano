from dataclasses import field
from typing import Any, Dict
from nerfstudio.utils.rich_utils import CONSOLE


def to_immutable_dict(d: Dict[str, Any]):
    return field(default_factory=d.copy)


def convert_markup_to_ansi(markup_string: str) -> str:
    with CONSOLE.capture() as capture:
        CONSOLE.print(markup_string, soft_wrap=True)
    return capture.get()
