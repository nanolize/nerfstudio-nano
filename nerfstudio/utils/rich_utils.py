from contextlib import nullcontext
from typing import Optional
from rich.console import Console
from rich.progress import BarColumn, Progress, ProgressColumn, Task, TaskProgressColumn, TextColumn, TimeRemainingColumn
from rich.text import Text

CONSOLE = Console(width=120)


class ItersPerSecColumn(ProgressColumn):
    def __init__(self, suffix='it/s') -> None:
        super().__init__()
        self.suffix = suffix

    def render(self, task: Task) -> Text:
        rate = task.finished_speed or task.speed
        label = '?' if rate is None else f'{rate:.2f} {self.suffix}'
        return Text(label,style='progress.data.speed')


def status(msg: str, spinner: str='bouncingBall', verbose: bool=False):
    return nullcontext() if verbose else CONSOLE.status(msg,spinner=spinner)


def get_progress(description: str, suffix: Optional[str]=None):
    columns = [TextColumn(description),BarColumn(),TaskProgressColumn(show_speed=True)]
    if suffix:
        columns.append(ItersPerSecColumn(suffix))
    return Progress(*columns,TimeRemainingColumn(elapsed_when_finished=True,compact=True))
