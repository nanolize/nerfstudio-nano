from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass
class BaseConverterToNerfstudioDataset(ABC):
    data: Path
    output_dir: Path
    eval_data: Optional[Path] = None
    verbose: bool = False

    def __post_init__(self) -> None:
        for directory in (self.output_dir, self.image_dir):
            directory.mkdir(parents=True, exist_ok=True)

    @property
    def image_dir(self) -> Path:
        return self.output_dir.joinpath('images')

    @abstractmethod
    def main(self) -> None:
        raise NotImplementedError('the main method for conversion needs to be implemented')
