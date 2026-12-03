from dataclasses import dataclass
from pathlib import Path
from nerfstudio.configs.base_config import PrintableConfig


@dataclass
class DatasetDownload(PrintableConfig):
    capture_name = None
    save_dir: Path = Path('data/')

    def download(self, save_dir: Path) -> None:
        raise NotImplementedError()
