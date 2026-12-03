import json
from pathlib import Path


def load_from_json(filename: Path):
    assert filename.suffix == '.json'
    return json.loads(filename.read_text(encoding='UTF-8'))


def write_to_json(filename: Path, content: dict):
    assert filename.suffix == '.json'
    filename.write_text(json.dumps(content),encoding='UTF-8')
