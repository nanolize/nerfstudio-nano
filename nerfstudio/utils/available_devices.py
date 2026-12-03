from typing import List, Literal
import torch


def get_available_devices() -> List[Literal['cpu', 'cuda', 'mps']]:
    if torch.cuda.is_available():
        return ['cuda', 'cpu']
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return ['mps', 'cpu']
    return ['cpu']
