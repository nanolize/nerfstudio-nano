import math
from pathlib import Path
from typing import List, Tuple
import numpy as np


def get_train_eval_split_fraction(image_filenames: List, train_split_fraction: float) -> Tuple[np.ndarray, np.ndarray]:
    count = len(image_filenames)
    train = np.linspace(0, count - 1, math.ceil(count * train_split_fraction), dtype=int)
    evaluation = np.setdiff1d(np.arange(count), train)
    assert len(evaluation) == count - len(train)
    return train, evaluation


def get_train_eval_split_filename(image_filenames: List) -> Tuple[np.ndarray, np.ndarray]:
    groups = ([], [])
    for i, path in enumerate(image_filenames):
        name = Path(path).name
        if 'train' in name:
            groups[0].append(i)
        elif 'eval' in name:
            groups[1].append(i)
        else:
            raise ValueError('frame should contain train/eval in its name to use this eval-frame-index eval mode')
    return tuple(np.array(g) for g in groups)


def get_train_eval_split_interval(image_filenames: List, eval_interval: float) -> Tuple[np.ndarray, np.ndarray]:
    indices = np.arange(len(image_filenames))
    return indices[indices % eval_interval != 0], indices[indices % eval_interval == 0]


def get_train_eval_split_all(image_filenames: List) -> Tuple[np.ndarray, np.ndarray]:
    indices = np.arange(len(image_filenames))
    return indices, indices


def split_indices(config, filenames, split):
    from nerfstudio.utils.rich_utils import CONSOLE
    mode = config.eval_mode
    if mode == 'fraction':
        pair = get_train_eval_split_fraction(filenames, config.train_split_fraction)
    elif mode == 'interval':
        pair = get_train_eval_split_interval(filenames, config.eval_interval)
    elif mode == 'filename':
        pair = get_train_eval_split_filename(filenames)
    elif mode == 'all':
        CONSOLE.log("[yellow] Be careful with '--eval-mode=all'. If using camera optimization, the cameras may diverge in the current implementation, giving unpredictable results.")
        pair = get_train_eval_split_all(filenames)
    else:
        raise ValueError(f'Unknown eval mode {mode}')
    if split not in ('train', 'val', 'test'):
        raise ValueError(f'Unknown dataparser split {split}')
    return pair[split != 'train']
