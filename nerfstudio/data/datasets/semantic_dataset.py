from typing import Dict

import torch

from nerfstudio.data.dataparsers.base_dataparser import DataparserOutputs, Semantics
from nerfstudio.data.datasets.base_dataset import InputDataset
from nerfstudio.data.utils.data_utils import get_semantics_and_mask_tensors_from_path


class SemanticDataset(InputDataset):
    exclude_batch_keys_from_device = [*InputDataset.exclude_batch_keys_from_device, "mask", "semantics"]

    def __init__(self, dataparser_outputs: DataparserOutputs, scale_factor: float = 1.0):
        super().__init__(dataparser_outputs, scale_factor=scale_factor)
        assert "semantics" in dataparser_outputs.metadata and isinstance(self.metadata["semantics"], Semantics)
        self.semantics = self.metadata["semantics"]
        excluded = [self.semantics.classes.index(label) for label in self.semantics.mask_classes]
        self.mask_indices = torch.tensor(excluded).reshape(1, 1, -1)

    def get_metadata(self, data: Dict) -> Dict:
        labels, valid = get_semantics_and_mask_tensors_from_path(
            filepath=self.semantics.filenames[data["image_idx"]],
            mask_indices=self.mask_indices, scale_factor=self.scale_factor,
        )
        if "mask" in data:
            valid = valid & data["mask"]
        return dict(mask=valid, semantics=labels)
