"""PyTorch dataset loading for generated RGB/action NPZ files."""
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset


class RobotImageDataset(Dataset):
    def __init__(self, path: str | Path):
        archive = np.load(path)
        self.images = archive["images"]
        self.labels = archive["labels"]
        if self.images.ndim != 4 or self.images.shape[1:] != (224, 224, 3):
            raise ValueError("Dataset images must have shape [N, 224, 224, 3]")
        if len(self.images) != len(self.labels):
            raise ValueError("Image and label counts do not match")
        if not np.isin(self.labels, [0, 1, 2]).all():
            raise ValueError("Labels must be action IDs 0, 1, or 2")

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        image = torch.from_numpy(self.images[index].copy()).permute(2, 0, 1).float() / 255.0
        image = (image - 0.5) / 0.5
        label = torch.tensor(int(self.labels[index]), dtype=torch.long)
        return image, label
