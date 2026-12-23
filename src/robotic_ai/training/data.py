"""
PyTorch dataset loading for generated RGB/action NPZ files.
read images and decisions.
validate data.
convert images to PyTorch Tensors.
rearrange image dimensions.
apply normalization.
return image and label when requested.

"""
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset


from pathlib import Path

import numpy as np
import torch

from PIL import Image, ImageEnhance
from torch.utils.data import Dataset


class RobotImageDataset(Dataset):

    def __init__(
        self,
        path: str | Path,
        augment: bool = False
    ):
        with np.load(path) as archive:
            self.images = archive["images"]
            self.labels = archive["labels"]

        self.augment = augment

        if (
            self.images.ndim != 4
            or self.images.shape[1:] != (224, 224, 3)
        ):
            raise ValueError(
                "Dataset images must have shape [N, 224, 224, 3]"
            )

        if len(self.images) != len(self.labels):
            raise ValueError(
                "Image and label counts do not match"
            )

        if not np.isin(self.labels, [0, 1, 2]).all():
            raise ValueError(
                "Labels must be action IDs 0, 1, or 2"
            )

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):

        image = Image.fromarray(
            self.images[index].copy()
        )

        label = int(self.labels[index])

        if self.augment:

            # Small brightness variation
            brightness = np.random.uniform(0.9, 1.1)

            image = ImageEnhance.Brightness(
                image
            ).enhance(brightness)

            # Small contrast variation
            contrast = np.random.uniform(0.9, 1.1)

            image = ImageEnhance.Contrast(
                image
            ).enhance(contrast)

        image = torch.from_numpy(
            np.asarray(image).copy()
        ).permute(2, 0, 1).float() / 255.0

        image = (image - 0.5) / 0.5

        label = torch.tensor(
            label,
            dtype=torch.long
        )

        return image, label