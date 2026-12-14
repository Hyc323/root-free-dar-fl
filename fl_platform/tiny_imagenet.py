# -*- coding: utf-8 -*-
"""Minimal TinyImageNet-200 dataset (folder layout from the official zip)."""
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset


class TinyImageNet(Dataset):
    """TinyImageNet-200 with the standard ``train/class/images`` and ``val`` layout.

    Parameters
    ----------
    root : str or Path
        Directory containing ``tiny-imagenet-200``.
    train : bool
        If True, use ``train/``; otherwise use ``val/`` with ``val_annotations.txt``.
    transform : callable, optional
        Applied to a PIL RGB image.
    """

    def __init__(self, root, train=True, transform=None, download=False):
        self.root = Path(root) / "tiny-imagenet-200"
        self.train = train
        self.transform = transform
        if not self.root.exists():
            raise FileNotFoundError(f"TinyImageNet not found at {self.root}")

        self.classes = sorted(
            p.name for p in (self.root / "train").iterdir() if p.is_dir()
        )
        self.class_to_idx = {name: i for i, name in enumerate(self.classes)}

        if train:
            self.samples = []
            for name in self.classes:
                for image in sorted((self.root / "train" / name / "images").glob("*.JPEG")):
                    self.samples.append((image, self.class_to_idx[name]))
        else:
            annotations = self.root / "val" / "val_annotations.txt"
            self.samples = []
            with annotations.open("r", encoding="utf-8") as handle:
                for line in handle:
                    parts = line.strip().split("\t")
                    if len(parts) < 2:
                        continue
                    image_name, class_name = parts[0], parts[1]
                    self.samples.append(
                        (self.root / "val" / "images" / image_name,
                         self.class_to_idx[class_name])
                    )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        image = Image.open(path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, label
