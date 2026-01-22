from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
from PIL import Image

import torch
from torch.utils.data import Dataset

try:
    from sklearn.model_selection import StratifiedShuffleSplit
except ImportError as e:
    raise ImportError(
        "scikit-learn is required for stratified splits. "
        "Install with: pip install scikit-learn"
    ) from e


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


@dataclass(frozen=True)
class DatasetConfig:
    data_dir: Path
    image_size: int = 224
    val_size: float = 0.2
    seed: int = 42


def _is_image_file(p: Path) -> bool:
    return p.suffix.lower() in IMG_EXTS


def _load_image(path: Path) -> Image.Image:
    # NEU images are typically grayscale. We load as "L" to be explicit.
    img = Image.open(path).convert("L")
    return img


class NEUSurfaceDefectDataset(Dataset):
    """
    Dataset for folder-structured classification datasets.

    Expected structure:
        root/
          class_a/
            img1.png
            img2.png
          class_b/
            ...
    """

    def __init__(
        self,
        samples: List[Tuple[Path, int]],
        class_to_idx: Dict[str, int],
        transform=None,
    ) -> None:
        self.samples = samples
        self.class_to_idx = class_to_idx
        self.idx_to_class = {v: k for k, v in class_to_idx.items()}
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        img = _load_image(path)

        if self.transform is not None:
            img = self.transform(img)

        return img, label


def discover_samples(
    root: Path,
    class_to_idx: Optional[Dict[str, int]] = None,
) -> Tuple[List[Tuple[Path, int]], Dict[str, int]]:
    """
    Discover (image_path, class_index) from a folder-structured dataset.
    If class_to_idx is not provided, it will be created from sorted folder names.
    """
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"Dataset root not found: {root}")

    class_dirs = [p for p in root.iterdir() if p.is_dir()]
    if not class_dirs:
        raise ValueError(f"No class subfolders found in: {root}")

    class_names = sorted([p.name for p in class_dirs])

    if class_to_idx is None:
        class_to_idx = {name: i for i, name in enumerate(class_names)}

    samples: List[Tuple[Path, int]] = []
    for class_name in class_names:
        class_dir = root / class_name
        if not class_dir.exists():
            # Allow mapping dict to include aliases even if folders differ
            continue

        label = class_to_idx[class_name]
        for img_path in class_dir.rglob("*"):
            if img_path.is_file() and _is_image_file(img_path):
                samples.append((img_path, label))

    if not samples:
        raise ValueError(f"No image files found under: {root}")

    return samples, class_to_idx


def stratified_split(
    samples: List[Tuple[Path, int]],
    val_size: float = 0.2,
    seed: int = 42,
) -> Tuple[List[Tuple[Path, int]], List[Tuple[Path, int]]]:
    """
    Stratified split preserving label distribution.
    """
    y = np.array([label for _, label in samples])
    idxs = np.arange(len(samples))

    splitter = StratifiedShuffleSplit(
        n_splits=1,
        test_size=val_size,
        random_state=seed,
    )
    train_idx, val_idx = next(splitter.split(idxs, y))

    train_samples = [samples[i] for i in train_idx]
    val_samples = [samples[i] for i in val_idx]
    return train_samples, val_samples


def build_datasets(
    cfg: DatasetConfig,
    train_transform,
    val_transform,
    class_to_idx: Optional[Dict[str, int]] = None,
) -> Tuple[NEUSurfaceDefectDataset, NEUSurfaceDefectDataset, Dict[str, int]]:
    """
    High-level helper that:
      - discovers samples
      - stratified split
      - returns train/val datasets
    """
    samples, class_to_idx = discover_samples(cfg.data_dir, class_to_idx=class_to_idx)
    train_samples, val_samples = stratified_split(samples, cfg.val_size, cfg.seed)

    train_ds = NEUSurfaceDefectDataset(train_samples, class_to_idx, transform=train_transform)
    val_ds = NEUSurfaceDefectDataset(val_samples, class_to_idx, transform=val_transform)

    return train_ds, val_ds, class_to_idx
