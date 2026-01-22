from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import torch
from torch.utils.data import DataLoader

from .dataset import DatasetConfig, build_datasets
from .transforms import TransformConfig, build_transforms


@dataclass(frozen=True)
class LoaderConfig:
    batch_size: int = 32
    num_workers: int = 2
    pin_memory: bool = True
    persistent_workers: bool = True  # set False if num_workers=0
    drop_last: bool = False


def seed_worker(worker_id: int):
    """
    Ensures reproducible augmentations across dataloader workers.
    """
    worker_seed = torch.initial_seed() % 2**32
    import random
    import numpy as np
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def build_loaders(
    dataset_cfg: DatasetConfig,
    transform_cfg: TransformConfig,
    loader_cfg: LoaderConfig,
) -> Tuple[DataLoader, DataLoader, Dict[str, int]]:
    """
    Builds train/val datasets and dataloaders.
    Returns: train_loader, val_loader, class_to_idx
    """
    train_tf, val_tf = build_transforms(transform_cfg)

    train_ds, val_ds, class_to_idx = build_datasets(
        cfg=dataset_cfg,
        train_transform=train_tf,
        val_transform=val_tf,
        class_to_idx=None,
    )

    g = torch.Generator()
    g.manual_seed(dataset_cfg.seed)

    # Avoid persistent_workers when num_workers=0
    persistent_workers = loader_cfg.persistent_workers and loader_cfg.num_workers > 0

    train_loader = DataLoader(
        train_ds,
        batch_size=loader_cfg.batch_size,
        shuffle=True,
        num_workers=loader_cfg.num_workers,
        pin_memory=loader_cfg.pin_memory,
        drop_last=loader_cfg.drop_last,
        worker_init_fn=seed_worker,
        generator=g,
        persistent_workers=persistent_workers,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=loader_cfg.batch_size,
        shuffle=False,
        num_workers=loader_cfg.num_workers,
        pin_memory=loader_cfg.pin_memory,
        drop_last=False,
        worker_init_fn=seed_worker,
        generator=g,
        persistent_workers=persistent_workers,
    )

    return train_loader, val_loader, class_to_idx
