from pathlib import Path
import torch

from src.training.dataset import DatasetConfig
from src.training.transforms import TransformConfig
from src.training.dataloaders import LoaderConfig, build_loaders

if __name__ == "__main__":
    dataset_cfg = DatasetConfig(data_dir=Path("data/neu"), image_size=224, val_size=0.2, seed=42)
    transform_cfg = TransformConfig(model_input="rgb3", image_size=224, use_augmentation=True)
    loader_cfg = LoaderConfig(batch_size=8, num_workers=2)

    train_loader, val_loader, class_to_idx = build_loaders(dataset_cfg, transform_cfg, loader_cfg)

    x, y = next(iter(train_loader))
    print("Batch x:", x.shape, x.dtype)
    print("Batch y:", y.shape, y.dtype)
    print("Classes:", class_to_idx)

    # Expect: rgb3 -> (B, 3, 224, 224); gray1 -> (B, 1, 224, 224)
