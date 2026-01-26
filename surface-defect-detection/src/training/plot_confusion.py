from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

import torch

from .dataset import DatasetConfig
from .dataloaders import LoaderConfig, build_loaders
from .metrics import EpochMetricAccumulator
from .models import ModelConfig, build_model
from .transforms import TransformConfig
from ..utils.seed import seed_everything


def main():
    run_dir = Path("runs/neu_defect_baseline")
    ckpt_path = run_dir / "best.pt"
    out_path = run_dir / "confusion_matrix.png"

    dataset_cfg = DatasetConfig(data_dir=Path("data/neu"), image_size=224, val_size=0.2, seed=42)
    model_cfg = ModelConfig(name="resnet18", num_classes=6, pretrained=False)
    transform_cfg = TransformConfig(model_input="rgb3", image_size=224, use_augmentation=False)
    loader_cfg = LoaderConfig(batch_size=32, num_workers=0, pin_memory=False, persistent_workers=False)

    seed_everything(dataset_cfg.seed, deterministic=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(ckpt_path, map_location="cpu")
    class_to_idx = ckpt["class_to_idx"]
    idx_to_class = {v: k for k, v in class_to_idx.items()}
    class_names = [idx_to_class[i] for i in range(len(idx_to_class))]

    _, val_loader, _ = build_loaders(dataset_cfg, transform_cfg, loader_cfg)

    model = build_model(model_cfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    acc = EpochMetricAccumulator(num_classes=len(class_names))
    with torch.no_grad():
        for x, y in val_loader:
            x = x.to(device)
            y = y.to(device)
            logits = model(x)
            acc.update(logits, y, store_logits=False)

    metrics = acc.compute(class_names=class_names, compute_top2=False)
    cm = metrics.confusion_matrix.astype(float)

    # Normalize by true class (row)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm, row_sums, out=np.zeros_like(cm), where=row_sums != 0)

    plt.figure(figsize=(8, 7))
    plt.imshow(cm_norm, interpolation="nearest")
    plt.title("Confusion Matrix (Normalized)")
    plt.colorbar()
    ticks = np.arange(len(class_names))
    plt.xticks(ticks, class_names, rotation=45, ha="right")
    plt.yticks(ticks, class_names)

    # annotate
    for i in range(cm_norm.shape[0]):
        for j in range(cm_norm.shape[1]):
            plt.text(j, i, f"{cm_norm[i, j]:.2f}", ha="center", va="center")

    plt.tight_layout()
    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=200)
    plt.close()

    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
