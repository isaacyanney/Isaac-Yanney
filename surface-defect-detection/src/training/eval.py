from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from .dataset import DatasetConfig
from .dataloaders import LoaderConfig, build_loaders
from .metrics import format_metrics_for_logging
from .models import ModelConfig, build_model
from .transforms import TransformConfig
from ..utils.seed import seed_everything


def main():
    # --- Config (should match training) ---
    dataset_cfg = DatasetConfig(
        data_dir=Path("data/neu"),
        image_size=224,
        val_size=0.2,
        seed=42,
    )

    model_cfg = ModelConfig(name="resnet18", num_classes=6, pretrained=False)
    transform_cfg = TransformConfig(
        model_input="rgb3" if model_cfg.name == "resnet18" else "gray1",
        image_size=224,
        use_augmentation=False,
    )
    loader_cfg = LoaderConfig(batch_size=32, num_workers=2)

    seed_everything(dataset_cfg.seed, deterministic=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # --- Load checkpoint ---
    ckpt_path = Path("runs/neu_defect_baseline/best.pt")
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location="cpu")
    class_to_idx: Dict[str, int] = ckpt.get("class_to_idx", {})
    if not class_to_idx:
        raise ValueError("Checkpoint missing class_to_idx mapping.")

    idx_to_class = {v: k for k, v in class_to_idx.items()}
    class_names: List[str] = [idx_to_class[i] for i in range(len(idx_to_class))]

    # --- Data ---
    _, val_loader, _ = build_loaders(dataset_cfg, transform_cfg, loader_cfg)

    # --- Model ---
    model = build_model(model_cfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    # --- Run eval ---
    from .metrics import EpochMetricAccumulator  # local import to avoid circular imports

    acc = EpochMetricAccumulator(num_classes=len(class_names))
    with torch.no_grad():
        for x, y in val_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            logits = model(x)
            acc.update(logits, y, store_logits=True)

    metrics = acc.compute(class_names=class_names, compute_top2=True)

    log = format_metrics_for_logging(metrics)
    print("Evaluation metrics:")
    for k, v in log.items():
        print(f"  {k}: {v:.4f}")

    print("\nPer-class metrics:")
    for cls, m in metrics.per_class.items():
        print(f"  {cls:>15} | prec={m['precision']:.3f} rec={m['recall']:.3f} f1={m['f1']:.3f} n={m['support']}")

    print("\nConfusion matrix (rows=true, cols=pred):")
    print(metrics.confusion_matrix)


if __name__ == "__main__":
    main()

