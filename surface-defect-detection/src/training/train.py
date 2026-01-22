from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm

from .dataset import DatasetConfig
from .dataloaders import LoaderConfig, build_loaders
from .metrics import EpochMetricAccumulator, format_metrics_for_logging
from .models import ModelConfig, build_model
from .transforms import TransformConfig
from ..utils.seed import seed_everything


@dataclass(frozen=True)
class TrainConfig:
    # Paths
    output_dir: Path = Path("runs/neu_defect_baseline")
    checkpoint_name: str = "best.pt"

    # Training
    epochs: int = 15
    lr: float = 3e-4
    weight_decay: float = 1e-4

    # Selection
    select_metric: str = "f1_macro"  # choose best checkpoint by this val metric

    # Misc
    seed: int = 42
    deterministic: bool = True
    amp: bool = True  # mixed precision if CUDA is available


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    best_score: float,
    config: Dict,
    class_to_idx: Dict[str, int],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "epoch": epoch,
            "best_score": best_score,
            "config": config,
            "class_to_idx": class_to_idx,
        },
        path,
    )


@torch.no_grad()
def run_eval(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    class_names: Optional[List[str]] = None,
    compute_top2: bool = False,
) -> Dict:
    model.eval()
    acc = EpochMetricAccumulator(num_classes=len(class_names) if class_names else 0)

    # If class_names isn't given, we still compute global metrics, but per-class labels will be indices.
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        logits = model(x)
        acc.update(logits, y, store_logits=compute_top2)

    metrics = acc.compute(class_names=class_names, compute_top2=compute_top2)
    return {
        "metrics": metrics,
        "log": format_metrics_for_logging(metrics),
    }


def train_one_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: Optional[torch.cuda.amp.GradScaler],
) -> Dict[str, float]:
    model.train()
    acc = EpochMetricAccumulator(num_classes=0)

    running_loss = 0.0
    n_samples = 0

    pbar = tqdm(loader, desc="train", leave=False)
    for x, y in pbar:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        if scaler is not None:
            with torch.cuda.amp.autocast():
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

        bs = x.size(0)
        running_loss += float(loss.item()) * bs
        n_samples += bs

        # For train loop we can skip storing logits; preds are enough
        acc.update(logits.detach(), y.detach(), store_logits=False)

        pbar.set_postfix({"loss": running_loss / max(1, n_samples)})

    # Compute train metrics at end of epoch
    metrics = acc.compute(class_names=None, compute_top2=False)
    log = format_metrics_for_logging(metrics)
    log["loss"] = running_loss / max(1, n_samples)
    return log


def main():
    # --- Configs ---
    dataset_cfg = DatasetConfig(
        data_dir=Path("data/neu"),
        image_size=224,
        val_size=0.2,
        seed=42,
    )

    # IMPORTANT: model_input must match your chosen model
    # - "rgb3" for resnet18 (pretrained)
    # - "gray1" for small_cnn
    model_cfg = ModelConfig(name="resnet18", num_classes=6, pretrained=True, dropout=0.3)
    transform_cfg = TransformConfig(
        model_input="rgb3" if model_cfg.name == "resnet18" else "gray1",
        image_size=224,
        use_augmentation=True,
    )
    loader_cfg = LoaderConfig(batch_size=32, num_workers=0, pin_memory=False, persistent_workers=False)
    train_cfg = TrainConfig(seed=dataset_cfg.seed)

    # --- Setup ---
    seed_everything(train_cfg.seed, deterministic=train_cfg.deterministic)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = train_cfg.amp and device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    train_cfg.output_dir.mkdir(parents=True, exist_ok=True)

    # Save run config for reproducibility
    run_config = {
        "dataset_cfg": {**asdict(dataset_cfg), "data_dir": str(dataset_cfg.data_dir)},
        "model_cfg": asdict(model_cfg),
        "transform_cfg": asdict(transform_cfg),
        "loader_cfg": asdict(loader_cfg),
        "train_cfg": {**asdict(train_cfg), "output_dir": str(train_cfg.output_dir)},
        "device": str(device),
    }
    (train_cfg.output_dir / "config.json").write_text(json.dumps(run_config, indent=2))

    # --- Data ---
    train_loader, val_loader, class_to_idx = build_loaders(dataset_cfg, transform_cfg, loader_cfg)
    idx_to_class = {v: k for k, v in class_to_idx.items()}
    class_names = [idx_to_class[i] for i in range(len(idx_to_class))]

    # --- Model ---
    model = build_model(model_cfg).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(model.parameters(), lr=train_cfg.lr, weight_decay=train_cfg.weight_decay)
    scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)

    best_score = -1.0
    ckpt_path = train_cfg.output_dir / train_cfg.checkpoint_name

    # --- Training loop ---
    for epoch in range(1, train_cfg.epochs + 1):
        train_log = train_one_epoch(
            model=model,
            loader=train_loader,
            device=device,
            criterion=criterion,
            optimizer=optimizer,
            scaler=scaler if use_amp else None,
        )

        eval_out = run_eval(
            model=model,
            loader=val_loader,
            device=device,
            class_names=class_names,
            compute_top2=True,
        )
        val_log = eval_out["log"]
        val_metrics = eval_out["metrics"]

        # Select best by macro F1
        score = val_metrics.f1_macro
        scheduler.step(score)

        # Console logging (simple and readable)
        print(
            f"Epoch {epoch:02d} | "
            f"train loss={train_log['loss']:.4f} acc={train_log['accuracy']:.3f} f1={train_log['f1_macro']:.3f} | "
            f"val acc={val_log['accuracy']:.3f} f1={val_log['f1_macro']:.3f} bal_acc={val_log['balanced_accuracy']:.3f}"
        )

        # Save best checkpoint
        if score > best_score:
            best_score = score
            save_checkpoint(
                path=ckpt_path,
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                best_score=best_score,
                config=run_config,
                class_to_idx=class_to_idx,
            )
            print(f"✅ Saved best checkpoint to {ckpt_path} (val f1_macro={best_score:.3f})")

    print(f"Done. Best val f1_macro={best_score:.3f}. Checkpoint: {ckpt_path}")


if __name__ == "__main__":
    main()

