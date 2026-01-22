from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

try:
    from sklearn.metrics import (
        accuracy_score,
        balanced_accuracy_score,
        confusion_matrix,
        precision_recall_fscore_support,
        f1_score,
    )
except ImportError as e:
    raise ImportError(
        "scikit-learn is required for metrics. Install with: pip install scikit-learn"
    ) from e


def logits_to_preds(logits: torch.Tensor) -> torch.Tensor:
    """
    Convert model outputs (logits) to predicted class indices.
    """
    return torch.argmax(logits, dim=1)


def topk_accuracy(logits: torch.Tensor, targets: torch.Tensor, k: int = 2) -> float:
    """
    Computes top-k accuracy for multi-class classification.
    Returns a Python float in [0, 1].
    """
    if k <= 1:
        preds = logits_to_preds(logits)
        return float((preds == targets).float().mean().item())

    topk = torch.topk(logits, k=k, dim=1).indices  # (B, k)
    correct = (topk == targets.unsqueeze(1)).any(dim=1)
    return float(correct.float().mean().item())


@dataclass
class ClassificationMetrics:
    """
    Stores computed metrics for an epoch.
    """
    accuracy: float
    balanced_accuracy: float
    f1_macro: float
    f1_weighted: float
    top2_accuracy: Optional[float]
    per_class: Dict[str, Dict[str, float]]
    confusion_matrix: np.ndarray


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: Optional[List[str]] = None,
    y_logits: Optional[np.ndarray] = None,
    compute_top2: bool = False,
) -> ClassificationMetrics:
    """
    Compute robust classification metrics.

    Args:
        y_true: shape (N,)
        y_pred: shape (N,)
        class_names: list of class names aligned with label indices
        y_logits: optional array (N, C) for top-k accuracy
        compute_top2: whether to compute top-2 accuracy (requires y_logits)

    Returns:
        ClassificationMetrics
    """
    acc = float(accuracy_score(y_true, y_pred))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    f1_mac = float(f1_score(y_true, y_pred, average="macro"))
    f1_w = float(f1_score(y_true, y_pred, average="weighted"))

    # Per-class precision/recall/f1
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, average=None, zero_division=0
    )

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)

    # Top-2 accuracy (optional)
    top2 = None
    if compute_top2:
        if y_logits is None:
            raise ValueError("compute_top2=True requires y_logits (N, C).")
        # Compute top-2 accuracy via numpy
        top2_preds = np.argsort(-y_logits, axis=1)[:, :2]
        top2 = float(np.mean([t in top2_preds[i] for i, t in enumerate(y_true)]))

    # Name mapping
    if class_names is None:
        class_names = [str(i) for i in range(len(precision))]

    per_class = {}
    for i, name in enumerate(class_names):
        per_class[name] = {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
        }

    return ClassificationMetrics(
        accuracy=acc,
        balanced_accuracy=bal_acc,
        f1_macro=f1_mac,
        f1_weighted=f1_w,
        top2_accuracy=top2,
        per_class=per_class,
        confusion_matrix=cm,
    )


class EpochMetricAccumulator:
    """
    Collects logits and targets across batches, then computes metrics at epoch end.
    This keeps your training loop simple and consistent.

    Usage:
        acc = EpochMetricAccumulator(num_classes=6)
        for x, y in loader:
            logits = model(x)
            acc.update(logits, y)
        metrics = acc.compute(class_names=[...], compute_top2=True)
    """

    def __init__(self, num_classes: int) -> None:
        self.num_classes = num_classes
        self._y_true: List[int] = []
        self._y_pred: List[int] = []
        self._logits: List[np.ndarray] = []

    def reset(self) -> None:
        self._y_true.clear()
        self._y_pred.clear()
        self._logits.clear()

    @torch.no_grad()
    def update(self, logits: torch.Tensor, targets: torch.Tensor, store_logits: bool = True) -> None:
        """
        Args:
            logits: torch Tensor (B, C)
            targets: torch Tensor (B,)
            store_logits: store logits for top-k accuracy / deeper analysis
        """
        preds = logits_to_preds(logits)

        self._y_true.extend(targets.detach().cpu().numpy().astype(int).tolist())
        self._y_pred.extend(preds.detach().cpu().numpy().astype(int).tolist())

        if store_logits:
            self._logits.append(logits.detach().cpu().numpy())

    def compute(
        self,
        class_names: Optional[List[str]] = None,
        compute_top2: bool = False,
    ) -> ClassificationMetrics:
        y_true = np.array(self._y_true, dtype=int)
        y_pred = np.array(self._y_pred, dtype=int)

        y_logits = None
        if len(self._logits) > 0:
            y_logits = np.concatenate(self._logits, axis=0)

        return compute_classification_metrics(
            y_true=y_true,
            y_pred=y_pred,
            class_names=class_names,
            y_logits=y_logits,
            compute_top2=compute_top2,
        )


def format_metrics_for_logging(metrics: ClassificationMetrics) -> Dict[str, float]:
    """
    Flatten key metrics into a dict (nice for printing/logging).
    """
    out = {
        "accuracy": metrics.accuracy,
        "balanced_accuracy": metrics.balanced_accuracy,
        "f1_macro": metrics.f1_macro,
        "f1_weighted": metrics.f1_weighted,
    }
    if metrics.top2_accuracy is not None:
        out["top2_accuracy"] = metrics.top2_accuracy
    return out


# Backward compatibility alias
class MetricsCalculator:
    """Legacy MetricsCalculator - use EpochMetricAccumulator instead."""
    def __init__(self, num_classes: int, class_names: Optional[List[str]] = None):
        self.num_classes = num_classes
        self.class_names = class_names or [f"Class_{i}" for i in range(num_classes)]
        self._accumulator = EpochMetricAccumulator(num_classes)

    def reset(self):
        self._accumulator.reset()

    def update(self, predictions: torch.Tensor, targets: torch.Tensor, probabilities: Optional[torch.Tensor] = None):
        if probabilities is not None:
            self._accumulator.update(probabilities, targets, store_logits=True)
        else:
            # Convert predictions to one-hot-like logits
            logits = torch.zeros(predictions.size(0), self.num_classes, device=predictions.device)
            logits.scatter_(1, predictions.unsqueeze(1), 1.0)
            self._accumulator.update(logits, targets, store_logits=False)

    def compute(self) -> Dict[str, float]:
        metrics_obj = self._accumulator.compute(class_names=self.class_names, compute_top2=False)
        result = format_metrics_for_logging(metrics_obj)
        
        # Add per-class metrics
        for class_name, class_metrics in metrics_obj.per_class.items():
            result[f'{class_name}_precision'] = class_metrics['precision']
            result[f'{class_name}_recall'] = class_metrics['recall']
            result[f'{class_name}_f1'] = class_metrics['f1']
        
        return result

    def get_confusion_matrix(self) -> np.ndarray:
        metrics_obj = self._accumulator.compute(class_names=self.class_names)
        return metrics_obj.confusion_matrix
