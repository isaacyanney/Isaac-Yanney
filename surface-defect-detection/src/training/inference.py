 
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
from PIL import Image

from .models import ModelConfig, build_model
from .transforms import TransformConfig, build_transforms


@dataclass(frozen=True)
class InferenceConfig:
    checkpoint_path: Path = Path("runs/neu_defect_baseline/best.pt")
    model_name: str = "resnet18"
    image_size: int = 224


class DefectPredictor:
    """
    Loads a trained checkpoint and runs prediction on a single image.
    """

    def __init__(self, cfg: InferenceConfig, device: str | None = None):
        self.cfg = cfg
        self.device = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))

        if not cfg.checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {cfg.checkpoint_path}")

        ckpt = torch.load(cfg.checkpoint_path, map_location="cpu")
        self.class_to_idx: Dict[str, int] = ckpt.get("class_to_idx", {})
        if not self.class_to_idx:
            raise ValueError("Checkpoint missing class_to_idx mapping.")

        self.idx_to_class = {v: k for k, v in self.class_to_idx.items()}
        self.class_names: List[str] = [self.idx_to_class[i] for i in range(len(self.idx_to_class))]

        # Build model (pretrained=False because we load weights from checkpoint)
        model_cfg = ModelConfig(name=cfg.model_name, num_classes=len(self.class_names), pretrained=False)
        self.model = build_model(model_cfg).to(self.device)
        self.model.load_state_dict(ckpt["model_state"])
        self.model.eval()

        # Transforms must match model input type
        model_input = "rgb3" if cfg.model_name in ("resnet18",) else "gray1"
        tf_cfg = TransformConfig(model_input=model_input, image_size=cfg.image_size, use_augmentation=False)
        _, self.val_tf = build_transforms(tf_cfg)

    def _load_pil(self, image: Image.Image) -> Image.Image:
        # Your dataset loader uses grayscale ("L"), but for inference we accept anything and normalize.
        # Convert to grayscale to match training distribution, then transforms will convert to RGB if needed.
        return image.convert("L")

    @torch.no_grad()
    def predict(self, image: Image.Image, top_k: int = 3) -> Dict:
        pil = self._load_pil(image)
        x = self.val_tf(pil).unsqueeze(0).to(self.device)  # (1, C, H, W)

        logits = self.model(x)
        probs = F.softmax(logits, dim=1).squeeze(0)  # (C,)

        conf, idx = torch.max(probs, dim=0)
        pred_idx = int(idx.item())
        pred_class = self.idx_to_class[pred_idx]
        pred_conf = float(conf.item())

        k = max(1, min(top_k, probs.numel()))
        top_probs, top_idxs = torch.topk(probs, k=k)
        topk = [
            {"class": self.idx_to_class[int(i.item())], "confidence": float(p.item())}
            for p, i in zip(top_probs, top_idxs)
        ]

        return {
            "prediction": {"class": pred_class, "confidence": pred_conf},
            "top_k": topk,
        }
