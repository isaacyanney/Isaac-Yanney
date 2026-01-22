# Training Cheat Sheet

## 🚀 Quick Commands

```bash
# Train model
python run.py train --config configs/baseline_config.yaml

# Evaluate model
python run.py eval --config configs/baseline_config.yaml --checkpoint models/resnet18_best.pth

# Or use direct scripts
python -m src.training.train --config configs/baseline_config.yaml
python -m src.training.eval --config configs/baseline_config.yaml --checkpoint models/resnet18_best.pth
```

## 📦 Import Cheat Sheet

```python
# Models
from src.training import SimpleCNN, ResNetClassifier, get_model

# Dataset
from src.training import SurfaceDefectDataset, InferenceDataset

# Metrics
from src.training import MetricsCalculator, AverageMeter

# Utilities
from src.utils import set_seed, load_config, save_config

# Quick model creation
model = get_model('resnet18', num_classes=6, pretrained=True)
model = get_model('simple_cnn', num_classes=6, in_channels=1)
```

## ⚙️ Config Quick Edit

```yaml
# configs/baseline_config.yaml

model:
  name: 'resnet18'          # 'simple_cnn', 'resnet18', 'resnet50'
  
training:
  optimizer:
    lr: 0.0001              # 3e-4 for simple_cnn, 1e-4 for resnet18
  early_stopping:
    metric: 'f1_macro'      # PRIMARY METRIC
    patience: 5
```

## 📊 Metrics Tracked

- **Accuracy** - Standard top-1
- **Macro F1** ⭐ PRIMARY - Treats each class equally
- **Balanced Accuracy** - Robust to imbalance
- **Per-class P/R/F1** - Shows hard classes
- **Confusion Matrix** - Class mixing patterns

## 🎯 Expected Performance

| Model | Val Accuracy | Val Macro F1 | Training Time |
|-------|-------------|--------------|---------------|
| Simple CNN | 50-70% | 0.45-0.65 | 5-10 min |
| ResNet18 | 80-90% | 0.75-0.85 | 15-20 min |

## 📁 Key Files

```
src/training/
  ├── train.py      # Training entry point
  ├── eval.py       # Evaluation entry point
  ├── models.py     # SimpleCNN, ResNetClassifier
  ├── dataset.py    # SurfaceDefectDataset
  └── metrics.py    # MetricsCalculator

src/utils/
  ├── seed.py       # set_seed()
  └── config.py     # load_config()

run.py              # CLI wrapper
configs/baseline_config.yaml
```

## 💡 Pro Tips

✅ Always use `set_seed(42)` for reproducibility

✅ Monitor **Macro F1**, not just accuracy

✅ Save best model based on **Macro F1**

✅ Print per-class metrics to find hard classes

✅ Train Simple CNN first (sanity check)

✅ Use ResNet18 as strong baseline

## 🐛 Troubleshooting

**Model not learning (<40% acc)**
→ Check data loading, labels, normalization

**High loss, NaN gradients**
→ Lower learning rate, add gradient clipping

**Overfitting (train >> val)**
→ Add dropout, reduce model size, more augmentation

**Class imbalance issues**
→ Use class weights, try focal loss

## 📞 Common Patterns

```python
# Programmatic training
from src.utils import load_config, set_seed
from src.training.train import train

set_seed(42)
config = load_config('configs/baseline_config.yaml')
train(config)

# Programmatic evaluation
from src.training.eval import evaluate

metrics, cm = evaluate(config, 'models/resnet18_best.pth')
print(f"Test Macro F1: {metrics['f1_macro']:.4f}")
```
