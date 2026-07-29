> [!IMPORTANT]
> **Historical planning document.** This file records an earlier design phase and is preserved for project history. Statements such as “production-ready,” “senior-level,” and numerical “expected” performance are goals or planning assumptions—not verified deployment results. For the current, evidence-based project status and supported run instructions, start with the [project README](../README.md).

# Baseline Training: Quick Reference

## 🎯 Goal
Establish two credible baselines with production-grade metrics before iterating.

---

## 📊 Two Baselines

| Baseline | Architecture | Purpose | Expected Performance |
|----------|--------------|---------|---------------------|
| **A (Day 1)** | Simple CNN (~2M params) | Sanity check | 50-70% acc, 0.45-0.65 F1 |
| **B (Real)** | ResNet18 (pretrained) | Strong reference | 80-90% acc, 0.75-0.85 F1 |

---

## 🏗️ Model Architectures

### Baseline A: Simple CNN
```python
from src.models.baseline import SimpleCNN

model = SimpleCNN(
    num_classes=6,
    in_channels=1,   # grayscale
    dropout=0.3
)
# Parameters: ~2M
```

**Architecture**: 4 conv blocks → GlobalAvgPool → Linear(256→6)

### Baseline B: ResNet18
```python
from src.models.resnet import TransferLearningModel

model = TransferLearningModel(
    backbone_name='resnet18',
    num_classes=6,
    pretrained=True,
    freeze_backbone=False,
    grayscale_input=True  # Converts 1ch→3ch
)
```

**Architecture**: Gray→RGB → ResNet18 → Linear(512→6)

---

## 📈 Production Metrics

### Tracked Every Epoch

1. **Accuracy** - Standard top-1
2. **Macro F1** ⭐ **PRIMARY** - Treats each class equally
3. **Balanced Accuracy** - Robust to imbalance
4. **Per-Class P/R/F1** - Shows which defects are hard
5. **Confusion Matrix** - Shows class mixing

### Decision Rule

> **Best model = highest validation Macro F1**

Why? Avoids performance dominated by easy classes.

---

## ⚙️ Training Setup

### Simple CNN (Baseline A)
- **Loss**: CrossEntropyLoss
- **Optimizer**: AdamW (lr=3e-4, wd=1e-4)
- **Scheduler**: ReduceLROnPlateau (patience=3)
- **Early Stop**: patience=5 on val F1_macro

### ResNet18 (Baseline B)
- **Loss**: CrossEntropyLoss
- **Optimizer**: AdamW (lr=1e-4, wd=1e-4)
- **Scheduler**: ReduceLROnPlateau (patience=3)
- **Early Stop**: patience=5 on val F1_macro

### Common Settings
- **Batch Size**: 32
- **Max Epochs**: 50
- **Seed**: 42 (reproducibility)
- **Input**: 1×200×200 grayscale

---

## 🚀 Quick Start

### Option 1: Jupyter Notebook (Recommended)
```bash
jupyter notebook notebooks/02_baseline_models.ipynb
```

Includes:
- Full training loop for both baselines
- Side-by-side comparison
- Confusion matrices
- Per-class metric tables

### Option 2: Training Script
```bash
# Simple CNN
python scripts/train.py --config configs/baseline_config.yaml --model simple_cnn

# ResNet18
python scripts/train.py --config configs/baseline_config.yaml --model resnet18
```

---

## 📁 Key Files

| File | Purpose |
|------|---------|
| `src/models/baseline.py` | SimpleCNN (Baseline A) |
| `src/models/resnet.py` | TransferLearningModel (Baseline B) |
| `src/training/metrics.py` | Production metrics (F1_macro, balanced_acc, per-class) |
| `notebooks/02_baseline_models.ipynb` | Complete training notebook |
| `configs/baseline_config.yaml` | Training configuration |
| `docs/BASELINE_STRATEGY.md` | Full documentation |

---

## 📝 Example Output

```
=== Epoch 10/50 ===
Train Loss: 0.3421
Val Loss: 0.4123
Val Accuracy: 0.8567
Val Macro F1: 0.8234 ← PRIMARY METRIC
Val Balanced Accuracy: 0.8456
Learning Rate: 0.000050

Per-Class Metrics:
Class                Precision    Recall       F1-Score    
----------------------------------------------------------
Crazing             0.8912       0.8654       0.8781
Inclusion           0.7234       0.7891       0.7549      ← harder class
Patches             0.8456       0.8123       0.8286
Pitted_surface      0.8234       0.8456       0.8343
Rolled-in_scale     0.7891       0.8012       0.7950
Scratches           0.9123       0.8987       0.9054      ← easier class

✓ Saved best model (val_f1_macro: 0.8234)
```

---

## 🔍 What These Baselines Tell You

### If Simple CNN Fails (<40% acc)
→ **Check your data pipeline or labels**
- Data loading broken?
- Labels incorrect?
- Input normalization wrong?

### If ResNet18 Fails (<70% acc)
→ **Check hyperparameters or data quality**
- Learning rate too high/low?
- Data augmentation too aggressive?
- Class imbalance too severe?

### If Both Work Well
→ **Proceed to improvements**
- Try EfficientNet
- Add focal loss for imbalance
- Experiment with augmentation
- Build ensembles

---

## 💡 Senior-Level Signals

This baseline approach demonstrates maturity by:

✅ **Starting simple** - Day 1 sanity check before complex models

✅ **Using Macro F1** - Not just accuracy (shows you understand imbalance)

✅ **Tracking per-class metrics** - Reveals which defects are hard

✅ **Clean training contract** - Reproducible, well-structured code

✅ **Early stopping on right metric** - F1_macro, not loss

✅ **Documenting decisions** - "We use Macro F1 to avoid easy-class domination"

---

## 🎓 Interview Talking Points

**"Why two baselines?"**
> "Simple CNN is a sanity check - if it can't learn, my pipeline is broken. ResNet18 is my strong reference - it's hard to beat without major changes. This mirrors real ML work: start simple, establish a strong benchmark, then iterate."

**"Why Macro F1?"**
> "Accuracy can be dominated by easy classes. Macro F1 treats each defect type equally, which matters in industrial inspection where all defects are critical."

**"Why ResNet18 over ResNet50?"**
> "ResNet18 is faster, easier to explain, and provides a credible benchmark. It's my 'strong default' - if I can't beat it with a fancy architecture, the fancy architecture isn't worth it."

---

## ⏱️ Expected Timeline

| Task | Time |
|------|------|
| Simple CNN training | 5-10 min |
| ResNet18 training | 15-20 min |
| Analysis & comparison | 10 min |
| **Total** | **~30-40 min** |

Fast iteration = better debugging!
