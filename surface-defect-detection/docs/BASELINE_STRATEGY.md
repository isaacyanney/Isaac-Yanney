# Baseline Models: Training Strategy

## Overview

This document outlines our baseline training strategy for surface defect detection. We establish **two baselines** to ensure clean, reproducible results and credible performance benchmarks.

## Baseline Strategy

### Why Two Baselines?

**Baseline A (Day 1)**: Simple CNN
- **Purpose**: Sanity check pipeline + catch data/label issues quickly
- **Speed**: Trains fast on CPU/GPU
- **Value**: If this model can't learn → your data pipeline or labels are wrong
- **Expected**: Reasonable performance (50-70% accuracy) - establishes floor

**Baseline B (Real)**: ResNet18 Transfer Learning  
- **Purpose**: Strong performance fast + credible comparison point for later improvements
- **Speed**: Fast convergence with ImageNet pretrained weights
- **Value**: Industry-standard baseline that's hard to beat
- **Expected**: Strong performance (80-90%+ accuracy) - sets the bar

This mirrors real-world ML work: **start simple → establish strong reference → iterate**.

---

## Baseline A: Simple CNN

### Architecture (for 1×200×200 grayscale)

```
Input (1×200×200)
    ↓
Conv Block 1: 1 → 32  (200×200 → 100×100)
    ↓
Conv Block 2: 32 → 64  (100×100 → 50×50)
    ↓
Conv Block 3: 64 → 128  (50×50 → 25×25)
    ↓
Conv Block 4: 128 → 256  (25×25 → 12×12)
    ↓
Global Average Pooling  (256)
    ↓
Dropout (0.3)
    ↓
Linear Classifier  (6 classes)
```

**Each Conv Block**: Conv2d → BatchNorm → ReLU → MaxPool

**Parameters**: ~2M (modest, trains fast)

### Training Setup

- **Loss**: CrossEntropyLoss (standard multi-class)
- **Optimizer**: AdamW (lr=3e-4, weight_decay=1e-4)
- **Scheduler**: ReduceLROnPlateau (factor=0.5, patience=3)
- **Early Stopping**: patience=5 on validation Macro F1

### Implementation

```python
from src.models.baseline import SimpleCNN

model = SimpleCNN(
    num_classes=6,
    in_channels=1,  # grayscale
    dropout=0.3
)

print(f"Parameters: {model.count_parameters():,}")
```

**Why This Is Good**:
- If this model can't learn → data pipeline or labels are wrong
- Gives a baseline you can beat later with transfer learning
- Fast iteration for debugging

---

## Baseline B: ResNet18 Transfer Learning

### Why ResNet18 First?

1. **Strong "default"** for classification
2. **Fast** - trains quickly, converges faster than larger models
3. **Interview-friendly** - well-understood, easy to explain
4. **Great benchmark** - credible comparison point

### Handling Grayscale Images

**Option 1 (Recommended)**: Convert grayscale → 3 channels

- Duplicate channel: (1,H,W) → (3,H,W)
- Works with ImageNet pretrained weights **directly**
- Simpler and less error-prone

**Option 2**: Change first conv layer to 1 channel

- Slightly cleaner academically
- Slightly more code risk
- Requires modifying model architecture

**We use Option 1** for speed + simplicity.

### Architecture

```
Input (1×200×200)
    ↓
Grayscale → RGB Conversion  (3×200×200)
    ↓
ResNet18 Backbone (pretrained on ImageNet)
    ↓
Global Average Pooling  (512)
    ↓
Linear Classifier  (6 classes)
```

### Training Setup

- **Loss**: CrossEntropyLoss
- **Optimizer**: AdamW (lr=1e-4, weight_decay=1e-4)
  - _Alternative_: SGD with momentum (lr=0.01, momentum=0.9) sometimes achieves better final accuracy but requires more tuning
- **Scheduler**: ReduceLROnPlateau (factor=0.5, patience=3)
- **Early Stopping**: patience=5 on validation Macro F1

### Implementation

```python
from src.models.resnet import TransferLearningModel

model = TransferLearningModel(
    backbone_name='resnet18',
    num_classes=6,
    pretrained=True,
    freeze_backbone=False,  # Fine-tune entire network
    grayscale_input=True    # Converts 1-channel to 3-channel
)
```

---

## Metrics: Production-Grade Tracking

**Accuracy alone hides problems.** We track metrics that reveal:
- Class confusion
- Failure modes
- Imbalance sensitivity

### Reported Metrics (Every Epoch)

#### 1. Accuracy
- Standard top-1 classification accuracy

#### 2. **Macro F1 (MOST IMPORTANT)**
- Average F1 across classes
- **Why**: Treats each defect class equally
- **Decision Rule**: Use this as "best checkpoint" metric

#### 3. Per-Class Precision / Recall / F1
- **Why**: "Scratches" might be easy while "Inclusion" is hard
- Shows which defects need improvement

#### 4. Confusion Matrix (validation set)
- **Why**: Shows which defects are getting mixed up
- Great for documenting in README later

#### 5. Balanced Accuracy
- **Why**: Robust when classes are imbalanced
- Alternative to Macro F1 for highly imbalanced datasets

### Decision Rule: What Metric Determines "Best Model"?

**Use Macro F1 on validation as your "best checkpoint" metric.**

In your README you'll write:

> _"We select the best model by validation macro-F1 to avoid performance being dominated by easy classes."_

**That single sentence signals maturity.**

---

## Training Loop Contract

### Clean Interface

Our training loop maintains a clean contract to keep the codebase maintainable:

```python
def train_one_epoch(model, loader, criterion, optimizer, device, epoch):
    """Train for one epoch. Returns average loss."""
    pass

def evaluate(model, loader, criterion, device, class_names, phase='Val'):
    """Evaluate model. Returns metrics dict and confusion matrix."""
    pass

def train_model(model, train_loader, val_loader, criterion, optimizer, 
                scheduler, device, num_epochs, patience, class_names, save_path):
    """Complete training loop with early stopping."""
    pass
```

### Key Features

1. **Reproducibility**: Seed everything (torch, numpy, random)
2. **Logging**: Config saved to YAML or dict
3. **Checkpointing**: Best model saved based on Macro F1
4. **Early Stopping**: Patience=5 on Macro F1
5. **Progress Tracking**: tqdm progress bars with live metrics
6. **Per-Class Reporting**: Shows which defects are hardest

---

## Usage

### Quick Start

**Option 1**: Use the notebook
```bash
jupyter notebook notebooks/02_baseline_models.ipynb
```

**Option 2**: Use training script
```bash
# Train Simple CNN (Baseline A)
python scripts/train.py --config configs/baseline_config.yaml --model simple_cnn

# Train ResNet18 (Baseline B)
python scripts/train.py --config configs/baseline_config.yaml --model resnet18
```

### Configuration

Edit `configs/baseline_config.yaml`:

```yaml
model:
  name: 'resnet18'  # or 'simple_cnn'
  pretrained: true
  
training:
  optimizer:
    lr: 0.0001  # 3e-4 for simple_cnn, 1e-4 for resnet18
  early_stopping:
    metric: 'f1_macro'  # PRIMARY METRIC
    patience: 5
```

---

## Expected Results

### Baseline A: Simple CNN
- **Validation Accuracy**: 50-70%
- **Validation Macro F1**: 0.45-0.65
- **Training Time**: ~5-10 minutes on GPU
- **Purpose**: Sanity check - if it can't learn, debug data/labels

### Baseline B: ResNet18
- **Validation Accuracy**: 80-90%+
- **Validation Macro F1**: 0.75-0.85+
- **Training Time**: ~15-20 minutes on GPU
- **Purpose**: Strong reference - hard to beat without major changes

---

## Next Steps After Baseline

Once baselines are established, use them as comparison points for:

1. **Advanced Architectures**
   - EfficientNet (better accuracy/efficiency trade-off)
   - Vision Transformers (if you have enough data)
   
2. **Class Imbalance Handling**
   - Focal Loss (down-weights easy examples)
   - Class Weights (up-weight minority classes)
   
3. **Augmentation Strategies**
   - Domain-specific transforms (industrial defects)
   - Test-time augmentation (TTA)
   
4. **Ensemble Methods**
   - Model averaging
   - Stacking different architectures

---

## Key Takeaways

✅ **Two baselines**: Simple CNN (sanity) + ResNet18 (reference)

✅ **Macro F1 as primary metric**: Treats all defect classes equally

✅ **Production-grade metrics**: Per-class P/R/F1, confusion matrix, balanced accuracy

✅ **Clean training loop**: Reproducible, well-logged, easy to maintain

✅ **Fast iteration**: Baselines train in <30 minutes combined

This approach demonstrates **senior-level thinking** by:
- Establishing credible baselines before optimization
- Using metrics that reveal actual failure modes
- Maintaining clean, reproducible code
- Documenting decisions clearly
