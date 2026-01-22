# Consolidated Training Structure

## Overview

Reorganized codebase with a **cleaner, more intuitive structure** that consolidates training-related modules.

## New Structure

```
src/
  training/           # All training-related code
    train.py          # Training script (entry point)
    eval.py           # Evaluation script
    models.py         # Model architectures (SimpleCNN, ResNetClassifier)
    dataset.py        # Dataset classes
    metrics.py        # Production metrics (Macro F1, per-class, etc.)
    losses.py         # Loss functions
    __init__.py
  
  utils/              # Utility modules
    seed.py           # Reproducibility (set_seed)
    config.py         # Configuration loading (load_config)
    __init__.py
```

## Key Components

### 🏗️ Models (`src/training/models.py`)

**SimpleCNN** - Baseline A (Day 1 sanity check)
```python
from src.training import SimpleCNN

model = SimpleCNN(num_classes=6, in_channels=1, dropout=0.3)
print(f"Parameters: {model.count_parameters():,}")
```

**ResNetClassifier** - Baseline B (Real baseline)
```python
from src.training import ResNetClassifier

model = ResNetClassifier(
    backbone='resnet18',
    num_classes=6,
    pretrained=True,
    grayscale_input=True
)
```

**Factory Function**
```python
from src.training import get_model

# Simple CNN
model = get_model('simple_cnn', num_classes=6, in_channels=1)

# ResNet18
model = get_model('resnet18', num_classes=6, pretrained=True)
```

### 📊 Dataset (`src/training/dataset.py`)

```python
from src.training import SurfaceDefectDataset

dataset = SurfaceDefectDataset(
    root_dir='data/NEU-DET/train',
    transform=transforms,
    class_names=['Crazing', 'Inclusion', ...]
)

# Get class statistics
counts = dataset.get_class_counts()
weights = dataset.get_class_weights()  # For handling imbalance
```

### 📈 Metrics (`src/training/metrics.py`)

Production-grade metrics that reveal failure modes:

```python
from src.training import MetricsCalculator

metrics_calc = MetricsCalculator(num_classes=6, class_names=class_names)

# Update with predictions
metrics_calc.update(predictions, targets, probabilities)

# Compute all metrics
metrics = metrics_calc.compute()
print(f"Macro F1: {metrics['f1_macro']:.4f}")  # PRIMARY METRIC
print(f"Balanced Accuracy: {metrics['balanced_accuracy']:.4f}")

# Get per-class metrics
for class_name in class_names:
    print(f"{class_name}: P={metrics[f'{class_name}_precision']:.4f}")

# Get confusion matrix
cm = metrics_calc.get_confusion_matrix()
```

### ⚙️ Utilities

**Reproducibility** (`src/utils/seed.py`)
```python
from src.utils import set_seed

set_seed(42)  # All random operations now reproducible
```

**Configuration** (`src/utils/config.py`)
```python
from src.utils import load_config, save_config

config = load_config('configs/baseline_config.yaml')
print(config['training']['optimizer']['lr'])

save_config(config, 'experiments/exp1/config.yaml')
```

## Usage

### Training

**Option 1: Direct script**
```bash
python -m src.training.train --config configs/baseline_config.yaml
```

**Option 2: CLI wrapper** (simpler)
```bash
python run.py train --config configs/baseline_config.yaml
```

**Option 3: Programmatic**
```python
from src.utils import load_config
from src.training.train import train

config = load_config('configs/baseline_config.yaml')
train(config)
```

### Evaluation

**Option 1: Direct script**
```bash
python -m src.training.eval \
    --config configs/baseline_config.yaml \
    --checkpoint models/resnet18_best.pth
```

**Option 2: CLI wrapper**
```bash
python run.py eval \
    --config configs/baseline_config.yaml \
    --checkpoint models/resnet18_best.pth
```

**Option 3: Programmatic**
```python
from src.utils import load_config
from src.training.eval import evaluate

config = load_config('configs/baseline_config.yaml')
metrics, cm = evaluate(config, 'models/resnet18_best.pth')
```

## Configuration

Edit `configs/baseline_config.yaml`:

```yaml
seed: 42

data:
  root_dir: 'data/NEU-DET'
  num_classes: 6
  class_names: ['Crazing', 'Inclusion', 'Patches', ...]
  img_size: 200
  batch_size: 32

model:
  name: 'resnet18'  # 'simple_cnn', 'resnet18', 'resnet50'
  pretrained: true
  in_channels: 1
  dropout: 0.3

training:
  num_epochs: 50
  optimizer:
    type: 'adamw'
    lr: 0.0001
    weight_decay: 0.0001
  scheduler:
    type: 'reduce_on_plateau'
    patience: 3
  early_stopping:
    patience: 5
    metric: 'f1_macro'  # PRIMARY METRIC

checkpoint:
  save_dir: 'models'
  monitor: 'f1_macro'
```

## Example Workflow

```bash
# 1. Train Simple CNN (Baseline A)
python run.py train --config configs/baseline_config.yaml

# 2. Evaluate on test set
python run.py eval \
    --config configs/baseline_config.yaml \
    --checkpoint models/resnet18_best.pth

# Output:
# ✓ Loaded checkpoint from epoch 23
#   Best Val Macro F1: 0.8234
#
# Test samples: 300
#
# EVALUATION RESULTS
# ==================
# Overall Metrics:
#   Accuracy: 0.8567
#   Macro F1: 0.8234 ← PRIMARY METRIC
#   Balanced Accuracy: 0.8456
#
# Per-Class Metrics:
# Crazing             0.8912       0.8654       0.8781
# Inclusion           0.7234       0.7891       0.7549
# ...
```

## Advantages of New Structure

✅ **Cleaner Organization** - All training code in one place

✅ **Simpler Imports** - `from src.training import get_model`

✅ **Less Nesting** - Flatter hierarchy, easier navigation

✅ **Better Modularity** - Clear separation of concerns

✅ **Production-Ready** - Professional structure used in real projects

✅ **Easy to Extend** - Add new models/metrics in single files

## Migration from Old Structure

Old imports:
```python
from src.data import SurfaceDefectDataset
from src.models.baseline import BaselineCNN
from src.models.resnet import TransferLearningModel
```

New imports (simpler):
```python
from src.training import SurfaceDefectDataset
from src.training import SimpleCNN, ResNetClassifier
# or
from src.training import get_model
```

Backward compatibility aliases:
```python
BaselineCNN = SimpleCNN  # Still works
TransferLearningModel = ResNetClassifier  # Still works
```

## Files Reference

| File | Purpose | Key Functions/Classes |
|------|---------|----------------------|
| `src/training/train.py` | Training loop | `train()`, `train_one_epoch()`, `evaluate()` |
| `src/training/eval.py` | Evaluation | `evaluate()`, `plot_confusion_matrix()` |
| `src/training/models.py` | Model architectures | `SimpleCNN`, `ResNetClassifier`, `get_model()` |
| `src/training/dataset.py` | Dataset classes | `SurfaceDefectDataset`, `InferenceDataset` |
| `src/training/metrics.py` | Production metrics | `MetricsCalculator`, `AverageMeter` |
| `src/utils/seed.py` | Reproducibility | `set_seed()` |
| `src/utils/config.py` | Configuration | `load_config()`, `save_config()` |
| `run.py` | CLI wrapper | Entry point for train/eval |

## Next Steps

1. **Train baselines**
   ```bash
   python run.py train --config configs/baseline_config.yaml
   ```

2. **Evaluate results**
   ```bash
   python run.py eval --config configs/baseline_config.yaml \
       --checkpoint models/resnet18_best.pth
   ```

3. **Iterate**
   - Try different models
   - Adjust hyperparameters
   - Add custom augmentation
   - Experiment with loss functions

4. **Deploy**
   - Use trained model in FastAPI
   - Build inference pipeline
   - Create production service
