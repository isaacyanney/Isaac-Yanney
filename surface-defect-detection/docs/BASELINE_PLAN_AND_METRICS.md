# Baseline Model Plan & Metric Definitions

## Overview

This document defines:
1. **Baseline Model Strategy** - Two-tier approach for credible benchmarks
2. **Metric Definitions** - Production-grade metrics with formulas and interpretations
3. **Decision Rules** - How to select best models
4. **Performance Targets** - Expected baselines

---

## Part 1: Baseline Model Strategy

### Why Two Baselines?

Establishing two baselines mirrors real ML workflows:
- **Start simple** → catch data/pipeline issues early
- **Establish strong reference** → hard to beat without major changes
- **Iterate systematically** → compare against known baselines

### Baseline A: Simple CNN (Day 1 Sanity Check)

**Purpose:** Verify data pipeline works. If it fails, data/labels are wrong.

**Architecture:**
```
Input: (B, 1, 200, 200)  [grayscale]
  ↓
Conv Block 1: 1 → 32    [200×200 → 100×100]
Conv Block 2: 32 → 64   [100×100 → 50×50]
Conv Block 3: 64 → 128  [50×50 → 25×25]
Conv Block 4: 128 → 256 [25×25 → 12×12]
  ↓
Global Average Pooling: (B, 256, 1, 1) → (B, 256)
  ↓
Dropout(0.3)
  ↓
Linear: 256 → 6 (output logits)
```

**Each Conv Block:**
```
Conv2d(k=3, p=1) → BatchNorm → ReLU → MaxPool2d(k=2, s=2)
```

**Specifications:**
| Property | Value |
|----------|-------|
| Parameters | ~2M |
| Training Time | 5-10 min |
| Expected Accuracy | 50-70% |
| Expected Macro F1 | 0.45-0.65 |
| GPU Memory | ~1 GB |

**Training Setup:**
- Loss: CrossEntropyLoss
- Optimizer: AdamW (lr=3e-4, wd=1e-4)
- Scheduler: ReduceLROnPlateau (patience=3)
- Early Stop: patience=5 on Macro F1

**When to Use:**
- ✅ First run to check pipeline
- ✅ Quick iteration during development
- ✅ Minimal resource requirements
- ✅ Diagnostic: if fails, debug data

**Code:**
```python
from src.training import SimpleCNN

model = SimpleCNN(num_classes=6, in_channels=1, dropout=0.3)
print(f"Parameters: {model.count_parameters():,}")  # ~2M
```

---

### Baseline B: ResNet18 Transfer Learning (Real Baseline)

**Purpose:** Strong performance fast. Hard to beat without major changes.

**Architecture:**
```
Input: (B, 1, 200, 200)  [grayscale]
  ↓
Grayscale → RGB Conversion: (B, 3, 200, 200)  [duplicate channel]
  ↓
ResNet18 (pretrained on ImageNet)
  - Stage 0: Conv + BatchNorm + ReLU + MaxPool
  - Stage 1: 2× Residual blocks (64 filters)
  - Stage 2: 2× Residual blocks (128 filters)  [stride=2]
  - Stage 3: 2× Residual blocks (256 filters)  [stride=2]
  - Stage 4: 2× Residual blocks (512 filters)  [stride=2]
  ↓
Global Average Pooling: (B, 512, 1, 1) → (B, 512)
  ↓
Linear: 512 → 6 (output logits)
```

**Grayscale Handling (Option 1 - Used Here):**
- Convert 1-channel → 3-channel by duplicating channel
- Benefits: Works with ImageNet pretrained weights directly
- Alternative: Modify first conv layer (more complex)

**Specifications:**
| Property | Value |
|----------|-------|
| Parameters | ~11M |
| Backbone | ResNet18 (pretrained ImageNet) |
| Training Time | 15-20 min |
| Expected Accuracy | 80-90%+ |
| Expected Macro F1 | 0.75-0.85+ |
| GPU Memory | ~2-3 GB |

**Training Setup:**
- Loss: CrossEntropyLoss
- Optimizer: AdamW (lr=1e-4, wd=1e-4)
  - Alternative: SGD (lr=0.01, momentum=0.9) for better final accuracy
- Scheduler: ReduceLROnPlateau (patience=3)
- Early Stop: patience=5 on Macro F1

**Fine-tuning Strategy:**
1. Initially freeze backbone (optional)
2. Fine-tune entire network (recommended for this task)
3. Use lower learning rate than random initialization

**When to Use:**
- ✅ Strong baseline after sanity check
- ✅ Credible comparison point
- ✅ Production-ready starting point
- ✅ Well-understood architecture

**Code:**
```python
from src.training import ResNetClassifier

model = ResNetClassifier(
    backbone='resnet18',
    num_classes=6,
    pretrained=True,        # ImageNet pretrained
    grayscale_input=True    # Converts 1ch → 3ch
)
```

---

### Comparison Matrix

| Aspect | Baseline A | Baseline B |
|--------|-----------|-----------|
| **Model** | Simple CNN | ResNet18 |
| **Purpose** | Sanity check | Strong reference |
| **Parameters** | ~2M | ~11M |
| **Training Time** | 5-10 min | 15-20 min |
| **Expected Accuracy** | 50-70% | 80-90%+ |
| **Expected Macro F1** | 0.45-0.65 | 0.75-0.85+ |
| **GPU Memory** | ~1 GB | ~2-3 GB |
| **Pretrained Weights** | None | ImageNet |
| **Interpretability** | High | Medium |
| **Production Ready** | No | Yes |

---

## Part 2: Production-Grade Metrics

### Why These Metrics?

**Accuracy alone hides problems:**
- Dominated by easy classes
- Masks class imbalance issues
- Doesn't show confusion patterns

**Production metrics reveal:**
- Class-specific performance
- Failure modes
- Imbalance sensitivity
- Which defects are hard

---

### Metric 1: Accuracy (Top-1)

**Definition:**
$$\text{Accuracy} = \frac{\text{# Correct Predictions}}{\text{Total Predictions}}$$

**Formula:**
$$\text{Accuracy} = \frac{1}{N}\sum_{i=1}^{N}[\hat{y}_i = y_i]$$

Where:
- $N$ = total samples
- $\hat{y}_i$ = predicted class
- $y_i$ = true class
- $[\cdot]$ = indicator function (1 if true, 0 if false)

**Range:** 0 to 1 (or 0-100%)

**Interpretation:**
- Simple: % of correct predictions
- **Limitation**: Can be high even if specific classes are wrong
- **Example**: 85% accuracy might mean 95% on easy classes, 70% on hard ones

**When to Use:**
- ✅ Quick baseline metric
- ❌ Not enough alone (use with other metrics)

---

### Metric 2: Macro F1 (PRIMARY METRIC) ⭐

**Definition:**
$$\text{Macro F1} = \frac{1}{K}\sum_{k=1}^{K}F1_k$$

Where $F1_k$ is F1-score for class $k$.

**Expanded:**
$$\text{Macro F1} = \frac{1}{K}\sum_{k=1}^{K}\frac{2 \cdot \text{Precision}_k \cdot \text{Recall}_k}{\text{Precision}_k + \text{Recall}_k}$$

**Range:** 0 to 1

**Why This Is Primary:**
- ✅ Treats each class equally (fair for imbalanced data)
- ✅ Balances precision and recall
- ✅ Penalizes poor performance on any class
- ✅ Industry standard for multi-class problems

**Interpretation:**
- 0.8-1.0: Excellent (model learned well)
- 0.6-0.8: Good (usable in production)
- 0.4-0.6: Fair (marginal performance)
- <0.4: Poor (needs improvement)

**Example:**
```
3-class problem:
  Class 0 (Crazing):    F1 = 0.90
  Class 1 (Inclusion):  F1 = 0.70  ← harder class
  Class 2 (Scratches):  F1 = 0.95

Macro F1 = (0.90 + 0.70 + 0.95) / 3 = 0.85

Note: Accuracy might be 0.88 if Class 1 is small
      But Macro F1 = 0.85 shows we're struggling with Inclusion
```

**Decision Rule:**
> **Best model = highest validation Macro F1**

**Code:**
```python
metrics = metrics_calc.compute()
best_f1_macro = metrics['f1_macro']  # Use this for model selection

# Save checkpoint when this improves
if val_metrics['f1_macro'] > best_val_f1_macro:
    best_val_f1_macro = val_metrics['f1_macro']
    torch.save(checkpoint, save_path)
```

---

### Metric 3: Per-Class Precision, Recall, F1

**Precision (Per-Class):**
$$\text{Precision}_k = \frac{\text{TP}_k}{\text{TP}_k + \text{FP}_k}$$

"Of predicted positives for class k, how many were correct?"
- High precision: Few false alarms
- Example: 0.95 precision on Scratches → rarely misidentify non-scratches as scratches

**Recall (Per-Class):**
$$\text{Recall}_k = \frac{\text{TP}_k}{\text{TP}_k + \text{FN}_k}$$

"Of actual class k samples, how many did we find?"
- High recall: Few missed cases
- Example: 0.80 recall on Inclusion → found 80% of inclusion defects

**F1-Score (Per-Class):**
$$\text{F1}_k = \frac{2 \cdot \text{Precision}_k \cdot \text{Recall}_k}{\text{Precision}_k + \text{Recall}_k}$$

Harmonic mean of precision and recall (balanced measure)

**Interpretation Table:**
```
Class               Precision   Recall    F1      Interpretation
────────────────────────────────────────────────────────────────
Crazing             0.92        0.88      0.90    ✅ Well-balanced
Inclusion           0.75        0.65      0.70    ⚠️  Hard class, needs work
Patches             0.88        0.92      0.90    ✅ Good coverage
Pitted_surface      0.85        0.82      0.83    ✅ Reasonable
Rolled-in_scale     0.80        0.75      0.77    ⚠️  Tricky class
Scratches           0.95        0.98      0.96    ✅ Easy class
```

**What This Tells You:**
- Easy classes (high F1): Scratches (0.96)
- Hard classes (low F1): Inclusion (0.70)
- Trade-off classes: High precision (few false alarms) OR high recall (fewer misses)

**Decision Making:**
- **For safety-critical applications** (e.g., defects can break product):
  - Prioritize **Recall** (don't miss defects)
  - "Better false alarm than missed defect"

- **For efficiency** (false alarms costly):
  - Prioritize **Precision** (avoid false alarms)
  - "Better miss than waste inspection time"

**Code:**
```python
metrics = metrics_calc.compute()

for class_name in class_names:
    precision = metrics[f'{class_name}_precision']
    recall = metrics[f'{class_name}_recall']
    f1 = metrics[f'{class_name}_f1']
    
    print(f"{class_name:20s} P={precision:.4f} R={recall:.4f} F1={f1:.4f}")
```

---

### Metric 4: Confusion Matrix

**Definition:** Matrix showing predicted vs. actual labels.

**Example (6×6 for 6-class problem):**
```
                Predicted →
Actual          Crazing  Inclusion  Patches  Pitted  Scale  Scratches
   ↓
Crazing          95       2         1        2       0       0
Inclusion        5        52        3        10      8       2
Patches          1        3         88       2       1       5
Pitted_surface   3        8         2        79      3       5
Rolled-in_scale  1        5         2        4       81      7
Scratches        0        0         3        1       1       95
```

**Interpretation:**
- **Diagonal** (bright spots): Correct predictions
- **Off-diagonal** (dark spots): Misclassifications
- **Row sums**: Total samples of each class
- **Column sums**: Total predictions for each class

**Reading Patterns:**
```
Row: Inclusion [5, 52, 3, 10, 8, 2]
  → Inclusion often confused with:
    - Pitted_surface (10 cases)
    - Rolled-in_scale (8 cases)
  → Action: Review boundary cases, improve augmentation

Column: Inclusion [2, 52, 3, 8, 5, 0]
  → Model predicts "Inclusion" for:
    - Actual Crazing (2 cases)
    - Rolled-in_scale (5 cases)
  → Action: May need stronger visual features
```

**Insights:**
- Symmetric confusions: Classes look similar visually
- Asymmetric confusions: Model bias toward one class

**Code:**
```python
import seaborn as sns
import matplotlib.pyplot as plt

cm = metrics_calc.get_confusion_matrix()

plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=class_names,
            yticklabels=class_names)
plt.title('Confusion Matrix')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.show()
```

---

### Metric 5: Balanced Accuracy

**Definition:**
$$\text{Balanced Accuracy} = \frac{1}{K}\sum_{k=1}^{K}\text{Recall}_k$$

Average recall across all classes.

**Why It Matters:**
- Unaffected by class imbalance
- Penalizes poor performance on minority classes
- Useful when classes have very different sizes

**Comparison with Macro F1:**
```
Balanced Accuracy: Average Recall across classes
→ Focuses on "do we find each class?"

Macro F1: Average F1 across classes
→ Balances finding each class AND precision

Both are good; Macro F1 is primary.
```

**Range:** 0 to 1

**Interpretation:**
- Similar to Macro F1 philosophically
- Use as secondary confirmation metric

**Code:**
```python
from sklearn.metrics import balanced_accuracy_score

ba = balanced_accuracy_score(targets, predictions)
print(f"Balanced Accuracy: {ba:.4f}")
```

---

## Part 3: Decision Rules

### Rule 1: Model Selection

**PRIMARY:** Use **Macro F1** on validation set

```python
# During training
best_val_f1_macro = 0.0

for epoch in range(num_epochs):
    val_metrics = evaluate(model, val_loader)
    
    if val_metrics['f1_macro'] > best_val_f1_macro:
        best_val_f1_macro = val_metrics['f1_macro']
        torch.save(model.state_dict(), 'best_model.pth')
        print(f"✓ New best: Macro F1 = {best_val_f1_macro:.4f}")
```

**Why NOT use loss?**
- Loss ≠ Metric performance
- Can decrease while metrics worsen
- Macro F1 directly measures goal

**Why NOT use accuracy?**
- Hides class imbalance
- Can be high while some classes fail

---

### Rule 2: Interpreting Per-Class Metrics

**Step 1: Identify hard classes**
```
Class             F1    Level
──────────────────────────────
Scratches        0.96  ✅ Easy
Crazing          0.90  ✅ Easy
Patches          0.88  ✅ Good
Pitted_surface   0.82  ⚠️  OK
Rolled-in_scale  0.77  ⚠️  Hard
Inclusion        0.70  ❌ Very hard
```

**Step 2: Investigate hard classes**
- Look at confusion matrix
- What are they confused with?
- Are those classes visually similar?

**Step 3: Plan improvements**
- Better augmentation for hard class
- Increase focal loss weight for hard class
- Collect more training data for hard class
- Adjust threshold if precision/recall trade-off

---

### Rule 3: Early Stopping

**Configuration:**
```yaml
early_stopping:
  metric: 'f1_macro'      # What to monitor
  patience: 5             # Wait 5 epochs without improvement
  mode: 'max'             # Maximize (not minimize)
```

**Behavior:**
```
Epoch 1:  Val Macro F1 = 0.45 → New best, save
Epoch 2:  Val Macro F1 = 0.50 → New best, save
Epoch 3:  Val Macro F1 = 0.48 → No improvement (patience=1)
Epoch 4:  Val Macro F1 = 0.47 → No improvement (patience=2)
Epoch 5:  Val Macro F1 = 0.49 → No improvement (patience=3)
Epoch 6:  Val Macro F1 = 0.46 → No improvement (patience=4)
Epoch 7:  Val Macro F1 = 0.45 → No improvement (patience=5)
→ STOP! Load best from Epoch 2 (F1=0.50)
```

---

## Part 4: Performance Targets & Benchmarks

### Baseline A (Simple CNN)

**Expected Performance:**
```
Accuracy:           50-70%
Macro F1:           0.45-0.65
Balanced Accuracy:  0.48-0.68
Training Time:      5-10 min (GPU)
```

**Meaning:**
- Sanity check passes
- Model learns something
- Confidence that pipeline works

**Target Criteria - Pass:**
- ✅ Accuracy > 40%
- ✅ Macro F1 > 0.35
- ✅ Trains without errors

**If it fails (<40% acc):**
- ❌ Check data loading
- ❌ Check labels
- ❌ Check normalization
- ❌ Check train/val split

---

### Baseline B (ResNet18)

**Expected Performance:**
```
Accuracy:           80-90%+
Macro F1:           0.75-0.85+
Balanced Accuracy:  0.77-0.87+
Training Time:      15-20 min (GPU)
```

**Meaning:**
- Strong reference baseline
- Hard to beat without major changes
- Production-ready for simple deployments

**Target Criteria - Good:**
- ✅ Accuracy > 80%
- ✅ Macro F1 > 0.75
- ✅ Per-class F1 > 0.65 (all classes)

**Per-Class Targets:**
```
Goal: All classes F1 > 0.70
Stretch Goal: All classes F1 > 0.80
```

---

### Improvement Path (Beyond Baselines)

**After establishing baselines, target improvements:**

| Approach | Expected Gain | Effort |
|----------|---------------|--------|
| Better augmentation | +2-5% F1 | Low |
| Focal loss (imbalance) | +3-8% F1 | Low |
| Larger backbone (ResNet50) | +3-7% F1 | Medium |
| Ensemble of models | +5-10% F1 | High |
| More training data | +5-15% F1 | Very High |

---

## Part 5: Metrics Implementation

### Quick Reference: Metric Computation

```python
from src.training import MetricsCalculator

# Initialize
metrics_calc = MetricsCalculator(
    num_classes=6,
    class_names=['Crazing', 'Inclusion', 'Patches', ...]
)

# Accumulate predictions
for images, targets in val_loader:
    outputs = model(images)
    probs = torch.softmax(outputs, dim=1)
    _, preds = torch.max(outputs, 1)
    
    metrics_calc.update(preds, targets, probs)

# Compute all metrics
metrics = metrics_calc.compute()

# Access metrics
print(f"Accuracy: {metrics['accuracy']:.4f}")
print(f"Macro F1: {metrics['f1_macro']:.4f}")           # PRIMARY
print(f"Balanced Accuracy: {metrics['balanced_accuracy']:.4f}")

# Per-class metrics
for class_name in class_names:
    print(f"{class_name}:")
    print(f"  Precision: {metrics[f'{class_name}_precision']:.4f}")
    print(f"  Recall: {metrics[f'{class_name}_recall']:.4f}")
    print(f"  F1: {metrics[f'{class_name}_f1']:.4f}")

# Confusion matrix
cm = metrics_calc.get_confusion_matrix()

# Classification report
report = metrics_calc.get_classification_report()
print(report)
```

---

## Part 6: Reporting Results

### Standard Format

```
===========================================
TRAINING COMPLETE
===========================================

Best Model: ResNet18 (Epoch 23/50)

TEST SET RESULTS:
─────────────────
Accuracy:           0.8567  (85.67%)
Macro F1:           0.8234  ⭐ PRIMARY METRIC
Balanced Accuracy:  0.8456

PER-CLASS PERFORMANCE:
──────────────────────
Class               Precision   Recall      F1
Crazing             0.8912      0.8654      0.8781
Inclusion           0.7234      0.7891      0.7549  ⚠️ Hard class
Patches             0.8456      0.8123      0.8286
Pitted_surface      0.8234      0.8456      0.8343
Rolled-in_scale     0.7891      0.8012      0.7950
Scratches           0.9123      0.8987      0.9054

KEY INSIGHTS:
─────────────
✓ Scratches easily detected (F1=0.91)
✓ Good overall performance (Macro F1=0.82)
⚠️  Inclusion is challenging (F1=0.75)
→ Plan: Better augmentation or focal loss for Inclusion
```

---

## Summary Table: All Metrics

| Metric | Formula | Range | Primary? | Interpretation |
|--------|---------|-------|----------|-----------------|
| Accuracy | Correct/Total | 0-1 | ❌ | % right, but hides imbalance |
| **Macro F1** | avg(F1 per class) | 0-1 | ✅ PRIMARY | Treats classes fairly |
| Balanced Accuracy | avg(Recall per class) | 0-1 | ⚠️ Secondary | Fair to imbalanced |
| Precision (class) | TP/(TP+FP) | 0-1 | - | % predicted positives correct |
| Recall (class) | TP/(TP+FN) | 0-1 | - | % actual positives found |
| F1 (class) | 2PR/(P+R) | 0-1 | - | Balance precision/recall |
| Confusion Matrix | N×N matrix | - | - | Misclassification patterns |

---

## References

- **Scikit-learn Metrics**: https://scikit-learn.org/stable/modules/model_evaluation.html
- **F1-Score Explanation**: https://en.wikipedia.org/wiki/F-score
- **Confusion Matrix Guide**: https://en.wikipedia.org/wiki/Confusion_matrix
- **Macro vs Weighted Average**: Different ways to average per-class metrics
