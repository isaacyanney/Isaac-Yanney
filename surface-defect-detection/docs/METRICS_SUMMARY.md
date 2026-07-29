> [!IMPORTANT]
> **Historical planning document.** This file records an earlier design phase and is preserved for project history. Statements such as “production-ready,” “senior-level,” and numerical “expected” performance are goals or planning assumptions—not verified deployment results. For the current, evidence-based project status and supported run instructions, start with the [project README](../README.md).

# Baseline Model Plan & Metrics - Summary

## ✅ What Was Added

Two comprehensive documents defining your baseline strategy and metrics:

1. **[BASELINE_PLAN_AND_METRICS.md](BASELINE_PLAN_AND_METRICS.md)** - Detailed technical reference
2. **[METRICS_VISUAL_GUIDE.md](METRICS_VISUAL_GUIDE.md)** - Visual diagrams and flowcharts

---

## 🎯 Baseline Model Strategy

### Baseline A: Simple CNN (Day 1)

**Purpose:** Sanity check - verify data pipeline and catch issues early

```
Architecture:  1 → 32 → 64 → 128 → 256 → GlobalPool → FC
Parameters:    ~2M
Training:      5-10 minutes
Expected:      50-70% accuracy, 0.45-0.65 Macro F1
Use Case:      If fails, data/pipeline is broken
```

**Training Setup:**
- Loss: CrossEntropyLoss
- Optimizer: AdamW (lr=3e-4)
- Scheduler: ReduceLROnPlateau
- Early Stop: patience=5 on Macro F1

**Pass Criteria:**
- ✅ Accuracy > 40%
- ✅ Macro F1 > 0.35
- ✅ No errors

---

### Baseline B: ResNet18 Transfer Learning (Real Baseline)

**Purpose:** Strong reference that's hard to beat without major changes

```
Architecture:  ResNet18 (ImageNet pretrained) + classifier head
Parameters:    ~11M
Training:      15-20 minutes
Expected:      80-90%+ accuracy, 0.75-0.85+ Macro F1
Use Case:      Production-ready, benchmark for improvements
```

**Training Setup:**
- Loss: CrossEntropyLoss
- Optimizer: AdamW (lr=1e-4)
- Scheduler: ReduceLROnPlateau
- Early Stop: patience=5 on Macro F1

**Pass Criteria:**
- ✅ Accuracy > 80%
- ✅ Macro F1 > 0.75
- ✅ All classes F1 > 0.65

**Grayscale Handling:**
- Convert 1-channel → 3-channel by duplicating channel
- Works directly with ImageNet pretrained weights
- Simple and reliable (Option 1 approach)

---

## 📊 Production Metrics Defined

### Primary Metric: Macro F1 ⭐

**Use to select best model:**
```
Macro F1 = Average F1-score across all classes

Why?
- Treats each defect class equally
- Avoids accuracy bias toward easy classes
- Industry standard for multi-class

Formula: F1_macro = (1/K) × Σ F1_k
```

**Decision Rule:**
> **Best model = highest validation Macro F1**

---

### Supporting Metrics

| Metric | Purpose | Formula |
|--------|---------|---------|
| **Accuracy** | Quick baseline | Correct / Total |
| **Per-Class F1** | Identify hard classes | 2×(P×R)/(P+R) per class |
| **Per-Class Precision** | False alarm rate | TP/(TP+FP) per class |
| **Per-Class Recall** | Miss rate | TP/(TP+FN) per class |
| **Balanced Accuracy** | Confirm fairness | Avg(Recall per class) |
| **Confusion Matrix** | Understand confusions | N×N error patterns |

---

### Interpreting Performance

**Accuracy Scale:**
- 0.90-1.00: ✅ Excellent
- 0.80-0.90: ✅ Good
- 0.70-0.80: ⚠️ Acceptable
- 0.60-0.70: ⚠️ Hard/Marginal
- <0.60: ❌ Poor

**What to Look For:**
```
Example Results:
Class           F1      Status      Action
Scratches      0.96    ✅ Easy     Keep augmentation
Inclusion      0.70    ⚠️ Hard     Try focal loss
Patches        0.88    ✅ Good     Maintain
```

---

## 🔑 Key Decisions Made

### 1. Primary Metric = Macro F1

**NOT Accuracy:**
- Accuracy can hide imbalance
- Example: 85% accuracy might mean 95% on easy classes, 70% on hard ones

**NOT Loss:**
- Loss ≠ metric performance
- Can decrease while metrics worsen

**Why Macro F1:**
- Treats each defect class equally (fair for industrial inspection)
- Balances precision and recall
- Industry standard
- Easy to explain: "We avoid easy-class domination"

### 2. Early Stopping on Macro F1

```python
if val_metrics['f1_macro'] > best_val_f1_macro:
    best_val_f1_macro = val_metrics['f1_macro']
    torch.save(model.state_dict(), 'best.pth')
```

**NOT on loss:**
- Loss can plateau while F1 improves
- We care about metric performance, not loss value

### 3. Two-Tier Baseline Approach

| Phase | Model | Purpose | Timeline |
|-------|-------|---------|----------|
| 1 | Simple CNN | Verify pipeline | 5-10 min |
| 2 | ResNet18 | Strong reference | 15-20 min |
| 3+ | Advanced | Beat reference | Variable |

**Benefits:**
- Quick feedback on data/pipeline
- Clear benchmark to beat
- Justified resource allocation
- Professional ML workflow

---

## 📈 Expected Results

### Baseline A (Simple CNN)

```
Epoch 1/50:   Acc: 0.42, F1: 0.38 ✅ Pass
...
Epoch 15/50:  Acc: 0.62, F1: 0.58 ✅ Learning
...
Epoch 35/50:  Acc: 0.68, F1: 0.63 ✅ Plateau
→ Early stop at Epoch 38
→ Best: Acc=0.68, F1=0.63
```

**Output:**
```
Training complete!
Best Model: epoch 38
Val Accuracy: 0.6789
Val Macro F1: 0.6324
→ ✅ PASS (F1 > 0.35)
```

### Baseline B (ResNet18)

```
Epoch 1/50:   Acc: 0.72, F1: 0.68 ✅ Strong start
...
Epoch 12/50:  Acc: 0.87, F1: 0.83 ✅ Good
...
Epoch 23/50:  Acc: 0.86, F1: 0.82 (plateau)
...
Epoch 28/50:  Early stop
→ Best: Acc=0.87, F1=0.83
```

**Output:**
```
Training complete!
Best Model: epoch 23
Val Accuracy: 0.8723
Val Macro F1: 0.8312
Balanced Accuracy: 0.8456

Per-Class F1:
  Crazing:        0.90
  Inclusion:      0.71 ⚠️
  Patches:        0.88
  Pitted_surface: 0.84
  Rolled-in_scale:0.77
  Scratches:      0.95
→ ✅ PASS (F1 > 0.75)
```

---

## 💡 How to Use These Documents

### For Quick Understanding:
1. Read [METRICS_VISUAL_GUIDE.md](METRICS_VISUAL_GUIDE.md) - Diagrams and flowcharts
2. Skim [BASELINE_PLAN_AND_METRICS.md](BASELINE_PLAN_AND_METRICS.md) - Overview sections

### For Implementation:
1. Check [BASELINE_STRATEGY.md](BASELINE_STRATEGY.md) - How to train
2. Use [CHEATSHEET.md](CHEATSHEET.md) - Quick commands
3. Reference [BASELINE_PLAN_AND_METRICS.md](BASELINE_PLAN_AND_METRICS.md) - Details

### For Interviews/Documentation:
- Reference the **"Why This Metric"** sections
- Use quotes like: _"We select best model by Macro F1 to avoid easy-class domination"_
- Show per-class F1 tables to prove understanding

### For Debugging:
- Use confusion matrix analysis (Part 4 of BASELINE_PLAN_AND_METRICS.md)
- Check per-class metrics for hard classes
- Compare against Baseline B to understand delta

---

## 📚 Documentation Structure

```
docs/
├── BASELINE_PLAN_AND_METRICS.md    ← NEW (Detailed reference)
│   ├── Part 1: Baseline Model Strategy
│   ├── Part 2: Production-Grade Metrics
│   ├── Part 3: Decision Rules
│   ├── Part 4: Performance Targets
│   ├── Part 5: Implementation
│   └── Part 6: Reporting Results
│
├── METRICS_VISUAL_GUIDE.md         ← NEW (Visual reference)
│   ├── Two-tier strategy diagram
│   ├── Baseline specifications
│   ├── Metrics hierarchy
│   ├── Per-class interpretation
│   ├── Confusion matrix reading
│   └── Success criteria
│
├── BASELINE_STRATEGY.md            (Existing - Implementation guide)
├── BASELINE_QUICKREF.md            (Existing - Quick reference)
└── CHEATSHEET.md                   (Existing - Code snippets)
```

---

## 🎯 Quick Start: Using These Metrics

### 1. During Training

```python
from src.training import MetricsCalculator

metrics_calc = MetricsCalculator(num_classes=6, class_names=class_names)

for epoch in range(num_epochs):
    # Train
    train_loss = train_one_epoch(...)
    
    # Validate
    val_metrics, val_cm = evaluate(...)
    
    # Monitor PRIMARY metric
    if val_metrics['f1_macro'] > best_f1_macro:
        best_f1_macro = val_metrics['f1_macro']
        torch.save(model.state_dict(), 'best.pth')  ← Based on Macro F1
        print(f"✓ New best (Macro F1: {best_f1_macro:.4f})")
```

### 2. After Training

```python
# Load best checkpoint
checkpoint = torch.load('best.pth')
model.load_state_dict(checkpoint)

# Evaluate on test set
test_metrics, test_cm = evaluate(model, test_loader, device, class_names)

# Check results
print(f"Test Accuracy: {test_metrics['accuracy']:.4f}")
print(f"Test Macro F1: {test_metrics['f1_macro']:.4f}")  ← PRIMARY

# Check per-class
for class_name in class_names:
    f1 = test_metrics[f'{class_name}_f1']
    print(f"{class_name}: F1={f1:.4f}")

# Analyze confusion matrix
cm = test_cm
# → See METRICS_VISUAL_GUIDE.md for interpretation
```

---

## ✨ What Makes This Professional

✅ **Two baselines** - Not jumping straight to complex models

✅ **Right metrics** - Macro F1, not just accuracy

✅ **Clear decision rule** - "Best model by Macro F1"

✅ **Per-class analysis** - Shows which defects are hard

✅ **Confusion matrix** - Reveals failure patterns

✅ **Documented tradeoffs** - Why each choice matters

✅ **Interview-ready** - Can explain every decision

This approach signals **senior-level thinking** in ML:
- Understand failure modes, not just top-line accuracy
- Establish credible baselines before optimization
- Make data-driven decisions with clear metrics
- Document and justify all choices

---

## 🚀 Next Steps

1. **Review METRICS_VISUAL_GUIDE.md** - Understand the strategy visually
2. **Reference BASELINE_PLAN_AND_METRICS.md** - Details during implementation
3. **Train Baseline A (Simple CNN)** - Sanity check
4. **Train Baseline B (ResNet18)** - Strong reference
5. **Analyze results** - Use per-class metrics to identify next improvements
6. **Document findings** - Include Macro F1 in README

---

## Reference Quick Links

| Need | Document |
|------|----------|
| **Strategy overview** | [METRICS_VISUAL_GUIDE.md](METRICS_VISUAL_GUIDE.md) |
| **Detailed definitions** | [BASELINE_PLAN_AND_METRICS.md](BASELINE_PLAN_AND_METRICS.md) |
| **How to implement** | [BASELINE_STRATEGY.md](BASELINE_STRATEGY.md) |
| **Code examples** | [CHEATSHEET.md](CHEATSHEET.md) |
| **Quick commands** | [BASELINE_QUICKREF.md](BASELINE_QUICKREF.md) |
| **Structure guide** | [CONSOLIDATED_STRUCTURE.md](CONSOLIDATED_STRUCTURE.md) |
