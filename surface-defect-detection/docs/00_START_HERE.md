> [!IMPORTANT]
> **Historical planning document.** This file records an earlier design phase and is preserved for project history. Statements such as “production-ready,” “senior-level,” and numerical “expected” performance are goals or planning assumptions—not verified deployment results. For the current, evidence-based project status and supported run instructions, start with the [project README](../README.md).

# ✅ Baseline Model Plan & Metric Definitions - Complete

## What Was Added

Three comprehensive documents defining baseline models and production-grade metrics:

---

## 📄 New Documents

### 1. **BASELINE_PLAN_AND_METRICS.md** (Main Reference)
**12-section comprehensive guide covering:**

- **Part 1: Baseline Model Strategy**
  - Baseline A: Simple CNN (Day 1 sanity check)
  - Baseline B: ResNet18 (Real baseline)
  - Architecture specifications, training setup, performance targets
  - Comparison matrix

- **Part 2: Production-Grade Metrics** 
  - Accuracy, Macro F1 (PRIMARY ⭐), Per-class metrics
  - Confusion Matrix, Balanced Accuracy
  - Formulas, interpretations, examples

- **Part 3: Decision Rules**
  - Model selection based on Macro F1
  - Interpreting per-class metrics
  - Early stopping configuration

- **Part 4: Performance Targets**
  - Baseline A: 50-70% accuracy target
  - Baseline B: 80-90%+ accuracy target
  - Improvement paths

- **Part 5 & 6: Implementation & Reporting**
  - How to compute metrics
  - Standard result format

---

### 2. **METRICS_VISUAL_GUIDE.md** (Visual Reference)
**Diagrams and visual explanations:**

- Two-tier strategy flowchart
- Baseline specifications at a glance
- Metrics hierarchy diagram
- Per-class interpretation scales
- Confusion matrix reading patterns
- Precision vs Recall trade-offs
- Training monitoring template
- Success criteria checklist

---

### 3. **METRICS_SUMMARY.md** (Overview)
**High-level summary of everything:**

- What was added
- Key decisions explained
- Expected results examples
- How to use all documents
- Documentation structure
- Professional signals checklist

---

### 4. **INDEX.md** (Navigation)
**Complete documentation index:**

- Quick navigation matrix
- Full document descriptions
- Three learning paths (quick/implementation/mastery)
- Metrics reference table
- Key concepts explained
- Interview talking points

---

## 🎯 Baseline Model Plan Summary

### Two-Tier Strategy

```
BASELINE A (Simple CNN)
├─ Purpose: Sanity check
├─ Parameters: ~2M
├─ Training: 5-10 min
├─ Target: 50-70% accuracy
└─ Pass: If F1 > 0.35

      ↓

BASELINE B (ResNet18)
├─ Purpose: Strong reference
├─ Parameters: ~11M
├─ Training: 15-20 min
├─ Target: 80-90%+ accuracy
└─ Pass: If F1 > 0.75

      ↓

ADVANCED MODELS
├─ EfficientNet, Vision Transformers, Ensembles
└─ Only if beating Baseline B is worth the effort
```

### Key Components

**Baseline A: Simple CNN**
```
Architecture: 4 conv blocks → GlobalPool → FC
              1→32→64→128→256 → 6 classes
Parameters: ~2M
Loss: CrossEntropyLoss
Optimizer: AdamW (lr=3e-4)
Scheduler: ReduceLROnPlateau
```

**Baseline B: ResNet18**
```
Architecture: ImageNet pretrained ResNet18 → classifier
Grayscale→RGB: Channel duplication
Parameters: ~11M
Loss: CrossEntropyLoss
Optimizer: AdamW (lr=1e-4)
Scheduler: ReduceLROnPlateau
```

---

## 📊 Production Metrics Defined

### Primary Metric: Macro F1 ⭐

**Decision Rule:** Best model = highest validation Macro F1

**Why?**
- Treats each defect class equally (fair for imbalance)
- Balances precision and recall
- Avoids accuracy bias toward easy classes
- Industry standard

**Formula:** Macro F1 = (1/K) × Σ F1_k (average F1 across classes)

**Interpretation:**
- 0.90-1.00: ✅ Excellent
- 0.80-0.90: ✅ Good  
- 0.70-0.80: ⚠️ Acceptable
- 0.60-0.70: ⚠️ Hard class
- <0.60: ❌ Poor

---

### Supporting Metrics

| Metric | Purpose | Use For |
|--------|---------|---------|
| Accuracy | Quick baseline | Reference only |
| Per-Class F1 | Find hard classes | Improvement planning |
| Per-Class Precision | False alarm rate | Safety analysis |
| Per-Class Recall | Miss rate | Coverage analysis |
| Balanced Accuracy | Confirm fairness | Imbalance check |
| Confusion Matrix | Class confusion | Pattern analysis |

---

## 🎓 Key Decisions

### 1. Primary Metric = Macro F1
- NOT accuracy (hides imbalance)
- NOT loss (not directly related to performance)
- YES Macro F1 (treats classes fairly)

### 2. Early Stopping on Macro F1
```python
if val_metrics['f1_macro'] > best_f1_macro:
    save_checkpoint()
```

### 3. Two-Tier Baseline
- Baseline A: Quick sanity check (5-10 min)
- Baseline B: Strong reference (15-20 min)
- Total: ~30 min for credible benchmarks

---

## 📈 Expected Performance

### Baseline A (Simple CNN)
```
Best Case:   Accuracy 70%, Macro F1 0.65
Typical:     Accuracy 60%, Macro F1 0.55
Target:      Accuracy >40%, Macro F1 >0.35
```

### Baseline B (ResNet18)
```
Best Case:   Accuracy 90%+, Macro F1 0.85+
Typical:     Accuracy 85%, Macro F1 0.80
Target:      Accuracy >80%, Macro F1 >0.75
```

---

## 💡 Professional Signals

This approach demonstrates:

✅ **Understand failure modes** - Per-class metrics reveal hard defects
✅ **Establish credible baselines** - Not optimizing blind
✅ **Right metrics** - Macro F1, not just accuracy
✅ **Data-driven decisions** - Every choice justified
✅ **Senior-level thinking** - Industry best practices
✅ **Reproducible** - Clear, documented approach
✅ **Interview-ready** - Can explain everything

---

## 🚀 How to Use

### Quick (30 min)
1. Read METRICS_VISUAL_GUIDE.md
2. Skim BASELINE_QUICKREF.md
3. Start training

### Implementation (2 hours)
1. Read METRICS_VISUAL_GUIDE.md
2. Study BASELINE_PLAN_AND_METRICS.md
3. Follow BASELINE_STRATEGY.md
4. Reference CHEATSHEET.md while coding

### Mastery (4+ hours)
1. Read all documents in order
2. Train both baselines
3. Analyze using metrics
4. Plan improvements
5. Practice explaining approach

---

## 📚 Document Map

```
INDEX.md ← START HERE (navigation)
   ├─ METRICS_VISUAL_GUIDE.md (visual understanding)
   ├─ BASELINE_PLAN_AND_METRICS.md (detailed reference)
   ├─ METRICS_SUMMARY.md (overview)
   ├─ BASELINE_STRATEGY.md (implementation)
   ├─ BASELINE_QUICKREF.md (quick lookup)
   ├─ CHEATSHEET.md (code snippets)
   └─ CONSOLIDATED_STRUCTURE.md (project structure)
```

---

## ✨ Key Takeaway

> **"We select the best model by validation macro-F1 to avoid performance being dominated by easy classes."**

This single sentence in your README signals that you:
- Understand metrics deeply
- Avoid common pitfalls (accuracy bias)
- Think about real-world implications
- Are ready for production deployment

---

## 📊 Quick Reference: Metrics

```
PRIMARY: Use Macro F1 for model selection
Why: Treats each defect class equally

SUPPORTING:
- Per-class F1: Identify hard classes
- Confusion Matrix: Show class confusion patterns  
- Balanced Accuracy: Confirm fairness
- Accuracy: Quick reference (not primary)
```

---

## ✅ Checklist: Baseline Training

- [ ] Review METRICS_VISUAL_GUIDE.md (visual overview)
- [ ] Study BASELINE_PLAN_AND_METRICS.md (details)
- [ ] Understand why Macro F1 is primary
- [ ] Train Baseline A (Simple CNN, 5-10 min)
- [ ] Verify performance (Acc>40%, F1>0.35)
- [ ] Train Baseline B (ResNet18, 15-20 min)
- [ ] Verify performance (Acc>80%, F1>0.75)
- [ ] Analyze per-class metrics
- [ ] Document findings
- [ ] Plan improvements

---

## 🎯 Success Criteria

**Baseline A:**
✅ Accuracy > 40%
✅ Macro F1 > 0.35
✅ Trains without errors

**Baseline B:**
✅ Accuracy > 80%
✅ Macro F1 > 0.75
✅ All classes F1 > 0.65

---

## 📞 Navigation Help

- **"Tell me visually"** → METRICS_VISUAL_GUIDE.md
- **"Give me details"** → BASELINE_PLAN_AND_METRICS.md
- **"How do I implement?"** → BASELINE_STRATEGY.md
- **"Quick facts?"** → BASELINE_QUICKREF.md
- **"Show me code"** → CHEATSHEET.md
- **"Overview?"** → METRICS_SUMMARY.md
- **"Where is everything?"** → INDEX.md

---

**Status:** ✅ Complete and ready to use

**Next Step:** Read [INDEX.md](INDEX.md) or [METRICS_VISUAL_GUIDE.md](METRICS_VISUAL_GUIDE.md)
