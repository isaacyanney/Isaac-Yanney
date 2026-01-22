# Baseline Plan & Metrics - Visual Quick Guide

## Two-Tier Baseline Strategy

```
┌─────────────────────────────────────────────────────────────┐
│              BASELINE MODEL SELECTION FLOW                  │
└─────────────────────────────────────────────────────────────┘

    Day 1: Baseline A (Simple CNN)
         ↓
    Does it learn? (Acc > 40%, F1 > 0.35)
         ├─ NO  → Debug data/pipeline
         └─ YES → Continue to Baseline B
              ↓
    Baseline B (ResNet18 Transfer Learning)
         ↓
    Is performance strong? (Acc > 80%, F1 > 0.75)
         ├─ NO  → Try focal loss, better augmentation
         └─ YES → Use as reference, iterate
              ↓
    Advanced Models
    (EfficientNet, Vision Transformers, Ensembles)
```

---

## Baseline Specifications at a Glance

### Baseline A: Simple CNN

```
┌─────────────────────────────────────┐
│     SIMPLE CNN (Sanity Check)       │
├─────────────────────────────────────┤
│ Input:        1×200×200 (grayscale) │
│ Layers:       4 conv blocks         │
│ Parameters:   ~2M                   │
│ Training:     5-10 minutes          │
│ Memory:       ~1 GB                 │
│                                     │
│ Target Accuracy:  50-70%            │
│ Target Macro F1:  0.45-0.65 ✓ Pass  │
│                                     │
│ Purpose:   Verify pipeline works    │
└─────────────────────────────────────┘
```

### Baseline B: ResNet18

```
┌──────────────────────────────────────┐
│   RESNET18 (Strong Reference)        │
├──────────────────────────────────────┤
│ Input:        1×200×200 (grayscale)  │
│ Backbone:     ResNet18 (pretrained)  │
│ Gray→RGB:     Channel duplication    │
│ Parameters:   ~11M                   │
│ Training:     15-20 minutes          │
│ Memory:       ~2-3 GB                │
│                                      │
│ Target Accuracy:  80-90%+            │
│ Target Macro F1:  0.75-0.85+ ⭐ Goal │
│                                      │
│ Purpose:   Hard to beat baseline     │
└──────────────────────────────────────┘
```

---

## Metrics Hierarchy

```
┌─────────────────────────────────────────────────────┐
│             METRICS DECISION TREE                   │
└─────────────────────────────────────────────────────┘

       OVERALL PERFORMANCE
              ↓
      ┌──────┴──────┐
      ↓             ↓
   Accuracy*    Macro F1 ⭐ PRIMARY
   (0.85)       (0.82)
      ↓             ↓
      │      Balanced Accuracy
      │         (0.84)
      │
      └─→ ISSUE: High accuracy but
          what about individual classes?
              ↓
      ┌─────────┴─────────┐
      ↓                   ↓
  PER-CLASS          CONFUSION
  METRICS            MATRIX
      ↓                   ↓
  P/R/F1            Which classes
  per class         confused?
      ↓
  INSIGHTS:
  ✅ Scratches:   F1=0.95 (easy)
  ⚠️  Inclusion:   F1=0.70 (hard)
  → Plan improvements for hard class
```

---

## Primary Metric: Macro F1 (⭐ MOST IMPORTANT)

```
┌──────────────────────────────────────────────────┐
│         MACRO F1 DECISION RULE                   │
├──────────────────────────────────────────────────┤
│                                                  │
│  Use MACRO F1 to select best model               │
│                                                  │
│  Why? Treats all classes equally                 │
│       (unlike accuracy which favors easy classes)│
│                                                  │
│  Formula:                                        │
│  ────────────────────────────────────────────    │
│  Macro F1 = (F1_class_1 + F1_class_2 + ... ) / K │
│                                                  │
│  Example (6 classes):                            │
│  ─────────────────────────────────────────────   │
│  F1(Crazing)          = 0.90                     │
│  F1(Inclusion)        = 0.70  ← low              │
│  F1(Patches)          = 0.88                     │
│  F1(Pitted_surface)   = 0.83                     │
│  F1(Rolled-in_scale)  = 0.77                     │
│  F1(Scratches)        = 0.95                     │
│  ───────────────────────────────────────────    │
│  MACRO F1 = (0.90+0.70+0.88+0.83+0.77+0.95)/6   │
│          = 5.03 / 6 = 0.84 ✅                    │
│                                                  │
│  Note: Accuracy would be ~0.85,                  │
│        but it misses that Inclusion is weak      │
│                                                  │
└──────────────────────────────────────────────────┘
```

---

## Interpreting Per-Class Performance

```
Performance Scale:
┌─────────────────────────────────────┐
│ F1 Score Interpretation             │
├─────────────────────────────────────┤
│ 0.90-1.00  ✅ Excellent             │
│ 0.80-0.90  ✅ Good                  │
│ 0.70-0.80  ⚠️  Acceptable           │
│ 0.60-0.70  ⚠️  Marginal/Hard class  │
│ <0.60      ❌ Poor/Very Hard        │
└─────────────────────────────────────┘

Per-Class Results Example:
┌───────────────────────────────────┐
│ Class          F1     Status      │
├───────────────────────────────────┤
│ Scratches     0.96   ✅ Easy      │
│ Crazing       0.91   ✅ Good      │
│ Patches       0.88   ✅ Good      │
│ Pitted_s      0.82   ✅ OK        │
│ Rolled_in     0.77   ⚠️  Hard     │
│ Inclusion     0.70   ⚠️ Hard      │
└───────────────────────────────────┘

Action Plan:
✓ Scratches & Crazing: Model works well
→ Inclusion: Needs improvement
  • Try focal loss
  • Better augmentation
  • More training data
```

---

## Confusion Matrix Interpretation

```
Example Confusion Matrix:
(Rows=True, Columns=Predicted)

                    PREDICTED
              Crazing Inclu  Patch Pitted Scale Scratch
Crazing        95     2      1     2     0      0
Inclusion       5     52     3    10     8      2
Patches         1     3     88     2     1      5
Pitted          3     8      2    79     3      5
Scale           1     5      2     4    81      7
Scratch         0     0      3     1     1     95

Key Observations:
═════════════════════════════════════

1. DIAGONAL (Dark Spots) = Correct
   ✅ Scratches: 95/100 (95%)
   ✅ Crazing: 95/100 (95%)
   ⚠️  Inclusion: 52/100 (52%) ← Hard class

2. OFF-DIAGONAL = Mistakes
   Inclusion row: Often confused with
   - Pitted (10) → visually similar?
   - Rolled-in (8) → need clearer distinction

3. PATTERNS
   Symmetric:   Inclusion ↔ Rolled-in (8 vs 5)
               → Truly visually similar

   Asymmetric:  Inclusion → Pitted (10)
               but Pitted → Inclusion (8)
               → Model bias toward Pitted prediction

→ INSIGHT: Need better visual features
           to separate Inclusion from Pitted
```

---

## Precision vs Recall Trade-off

```
Two Different Priorities:

┌────────────────────────────────────────────┐
│ SCENARIO A: High Recall (Find everything)  │
├────────────────────────────────────────────┤
│ Context: Safety-critical (missed defect    │
│          could break entire product)       │
│                                            │
│ Metric: Recall = TP / (TP + FN)           │
│         "Of real defects, find % of them"  │
│                                            │
│ Example: Inclusion                         │
│ Recall = 0.92 (find 92% of inclusions)    │
│ Precision = 0.65 (false alarms 35%)        │
│                                            │
│ Trade-off: OK to flag false alarms         │
│           (better safe than sorry)         │
│ F1 = 0.77 (balanced, not optimized)        │
└────────────────────────────────────────────┘

         ↕ Trade-off

┌────────────────────────────────────────────┐
│ SCENARIO B: High Precision (Minimize false │
│            alarms)                         │
├────────────────────────────────────────────┤
│ Context: Resource-constrained (false       │
│          alarm costs inspection time)      │
│                                            │
│ Metric: Precision = TP / (TP + FP)         │
│         "Of predictions, % correct"        │
│                                            │
│ Example: Inclusion                         │
│ Precision = 0.95 (high confidence)         │
│ Recall = 0.55 (miss some inclusions)       │
│                                            │
│ Trade-off: OK to miss some defects         │
│           (prioritize no false alarms)     │
│ F1 = 0.70 (balanced, not optimized)        │
└────────────────────────────────────────────┘

           ↓
    Use Per-Class Metrics
    to optimize for YOUR needs
```

---

## Training Monitoring Template

```
During Training → Watch These Metrics:

Epoch 10/50
───────────────────────────────────────
✓ Train Loss:              0.3421 (down, good)
✓ Val Loss:                0.4123 (stable)
✓ Val Accuracy:            0.8567 (85.67%)
⭐ Val Macro F1:            0.8234 ← FOCUS HERE
✓ Val Balanced Accuracy:   0.8456 (consistent)
✓ Learning Rate:           0.000050

Per-Class F1:
  Crazing:         0.91 ✅
  Inclusion:       0.70 ⚠️  Hard
  Patches:         0.88 ✅
  Pitted_surface:  0.83 ⚠️  Watch
  Rolled-in_scale: 0.77 ⚠️  Hard
  Scratches:       0.95 ✅ Easy

✓ New Best Model! (Macro F1: 0.8234)
  Checkpoint saved.

───────────────────────────────────────
Epoch 11/50 [No improvement]
  Patience: 1/5

Epoch 12/50 [No improvement]
  Patience: 2/5

...continue until patience=5, then early stop
```

---

## Success Criteria Checklist

```
┌─ BASELINE A (Simple CNN) PASS ─┐
│                                │
│ ✅ Accuracy > 40%              │
│ ✅ Macro F1 > 0.35             │
│ ✅ Trains without errors       │
│ ✅ Loss decreases              │
│                                │
│ → If all pass: Pipeline works! │
│ → If any fail: Debug data      │
└────────────────────────────────┘

┌─ BASELINE B (ResNet18) GOOD ─┐
│                              │
│ ✅ Accuracy > 80%            │
│ ✅ Macro F1 > 0.75 ⭐        │
│ ✅ All classes F1 > 0.65     │
│ ✅ Trains in 15-20 min       │
│                              │
│ → Strong reference baseline  │
│ → Ready for production       │
│ → Difficult to beat (safe)   │
└──────────────────────────────┘

┌─ ADVANCED IMPROVEMENTS ─┐
│                         │
│ 🎯 Beat Baseline B:     │
│    +3-8% Macro F1       │
│    (using advanced tech)│
│                         │
│ Without major changes   │
│ → Stick with ResNet18   │
│                         │
└─────────────────────────┘
```

---

## Quick Formula Reference

```
Macro F1:
─────────
F1_macro = (1/K) × Σ F1_k   [average F1 per class]

Per-Class Metrics:
──────────────────
Precision = TP / (TP + FP)  [correct predictions]
Recall    = TP / (TP + FN)  [found all positives]
F1        = 2 × (P × R) / (P + R)

Balanced Accuracy:
──────────────────
BA = (1/K) × Σ Recall_k     [average recall]

Accuracy (for reference):
─────────────────────────
Acc = Correct / Total
```

---

## File Reference

| Document | Purpose |
|----------|---------|
| [BASELINE_PLAN_AND_METRICS.md](BASELINE_PLAN_AND_METRICS.md) | Detailed definitions (THIS FILE) |
| [BASELINE_STRATEGY.md](BASELINE_STRATEGY.md) | Implementation strategy |
| [BASELINE_QUICKREF.md](BASELINE_QUICKREF.md) | Commands and quick reference |
| [CHEATSHEET.md](CHEATSHEET.md) | Code snippets and patterns |
