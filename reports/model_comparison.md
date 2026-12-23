# Proposed model comparison

All models use the same stratified 70 / 15 / 15 Kaggle split (seed 42) and are scored on the 7,176-ticket test split. Each model has its own training script under `scripts/`.

| Model | Script | Params / features | Test accuracy | Macro precision | Macro recall | Macro F1 | Weighted F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| Full attention (2 blocks) | `train_full_attention.py` | 1,423,496 | 0.861 | 0.862 | 0.862 | **0.862** | 0.861 |
| No attention blocks | `train_no_blocks.py` | 1,158,536 | 0.858 | 0.866 | 0.854 | 0.859 | 0.858 |
| One attention block | `train_one_layer.py` | 1,291,016 | 0.864 | 0.879 | 0.854 | **0.866** | 0.863 |
| Mean pooling (2 blocks) | `train_mean_pooling.py` | 1,406,856 | 0.861 | 0.875 | 0.847 | 0.860 | 0.861 |
| TF-IDF + LogisticRegression | `train_tfidf_logreg.py` | 100,000 | 0.850 | 0.897 | 0.800 | 0.841 | 0.849 |
| TF-IDF + LinearSVC | `train_tfidf_linearsvc.py` | 100,000 | 0.858 | 0.879 | 0.839 | 0.858 | 0.858 |

## Findings

- The four neural variants are within 0.007 macro F1; the one-layer variant is nominally best.
- TF-IDF + LinearSVC is only 0.004 behind the full attention model.
- Single-seed differences below about 0.01 macro F1 are within run-to-run noise.

## Figures

![Metric comparison](figures/comparison_metrics.png)

Per-metric figures: `figures/comparison_accuracy.png`, `comparison_macro_f1.png`, `comparison_weighted_f1.png`, `comparison_macro_precision.png`, `comparison_macro_recall.png`.

![Confusion matrix comparison](figures/confusion_matrices_comparison.png)

| Model | Confusion figure |
|---|---|
| Full attention | `figures/confusion_full.png` |
| No blocks | `figures/confusion_no_blocks.png` |
| One layer | `figures/confusion_one_layer.png` |
| Mean pooling | `figures/confusion_mean_pooling.png` |
| TF-IDF + LogisticRegression | `figures/confusion_tfidf_logreg.png` |
| TF-IDF + LinearSVC | `figures/confusion_tfidf_linearsvc.png` |

![Per-class F1 comparison](figures/comparison_per_class_f1.png)

## Reproduce

```powershell
.venv\Scripts\python.exe scripts\compare_models.py
```
