# Ablation study and baselines

All models use the same stratified 70 / 15 / 15 Kaggle split (seed 42) and are scored on the 7,176-ticket test split. Each model has its own training script under `scripts/`.

## Neural variants

| Model | Script | Blocks | Pooling | Params | Best epoch | Val macro F1 | Test accuracy | Test macro F1 |
|---|---|---:|---|---:|---:|---:|---:|---:|
| Full attention | `train_full_attention.py` | 2 | attention | 1,423,496 | 4 | 0.861 | 0.861 | **0.862** |
| No blocks | `train_no_blocks.py` | 0 | attention | 1,158,536 | 2 | 0.863 | 0.858 | 0.859 |
| One layer | `train_one_layer.py` | 1 | attention | 1,291,016 | 2 | 0.865 | 0.864 | **0.866** |
| Mean pooling | `train_mean_pooling.py` | 2 | mean | 1,406,856 | 1 | 0.861 | 0.861 | 0.860 |

## Baselines

| Baseline | Script | Features | Test accuracy | Test macro F1 |
|---|---|---:|---:|---:|
| TF-IDF + LogisticRegression | `train_tfidf_logreg.py` | 100,000 | 0.850 | 0.841 |
| TF-IDF + LinearSVC | `train_tfidf_linearsvc.py` | 100,000 | 0.858 | **0.858** |

## Key findings

- All four neural variants are within 0.007 macro F1 of each other; the one-layer model is nominally best. With one seed, differences near 0.01 are noise.
- TF-IDF + LinearSVC is only 0.004 macro F1 behind the full attention model, so the neural model's value is interpretability rather than accuracy.
- The two-layer full attention model stays the main checkpoint; the test set is not used to pick the architecture.

## Figures

![Metric comparison](figures/comparison_metrics.png)

![Confusion matrix comparison](figures/confusion_matrices_comparison.png)

- Per-metric figures: `figures/comparison_accuracy.png`, `comparison_macro_f1.png`, `comparison_weighted_f1.png`, `comparison_macro_precision.png`, `comparison_macro_recall.png`.
- Per-model confusion matrices: `figures/confusion_<model>.png`.
- Per-class F1 comparison: `figures/comparison_per_class_f1.png`.
- Standalone report: `reports/model_comparison.md`.

## Reproduce

```powershell
.venv\Scripts\python.exe scripts\ablation.py
.venv\Scripts\python.exe scripts\compare_models.py
```
