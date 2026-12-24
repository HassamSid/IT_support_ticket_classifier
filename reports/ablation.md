# Ablation study and baselines

All proposed models use the same IT Ticket Triage split (official template-disjoint train / validation / test split) and are scored once on the 404-row test split. Every model has its own standalone training script under `scripts/`; this report is produced by running them through `scripts/ablation.py` and comparing the saved result artifacts.

## Neural ablations

| Variant | Training script | Blocks | Pooling | Parameters | Best epoch | Val macro F1 | Test accuracy | Test macro F1 | Delta macro F1 | Train time (s) |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| full | [`train_full_attention.py`](../scripts/train_full_attention.py) | 2 | attention | 478,728 | 7 | 0.932 | 0.968 | 0.968 | +0.000 | 21.0 |
| no_blocks | [`train_no_blocks.py`](../scripts/train_no_blocks.py) | 0 | attention | 213,768 | 5 | 0.901 | 0.864 | 0.836 | -0.131 | 3.4 |
| one_layer | [`train_one_layer.py`](../scripts/train_one_layer.py) | 1 | attention | 346,248 | 9 | 0.951 | 0.938 | 0.903 | -0.064 | 5.7 |
| mean_pooling | [`train_mean_pooling.py`](../scripts/train_mean_pooling.py) | 2 | mean | 462,088 | 2 | 0.904 | 0.906 | 0.880 | -0.087 | 4.0 |

## Classical baselines

| Baseline | Training script | Features / params | Test accuracy | Test macro F1 | Delta vs full | Fit time (s) | Note |
|---|---|---:|---:|---:|---:|---:|---|
| tfidf_logreg | [`train_tfidf_logreg.py`](../scripts/train_tfidf_logreg.py) | 7,930 | 0.903 | 0.884 | -0.083 | 0.5 | trained this run; word 1-2 grams, min_df=2, 7,930 features |
| tfidf_linearsvc | [`train_tfidf_linearsvc.py`](../scripts/train_tfidf_linearsvc.py) | 7,930 | 0.973 | 0.975 | +0.007 | 0.2 | trained this run; word 1-2 grams, min_df=2, 7,930 features |

`n/a` training time means an existing checkpoint / fitted model was reused.

## Key findings

- Best neural variant: **full** (test macro F1 0.968).
- `no_blocks` vs `full`: test macro F1 0.836 (-0.131), test accuracy 0.864 (-0.104).
- `one_layer` vs `full`: test macro F1 0.903 (-0.064), test accuracy 0.938 (-0.030).
- `mean_pooling` vs `full`: test macro F1 0.880 (-0.087), test accuracy 0.906 (-0.062).
- Strongest non-neural baseline: **tfidf_linearsvc** with test macro F1 0.975 and accuracy 0.973 (+0.007 macro F1 vs full).
- The classical baselines are cheap and strong on this dataset: the text is short and keyword-driven, so the neural model's value is mainly interpretability (attention weights), not a large accuracy gain over TF-IDF.
- Training is single-seed, so differences of roughly 0.01 macro F1 are within run-to-run noise.

## Comparison figures

### Metrics across models

![Comparison across metrics](figures/comparison_metrics.png)

Per-metric comparison figures: [Test accuracy](figures/comparison_accuracy.png) | [Test macro F1](figures/comparison_macro_f1.png) | [Test weighted F1](figures/comparison_weighted_f1.png) | [Test macro precision](figures/comparison_macro_precision.png) | [Test macro recall](figures/comparison_macro_recall.png)

### Confusion matrices

Each model has its own confusion-matrix figure (counts + row-normalized matrix) under `reports/figures/confusion_<variant>.png`, plus the combined comparison below.

![Confusion matrix comparison](figures/confusion_matrices_comparison.png)

| Variant | Test accuracy | Test macro F1 | Per-model confusion figure |
|---|---:|---:|---|
| full | 0.968 | 0.968 | [`confusion_full.png`](figures/confusion_full.png) |
| no_blocks | 0.864 | 0.836 | [`confusion_no_blocks.png`](figures/confusion_no_blocks.png) |
| one_layer | 0.938 | 0.903 | [`confusion_one_layer.png`](figures/confusion_one_layer.png) |
| mean_pooling | 0.906 | 0.880 | [`confusion_mean_pooling.png`](figures/confusion_mean_pooling.png) |
| tfidf_logreg | 0.903 | 0.884 | [`confusion_tfidf_logreg.png`](figures/confusion_tfidf_logreg.png) |
| tfidf_linearsvc | 0.973 | 0.975 | [`confusion_tfidf_linearsvc.png`](figures/confusion_tfidf_linearsvc.png) |

### Per-class F1

![Per-class F1 comparison](figures/comparison_per_class_f1.png)

The standalone comparison report is in [`reports/model_comparison.md`](model_comparison.md).

## Reproduction

```powershell
.venv\Scripts\python.exe scripts\train_full_attention.py
.venv\Scripts\python.exe scripts\train_no_blocks.py
.venv\Scripts\python.exe scripts\train_one_layer.py
.venv\Scripts\python.exe scripts\train_mean_pooling.py
.venv\Scripts\python.exe scripts\train_tfidf_logreg.py
.venv\Scripts\python.exe scripts\train_tfidf_linearsvc.py
.venv\Scripts\python.exe scripts\ablation.py
.venv\Scripts\python.exe scripts\compare_models.py
```
