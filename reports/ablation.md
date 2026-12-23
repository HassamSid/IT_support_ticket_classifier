# Ablation study and baselines

All proposed models use the same stratified 70 / 15 / 15 split of the Kaggle dataset (seed 42) and are scored once on the 7,176-row test split. Every model has its own standalone training script under `scripts/`; this report is produced by running them through `scripts/ablation.py` and comparing the saved result artifacts.

## Neural ablations

| Variant | Training script | Blocks | Pooling | Parameters | Best epoch | Val macro F1 | Test accuracy | Test macro F1 | Delta macro F1 | Train time (s) |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| full | [`train_full_attention.py`](../scripts/train_full_attention.py) | 2 | attention | 1,423,496 | 4 | 0.861 | 0.861 | 0.862 | +0.000 | n/a |
| no_blocks | [`train_no_blocks.py`](../scripts/train_no_blocks.py) | 0 | attention | 1,158,536 | 2 | 0.863 | 0.858 | 0.859 | -0.002 | n/a |
| one_layer | [`train_one_layer.py`](../scripts/train_one_layer.py) | 1 | attention | 1,291,016 | 2 | 0.865 | 0.864 | 0.866 | +0.004 | n/a |
| mean_pooling | [`train_mean_pooling.py`](../scripts/train_mean_pooling.py) | 2 | mean | 1,406,856 | 1 | 0.861 | 0.861 | 0.860 | -0.002 | n/a |

## Classical and trivial baselines

| Baseline | Training script | Features / params | Test accuracy | Test macro F1 | Delta vs full | Fit time (s) | Note |
|---|---|---:|---:|---:|---:|---:|---|
| tfidf_logreg | [`train_tfidf_logreg.py`](../scripts/train_tfidf_logreg.py) | 100,000 | 0.850 | 0.841 | -0.021 | n/a | reused existing model; word 1-2 grams, min_df=2, 100,000 features |
| tfidf_linearsvc | [`train_tfidf_linearsvc.py`](../scripts/train_tfidf_linearsvc.py) | 100,000 | 0.858 | 0.858 | -0.004 | n/a | reused existing model; word 1-2 grams, min_df=2, 100,000 features |
| majority_class | [`train_majority_class.py`](../scripts/train_majority_class.py) | 0 | 0.285 | 0.055 | -0.806 | n/a | reused existing model; always predicts Hardware |

`n/a` training time means an existing checkpoint / fitted model was reused.

## Key findings

- Best neural variant: **one_layer** (test macro F1 0.866).
- `no_blocks` vs `full`: test macro F1 0.859 (-0.002), test accuracy 0.858 (-0.003).
- `one_layer` vs `full`: test macro F1 0.866 (+0.004), test accuracy 0.864 (+0.002).
- `mean_pooling` vs `full`: test macro F1 0.860 (-0.002), test accuracy 0.861 (-0.000).
- Strongest non-neural baseline: **tfidf_linearsvc** with test macro F1 0.858 and accuracy 0.858 (-0.004 macro F1 vs full).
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
| full | 0.861 | 0.862 | [`confusion_full.png`](figures/confusion_full.png) |
| no_blocks | 0.858 | 0.859 | [`confusion_no_blocks.png`](figures/confusion_no_blocks.png) |
| one_layer | 0.864 | 0.866 | [`confusion_one_layer.png`](figures/confusion_one_layer.png) |
| mean_pooling | 0.861 | 0.860 | [`confusion_mean_pooling.png`](figures/confusion_mean_pooling.png) |
| tfidf_logreg | 0.850 | 0.841 | [`confusion_tfidf_logreg.png`](figures/confusion_tfidf_logreg.png) |
| tfidf_linearsvc | 0.858 | 0.858 | [`confusion_tfidf_linearsvc.png`](figures/confusion_tfidf_linearsvc.png) |
| majority_class | 0.285 | 0.055 | [`confusion_majority_class.png`](figures/confusion_majority_class.png) |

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
.venv\Scripts\python.exe scripts\train_majority_class.py
.venv\Scripts\python.exe scripts\ablation.py
.venv\Scripts\python.exe scripts\compare_models.py
```

