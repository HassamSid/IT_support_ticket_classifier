# Proposed model comparison

All models use the same stratified 70 / 15 / 15 split of the Kaggle dataset (seed 42) and are scored once on the 7,176-ticket test split. Each model has its own training script under `scripts/`.

## Test metrics

| Model | Training script | Parameters / features | Best epoch | Test accuracy | Macro precision | Macro recall | Macro F1 | Weighted F1 | Train time (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Full attention (2 blocks) | [`scripts/train_full_attention.py`](../scripts/train_full_attention.py) | 1,423,496 | 4 | 0.861 | 0.862 | 0.862 | 0.862 | 0.861 | n/a |
| No attention blocks (0) | [`scripts/train_no_blocks.py`](../scripts/train_no_blocks.py) | 1,158,536 | 2 | 0.858 | 0.866 | 0.854 | 0.859 | 0.858 | n/a |
| One attention block (1) | [`scripts/train_one_layer.py`](../scripts/train_one_layer.py) | 1,291,016 | 2 | 0.864 | 0.879 | 0.854 | 0.866 | 0.863 | n/a |
| Mean pooling (2 blocks) | [`scripts/train_mean_pooling.py`](../scripts/train_mean_pooling.py) | 1,406,856 | 1 | 0.861 | 0.875 | 0.847 | 0.860 | 0.861 | n/a |
| TF-IDF + LogisticRegression | [`scripts/train_tfidf_logreg.py`](../scripts/train_tfidf_logreg.py) | 100,000 | n/a | 0.850 | 0.897 | 0.800 | 0.841 | 0.849 | n/a |
| TF-IDF + LinearSVC | [`scripts/train_tfidf_linearsvc.py`](../scripts/train_tfidf_linearsvc.py) | 100,000 | n/a | 0.858 | 0.879 | 0.839 | 0.858 | 0.858 | n/a |
| Majority class | [`scripts/train_majority_class.py`](../scripts/train_majority_class.py) | 0 | n/a | 0.285 | 0.036 | 0.125 | 0.055 | 0.126 | n/a |

Notes:
- `n/a` training time means an existing checkpoint or fitted model was reused.
- TF-IDF rows report the number of vectorizer features in the parameters column.
- Majority-class parameters are 0; it always predicts the most frequent class.

## Comparison figures

### Metrics

![Comparison across metrics](figures/comparison_metrics.png)

Per-metric figures: [Test accuracy](figures/comparison_accuracy.png) | [Test macro F1](figures/comparison_macro_f1.png) | [Test weighted F1](figures/comparison_weighted_f1.png) | [Test macro precision](figures/comparison_macro_precision.png) | [Test macro recall](figures/comparison_macro_recall.png)

### Confusion matrices

Each model's own (raw + row-normalized) confusion matrix is saved as `reports/figures/confusion_<model>.png`; the combined row-normalized comparison is below.

![Confusion matrix comparison](figures/confusion_matrices_comparison.png)

| Model | Accuracy | Macro F1 | Per-model confusion figure |
|---|---:|---:|---|
| Full attention (2 blocks) | 0.861 | 0.862 | [`confusion_full.png`](figures/confusion_full.png) |
| No attention blocks (0) | 0.858 | 0.859 | [`confusion_no_blocks.png`](figures/confusion_no_blocks.png) |
| One attention block (1) | 0.864 | 0.866 | [`confusion_one_layer.png`](figures/confusion_one_layer.png) |
| Mean pooling (2 blocks) | 0.861 | 0.860 | [`confusion_mean_pooling.png`](figures/confusion_mean_pooling.png) |
| TF-IDF + LogisticRegression | 0.850 | 0.841 | [`confusion_tfidf_logreg.png`](figures/confusion_tfidf_logreg.png) |
| TF-IDF + LinearSVC | 0.858 | 0.858 | [`confusion_tfidf_linearsvc.png`](figures/confusion_tfidf_linearsvc.png) |
| Majority class | 0.285 | 0.055 | [`confusion_majority_class.png`](figures/confusion_majority_class.png) |

### Per-class F1

![Per-class F1 comparison](figures/comparison_per_class_f1.png)

## Reproduction

```powershell
.venv\Scripts\python.exe scripts\train_full_attention.py
.venv\Scripts\python.exe scripts\train_no_blocks.py
.venv\Scripts\python.exe scripts\train_one_layer.py
.venv\Scripts\python.exe scripts\train_mean_pooling.py
.venv\Scripts\python.exe scripts\train_tfidf_logreg.py
.venv\Scripts\python.exe scripts\train_tfidf_linearsvc.py
.venv\Scripts\python.exe scripts\train_majority_class.py
.venv\Scripts\python.exe scripts\compare_models.py
```

Training is single-seed, so differences of roughly 0.01 macro F1 are within run-to-run noise.

