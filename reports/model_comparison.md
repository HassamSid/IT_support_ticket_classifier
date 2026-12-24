# Proposed model comparison

All models use the same IT Ticket Triage split (official template-disjoint train / validation / test split) and are scored once on the 404-ticket test split. Each model has its own training script under `scripts/`.

## Test metrics

| Model | Training script | Parameters / features | Best epoch | Test accuracy | Macro precision | Macro recall | Macro F1 | Weighted F1 | Train time (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Full attention (2 blocks) | [`scripts/train_full_attention.py`](../scripts/train_full_attention.py) | 478,728 | 7 | 0.968 | 0.962 | 0.976 | 0.968 | 0.968 | 21.0 |
| No attention blocks (0) | [`scripts/train_no_blocks.py`](../scripts/train_no_blocks.py) | 213,768 | 5 | 0.864 | 0.883 | 0.856 | 0.836 | 0.861 | 3.4 |
| One attention block (1) | [`scripts/train_one_layer.py`](../scripts/train_one_layer.py) | 346,248 | 9 | 0.938 | 0.940 | 0.907 | 0.903 | 0.932 | 5.7 |
| Mean pooling (2 blocks) | [`scripts/train_mean_pooling.py`](../scripts/train_mean_pooling.py) | 462,088 | 2 | 0.906 | 0.924 | 0.874 | 0.880 | 0.897 | 4.0 |
| TF-IDF + LogisticRegression | [`scripts/train_tfidf_logreg.py`](../scripts/train_tfidf_logreg.py) | 7,930 | n/a | 0.903 | 0.922 | 0.873 | 0.884 | 0.899 | 0.5 |
| TF-IDF + LinearSVC | [`scripts/train_tfidf_linearsvc.py`](../scripts/train_tfidf_linearsvc.py) | 7,930 | n/a | 0.973 | 0.976 | 0.976 | 0.975 | 0.973 | 0.2 |

Notes:
- `n/a` training time means an existing checkpoint or fitted model was reused.
- TF-IDF rows report the number of vectorizer features in the parameters column.

## Comparison figures

### Metrics

![Comparison across metrics](figures/comparison_metrics.png)

Per-metric figures: [Test accuracy](figures/comparison_accuracy.png) | [Test macro F1](figures/comparison_macro_f1.png) | [Test weighted F1](figures/comparison_weighted_f1.png) | [Test macro precision](figures/comparison_macro_precision.png) | [Test macro recall](figures/comparison_macro_recall.png)

### Confusion matrices

Each model's own (raw + row-normalized) confusion matrix is saved as `reports/figures/confusion_<model>.png`; the combined row-normalized comparison is below.

![Confusion matrix comparison](figures/confusion_matrices_comparison.png)

| Model | Accuracy | Macro F1 | Per-model confusion figure |
|---|---:|---:|---|
| Full attention (2 blocks) | 0.968 | 0.968 | [`confusion_full.png`](figures/confusion_full.png) |
| No attention blocks (0) | 0.864 | 0.836 | [`confusion_no_blocks.png`](figures/confusion_no_blocks.png) |
| One attention block (1) | 0.938 | 0.903 | [`confusion_one_layer.png`](figures/confusion_one_layer.png) |
| Mean pooling (2 blocks) | 0.906 | 0.880 | [`confusion_mean_pooling.png`](figures/confusion_mean_pooling.png) |
| TF-IDF + LogisticRegression | 0.903 | 0.884 | [`confusion_tfidf_logreg.png`](figures/confusion_tfidf_logreg.png) |
| TF-IDF + LinearSVC | 0.973 | 0.975 | [`confusion_tfidf_linearsvc.png`](figures/confusion_tfidf_linearsvc.png) |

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
.venv\Scripts\python.exe scripts\compare_models.py
```

Training is single-seed, so differences of roughly 0.01 macro F1 are within run-to-run noise.
