# Ablation study and baselines

All models use the same stratified 70 / 15 / 15 split of the Kaggle dataset
(seed 42) and are scored once on the 7,176-row test split.
`full` is the main checkpoint from `train.py`; the other neural variants
are trained with the same optimizer, schedule, and early stopping.
Training time is reported for variants trained in the current run (`n/a` for reused checkpoints).

## Neural ablations

| Variant | Blocks | Pooling | Parameters | Best epoch | Val macro F1 | Test accuracy | Test macro F1 | Delta macro F1 | Train time (s) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| full | 2 | attention | 1,423,496 | 4 | 0.861 | 0.861 | 0.862 | +0.000 | n/a |
| no_blocks | 0 | attention | 1,158,536 | 2 | 0.863 | 0.858 | 0.859 | -0.002 | n/a |
| one_layer | 1 | attention | 1,291,016 | 2 | 0.865 | 0.864 | 0.866 | +0.004 | n/a |
| mean_pooling | 2 | mean | 1,406,856 | 1 | 0.861 | 0.861 | 0.860 | -0.002 | n/a |

## Classical baselines

| Baseline | Features | Test accuracy | Test macro F1 | Delta vs full | Fit time (s) | Note |
|---|---:|---:|---:|---:|---:|---|
| majority_class | 0 | 0.285 | 0.055 | -0.806 | 0.0 | always predicts Hardware |
| tfidf_logreg | 100,000 | 0.850 | 0.841 | -0.021 | 10.5 | word 1-2 grams, min_df=2, 100,000 features |
| tfidf_linearsvc | 100,000 | 0.858 | 0.858 | -0.004 | 3.3 | word 1-2 grams, min_df=2, 100,000 features |

## Key findings

- Best neural variant: **one_layer** (test macro F1 0.866).
- `no_blocks` vs `full`: test macro F1 0.859 (-0.002), test accuracy 0.858 (-0.003).
- `one_layer` vs `full`: test macro F1 0.866 (+0.004), test accuracy 0.864 (+0.002).
- `mean_pooling` vs `full`: test macro F1 0.860 (-0.002), test accuracy 0.861 (-0.000).
- Strongest classical baseline: **tfidf_linearsvc** with test macro F1 0.858 and accuracy 0.858 (-0.004 macro F1 vs the attention model).
- The classical baselines are cheap and strong on this dataset: the text is short
  and keyword-driven, so the neural model's value is mainly interpretability
  (attention weights), not a large accuracy gain over TF-IDF.
- Training is single-seed, so differences of roughly 0.01 macro F1 are within run-to-run noise.

## Reproduction

```powershell
.venv\Scripts\python.exe train.py
.venv\Scripts\python.exe ablation.py
```

