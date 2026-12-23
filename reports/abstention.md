# Calibration and abstention analysis

- Checkpoint: `models/kaggle_topic_attention.pt`
- In-domain test split: 7,176 Kaggle tickets (seed 42)
- External set: Zenodo test split, 657 of 657 tickets mapped directly to model classes
- Device: `cuda`

## In-domain calibration (Kaggle test)

- Accuracy: **0.861**
- Mean top-1 confidence: **0.902**
- Overconfidence gap (mean confidence - accuracy): **+0.041**
- Expected Calibration Error (15 equal-width bins): **0.041**

| Confidence bin | Count | Mean confidence | Accuracy | Gap (acc - conf) |
|---|---:|---:|---:|---:|
| [0.00, 0.07) | 0 | n/a | n/a | n/a |
| [0.07, 0.13) | 0 | n/a | n/a | n/a |
| [0.13, 0.20) | 0 | n/a | n/a | n/a |
| [0.20, 0.27) | 1 | 0.231 | 1.000 | +0.769 |
| [0.27, 0.33) | 8 | 0.306 | 0.125 | -0.181 |
| [0.33, 0.40) | 20 | 0.375 | 0.400 | +0.025 |
| [0.40, 0.47) | 60 | 0.434 | 0.400 | -0.034 |
| [0.47, 0.53) | 152 | 0.502 | 0.421 | -0.081 |
| [0.53, 0.60) | 186 | 0.566 | 0.462 | -0.104 |
| [0.60, 0.67) | 194 | 0.634 | 0.572 | -0.062 |
| [0.67, 0.73) | 214 | 0.703 | 0.621 | -0.081 |
| [0.73, 0.80) | 293 | 0.769 | 0.638 | -0.131 |
| [0.80, 0.87) | 415 | 0.835 | 0.723 | -0.112 |
| [0.87, 0.93) | 771 | 0.904 | 0.785 | -0.120 |
| [0.93, 1.00) | 4,862 | 0.969 | 0.958 | -0.010 |

## Abstention thresholds (Kaggle test)

| Threshold | Accepted | Coverage | Selective accuracy | Selective macro F1 | Mean confidence | Errors accepted | Share of errors rejected |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.00 | 7,176 | 100.00% | 0.861 | 0.862 | 0.902 | 996 | 0.0% |
| 0.30 | 7,172 | 99.94% | 0.861 | 0.862 | 0.902 | 994 | 0.2% |
| 0.40 | 7,147 | 99.60% | 0.863 | 0.864 | 0.904 | 977 | 1.9% |
| 0.50 | 7,018 | 97.80% | 0.872 | 0.873 | 0.912 | 898 | 9.8% |
| 0.60 | 6,749 | 94.05% | 0.888 | 0.890 | 0.927 | 753 | 24.4% |
| 0.70 | 6,454 | 89.94% | 0.902 | 0.903 | 0.939 | 630 | 36.7% |
| 0.80 | 6,048 | 84.28% | 0.920 | 0.920 | 0.951 | 483 | 51.5% |
| 0.90 | 5,320 | 74.14% | 0.947 | 0.948 | 0.965 | 284 | 71.5% |
| 0.95 | 4,441 | 61.89% | 0.967 | 0.969 | 0.971 | 147 | 85.2% |
| 0.99 | 1 | 0.01% | 1.000 | 0.125 | 0.990 | 0 | 100.0% |

![Reliability and abstention curves](figures/abstention.png)

## Calibration under distribution shift (Zenodo real tickets)

- Raw 8-class accuracy on the 657 mapped tickets: **0.476**
- Mean top-1 confidence: **0.838**
- Overconfidence gap: **+0.361**
- Expected Calibration Error on raw predictions (15 bins): **0.361**
- Predictions are direct argmax over the 8 Kaggle classes; no bucketing or probability renormalisation is applied.
- Token coverage of the Zenodo test text by the training vocabulary: 74.0% (OOV 26.0%).

### Zenodo reliability bins

| Confidence bin | Count | Mean confidence | Accuracy | Gap (acc - conf) |
|---|---:|---:|---:|---:|
| [0.00, 0.07) | 0 | n/a | n/a | n/a |
| [0.07, 0.13) | 0 | n/a | n/a | n/a |
| [0.13, 0.20) | 0 | n/a | n/a | n/a |
| [0.20, 0.27) | 0 | n/a | n/a | n/a |
| [0.27, 0.33) | 1 | 0.332 | 0.000 | -0.332 |
| [0.33, 0.40) | 7 | 0.363 | 0.286 | -0.077 |
| [0.40, 0.47) | 64 | 0.450 | 0.031 | -0.419 |
| [0.47, 0.53) | 15 | 0.499 | 0.333 | -0.166 |
| [0.53, 0.60) | 18 | 0.567 | 0.333 | -0.234 |
| [0.60, 0.67) | 16 | 0.637 | 0.188 | -0.450 |
| [0.67, 0.73) | 27 | 0.690 | 0.667 | -0.023 |
| [0.73, 0.80) | 18 | 0.773 | 0.278 | -0.496 |
| [0.80, 0.87) | 44 | 0.836 | 0.591 | -0.245 |
| [0.87, 0.93) | 140 | 0.907 | 0.636 | -0.271 |
| [0.93, 1.00) | 307 | 0.959 | 0.511 | -0.448 |

### Zenodo abstention thresholds

| Threshold | Accepted | Coverage | Accuracy on accepted | Mean confidence | Errors accepted | Share of errors rejected |
|---:|---:|---:|---:|---:|---:|---:|
| 0.00 | 657 | 100.00% | 0.476 | 0.838 | 344 | 0.0% |
| 0.50 | 578 | 87.98% | 0.529 | 0.892 | 272 | 20.9% |
| 0.60 | 552 | 84.02% | 0.540 | 0.908 | 254 | 26.2% |
| 0.70 | 516 | 78.54% | 0.543 | 0.925 | 236 | 31.4% |
| 0.80 | 491 | 74.73% | 0.554 | 0.933 | 219 | 36.3% |
| 0.90 | 391 | 59.51% | 0.537 | 0.951 | 181 | 47.4% |

## Key findings

- On the Kaggle test split the model is reasonably well calibrated overall (ECE 0.041), with a small overconfidence gap of +0.041. The low-confidence bins are small, so the ECE is driven by the high-confidence bins where most predictions live.
- Rejecting predictions below 0.70 keeps 89.9% of tickets at 90.2% accuracy and rejects 36.7% of all errors; a 0.90 threshold keeps 74.1% of tickets at 94.7% accuracy.
- On real Zenodo tickets the raw 8-class predictions are much more overconfident (+0.361 gap, ECE 0.361). At a 0.70 threshold, coverage is 78.5% but accuracy on accepted tickets is only 54.3%; at 0.90 it is 59.5% coverage and 53.7% accuracy. A threshold tuned on Kaggle would therefore not be safe in production.
- Practical takeaway: use abstention on in-domain data, but recalibrate thresholds on labelled target-domain tickets (or use temperature scaling / a held-out real validation set) before routing.

## Reproduction

```powershell
.venv\Scripts\python.exe scripts\abstention.py
```

