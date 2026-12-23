# Calibration and abstention analysis

- Checkpoint: `E:\D Backup\VS\Ticket_model\models\kaggle_topic_attention.pt`
- In-domain test split: 7,176 Kaggle tickets (seed 42)
- External set: Zenodo test split, 449 of 657 tickets mapped to the coarse scheme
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

- Coarse-bucket accuracy on the 449 mapped tickets: **0.577**
- Mean coarse-bucket confidence: **0.901**
- Overconfidence gap: **+0.324**
- Expected Calibration Error on coarse predictions (15 bins): **0.354**
- Mean raw 8-class top-1 confidence: 0.838 across all 657 tickets (the model's 8-class scores are not the coarse-bucket probabilities).
- Token coverage of the Zenodo test text by the training vocabulary: 74.0% (OOV 26.0%).

### Zenodo coarse reliability bins

| Confidence bin | Count | Mean confidence | Accuracy | Gap (acc - conf) |
|---|---:|---:|---:|---:|
| [0.00, 0.07) | 0 | n/a | n/a | n/a |
| [0.07, 0.13) | 0 | n/a | n/a | n/a |
| [0.13, 0.20) | 0 | n/a | n/a | n/a |
| [0.20, 0.27) | 0 | n/a | n/a | n/a |
| [0.27, 0.33) | 0 | n/a | n/a | n/a |
| [0.33, 0.40) | 4 | 0.355 | 0.000 | -0.355 |
| [0.40, 0.47) | 1 | 0.434 | 0.000 | -0.434 |
| [0.47, 0.53) | 8 | 0.505 | 0.625 | +0.120 |
| [0.53, 0.60) | 11 | 0.572 | 0.636 | +0.064 |
| [0.60, 0.67) | 8 | 0.641 | 0.125 | -0.516 |
| [0.67, 0.73) | 20 | 0.697 | 0.950 | +0.253 |
| [0.73, 0.80) | 13 | 0.767 | 0.231 | -0.537 |
| [0.80, 0.87) | 30 | 0.843 | 0.733 | -0.110 |
| [0.87, 0.93) | 76 | 0.906 | 0.711 | -0.195 |
| [0.93, 1.00) | 278 | 0.967 | 0.532 | -0.435 |

### Zenodo abstention thresholds

| Threshold | Accepted | Coverage | Accuracy on accepted | Mean confidence | Errors accepted | Share of errors rejected |
|---:|---:|---:|---:|---:|---:|---:|
| 0.00 | 449 | 100.00% | 0.577 | 0.901 | 190 | 0.0% |
| 0.50 | 441 | 98.22% | 0.583 | 0.909 | 184 | 3.2% |
| 0.60 | 425 | 94.65% | 0.581 | 0.923 | 178 | 6.3% |
| 0.70 | 407 | 90.65% | 0.582 | 0.934 | 170 | 10.5% |
| 0.80 | 384 | 85.52% | 0.583 | 0.946 | 160 | 15.8% |
| 0.90 | 331 | 73.72% | 0.565 | 0.959 | 144 | 24.2% |

## Key findings

- On the Kaggle test split the model is reasonably well calibrated overall (ECE 0.041), with a small overconfidence gap of +0.041. The low-confidence bins are small, so the ECE is driven by the high-confidence bins where most predictions live.
- Rejecting predictions below 0.70 keeps 89.9% of tickets at 90.2% accuracy and rejects 36.7% of all errors; a 0.90 threshold keeps 74.1% of tickets at 94.7% accuracy.
- On real Zenodo tickets the coarse predictions are much more overconfident (+0.324 gap, ECE 0.354). At a 0.70 threshold, coverage is 90.6% but accuracy on accepted tickets is only 58.2%; at 0.90 it is 73.7% coverage and 56.5% accuracy. A threshold tuned on Kaggle would therefore not be safe in production.
- Practical takeaway: use abstention on in-domain data, but recalibrate thresholds on labelled target-domain tickets (or use temperature scaling / a held-out real validation set) before routing.

## Reproduction

```powershell
.venv\Scripts\python.exe scripts\abstention.py
```

