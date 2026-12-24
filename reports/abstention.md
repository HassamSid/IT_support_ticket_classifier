# Calibration and abstention analysis

- Checkpoint: `models/it_ticket_triage_attention.pt`
- In-domain test split: 404 IT Ticket Triage tickets (official dataset split)
- External set: Zenodo test split, 657 of 657 tickets mapped directly to model classes
- Device: `cuda`

## In-domain calibration (IT Ticket Triage test)

- Accuracy: **0.968**
- Mean top-1 confidence: **0.925**
- Mean-confidence gap (mean confidence - accuracy): **-0.043**
- Expected Calibration Error (15 equal-width bins): **0.048**

| Confidence bin | Count | Mean confidence | Accuracy | Gap (acc - conf) |
|---|---:|---:|---:|---:|
| [0.00, 0.07) | 0 | n/a | n/a | n/a |
| [0.07, 0.13) | 0 | n/a | n/a | n/a |
| [0.13, 0.20) | 0 | n/a | n/a | n/a |
| [0.20, 0.27) | 2 | 0.260 | 0.000 | -0.260 |
| [0.27, 0.33) | 1 | 0.308 | 1.000 | +0.692 |
| [0.33, 0.40) | 2 | 0.382 | 0.500 | +0.118 |
| [0.40, 0.47) | 3 | 0.447 | 0.667 | +0.220 |
| [0.47, 0.53) | 4 | 0.511 | 0.500 | -0.011 |
| [0.53, 0.60) | 4 | 0.567 | 0.750 | +0.183 |
| [0.60, 0.67) | 4 | 0.635 | 0.500 | -0.135 |
| [0.67, 0.73) | 8 | 0.698 | 0.875 | +0.177 |
| [0.73, 0.80) | 9 | 0.763 | 0.778 | +0.015 |
| [0.80, 0.87) | 19 | 0.829 | 0.947 | +0.118 |
| [0.87, 0.93) | 41 | 0.906 | 1.000 | +0.094 |
| [0.93, 1.00) | 307 | 0.972 | 1.000 | +0.028 |

## Abstention thresholds (IT Ticket Triage test)

| Threshold | Accepted | Coverage | Selective accuracy | Selective macro F1 | Mean confidence | Errors accepted | Share of errors rejected |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.00 | 404 | 100.00% | 0.968 | 0.968 | 0.925 | 13 | 0.0% |
| 0.30 | 402 | 99.50% | 0.973 | 0.973 | 0.928 | 11 | 15.4% |
| 0.40 | 399 | 98.76% | 0.975 | 0.975 | 0.933 | 10 | 23.1% |
| 0.50 | 395 | 97.77% | 0.980 | 0.982 | 0.937 | 8 | 38.5% |
| 0.60 | 388 | 96.04% | 0.985 | 0.987 | 0.944 | 6 | 53.8% |
| 0.70 | 379 | 93.81% | 0.989 | 0.990 | 0.951 | 4 | 69.2% |
| 0.80 | 367 | 90.84% | 0.997 | 0.997 | 0.958 | 1 | 92.3% |
| 0.90 | 331 | 81.93% | 1.000 | 1.000 | 0.969 | 0 | 100.0% |
| 0.95 | 280 | 69.31% | 1.000 | 1.000 | 0.975 | 0 | 100.0% |
| 0.99 | 0 | 0.00% | n/a | n/a | n/a | 0 | 100.0% |

![Reliability and abstention curves](figures/abstention.png)

## Calibration under distribution shift (Zenodo real tickets)

- Raw 8-class accuracy on the 657 mapped tickets: **0.172**
- Mean top-1 confidence: **0.753**
- Mean-confidence gap: **+0.581**
- Expected Calibration Error on raw predictions (15 bins): **0.581**
- Predictions are direct argmax over the 8 IT Ticket Triage classes; no bucketing or probability renormalisation is applied.
- Token coverage of the Zenodo test text by the training vocabulary: 54.1% (OOV 45.9%).

### Zenodo reliability bins

| Confidence bin | Count | Mean confidence | Accuracy | Gap (acc - conf) |
|---|---:|---:|---:|---:|
| [0.00, 0.07) | 0 | n/a | n/a | n/a |
| [0.07, 0.13) | 0 | n/a | n/a | n/a |
| [0.13, 0.20) | 0 | n/a | n/a | n/a |
| [0.20, 0.27) | 0 | n/a | n/a | n/a |
| [0.27, 0.33) | 3 | 0.309 | 0.000 | -0.309 |
| [0.33, 0.40) | 11 | 0.375 | 0.273 | -0.103 |
| [0.40, 0.47) | 19 | 0.434 | 0.368 | -0.066 |
| [0.47, 0.53) | 26 | 0.492 | 0.269 | -0.223 |
| [0.53, 0.60) | 90 | 0.553 | 0.056 | -0.497 |
| [0.60, 0.67) | 74 | 0.642 | 0.095 | -0.547 |
| [0.67, 0.73) | 53 | 0.697 | 0.132 | -0.565 |
| [0.73, 0.80) | 66 | 0.771 | 0.152 | -0.620 |
| [0.80, 0.87) | 78 | 0.830 | 0.115 | -0.714 |
| [0.87, 0.93) | 137 | 0.899 | 0.197 | -0.702 |
| [0.93, 1.00) | 100 | 0.957 | 0.310 | -0.647 |

### Zenodo abstention thresholds

| Threshold | Accepted | Coverage | Accuracy on accepted | Mean confidence | Errors accepted | Share of errors rejected |
|---:|---:|---:|---:|---:|---:|---:|
| 0.00 | 657 | 100.00% | 0.172 | 0.753 | 544 | 0.0% |
| 0.50 | 606 | 92.24% | 0.163 | 0.780 | 507 | 6.8% |
| 0.60 | 508 | 77.32% | 0.179 | 0.825 | 417 | 23.3% |
| 0.70 | 406 | 61.80% | 0.200 | 0.868 | 325 | 40.3% |
| 0.80 | 315 | 47.95% | 0.213 | 0.900 | 248 | 54.4% |
| 0.90 | 169 | 25.72% | 0.308 | 0.940 | 117 | 78.5% |

## Key findings

- On the IT Ticket Triage test split the model is reasonably well calibrated overall (ECE 0.048), with a small underconfidence gap of -0.043. The low-confidence bins are small, so the ECE is driven by the high-confidence bins where most predictions live.
- Rejecting predictions below 0.70 keeps 93.8% of tickets at 98.9% accuracy and rejects 69.2% of all errors; a 0.90 threshold keeps 81.9% of tickets at 100.0% accuracy.
- On real Zenodo tickets the raw 8-class predictions are much more overconfident (+0.581 gap, ECE 0.581). At a 0.70 threshold, coverage is 61.8% but accuracy on accepted tickets is only 20.0%; at 0.90 it is 25.7% coverage and 30.8% accuracy. A threshold tuned in-domain would therefore not be safe in production.
- Practical takeaway: use abstention on in-domain data, but recalibrate thresholds on labelled target-domain tickets (or use temperature scaling / a held-out real validation set) before routing.

## Reproduction

```powershell
.venv\Scripts\python.exe scripts\abstention.py
```
