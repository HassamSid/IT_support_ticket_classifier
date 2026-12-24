# Calibration and abstention analysis

- Checkpoint: `models/it_ticket_triage_attention.pt`
- In-domain test split: 404 IT Ticket Triage tickets (official dataset split)
- Synthetic test set: `dataset/synthetic.csv`, 600 AI-generated synthetic tickets (75 per class across the 8 model classes)
- **Data disclosure:** `synthetic.csv` contains AI-generated synthetic tickets; the synthetic data was generated using AI and was not used for training, validation, or model selection.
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

## Calibration on the AI-generated synthetic test set (`synthetic.csv`)

- **Data disclosure:** `dataset/synthetic.csv` contains AI-generated synthetic tickets; the synthetic data was generated using AI and is not real helpdesk traffic.
- Raw 8-class accuracy on the 600 synthetic tickets: **0.512**
- Mean top-1 confidence: **0.760**
- Mean-confidence gap: **+0.248**
- Expected Calibration Error on raw predictions (15 bins): **0.248**
- Predictions are direct argmax over the 8 IT Ticket Triage classes; no bucketing or probability renormalisation is applied.
- Token coverage of the synthetic test text by the training vocabulary: 81.9% (OOV 18.1%).

### Synthetic reliability bins

| Confidence bin | Count | Mean confidence | Accuracy | Gap (acc - conf) |
|---|---:|---:|---:|---:|
| [0.00, 0.07) | 0 | n/a | n/a | n/a |
| [0.07, 0.13) | 0 | n/a | n/a | n/a |
| [0.13, 0.20) | 0 | n/a | n/a | n/a |
| [0.20, 0.27) | 4 | 0.250 | 0.250 | -0.000 |
| [0.27, 0.33) | 12 | 0.305 | 0.250 | -0.055 |
| [0.33, 0.40) | 23 | 0.374 | 0.217 | -0.156 |
| [0.40, 0.47) | 30 | 0.438 | 0.267 | -0.171 |
| [0.47, 0.53) | 43 | 0.502 | 0.372 | -0.130 |
| [0.53, 0.60) | 37 | 0.569 | 0.270 | -0.299 |
| [0.60, 0.67) | 41 | 0.633 | 0.195 | -0.438 |
| [0.67, 0.73) | 38 | 0.700 | 0.395 | -0.305 |
| [0.73, 0.80) | 53 | 0.764 | 0.528 | -0.235 |
| [0.80, 0.87) | 63 | 0.836 | 0.476 | -0.360 |
| [0.87, 0.93) | 92 | 0.902 | 0.554 | -0.348 |
| [0.93, 1.00) | 164 | 0.964 | 0.805 | -0.159 |

### Synthetic abstention thresholds

| Threshold | Accepted | Coverage | Accuracy on accepted | Mean confidence | Errors accepted | Share of errors rejected |
|---:|---:|---:|---:|---:|---:|---:|
| 0.00 | 600 | 100.00% | 0.512 | 0.760 | 293 | 0.0% |
| 0.50 | 514 | 85.67% | 0.549 | 0.819 | 232 | 20.8% |
| 0.60 | 451 | 75.17% | 0.585 | 0.858 | 187 | 36.2% |
| 0.70 | 392 | 65.33% | 0.635 | 0.889 | 143 | 51.2% |
| 0.80 | 319 | 53.17% | 0.668 | 0.921 | 106 | 63.8% |
| 0.90 | 215 | 35.83% | 0.767 | 0.953 | 50 | 82.9% |

## Key findings

- On the IT Ticket Triage test split the model is reasonably well calibrated overall (ECE 0.048), with a small underconfidence gap of -0.043. The low-confidence bins are small, so the ECE is driven by the high-confidence bins where most predictions live.
- Rejecting predictions below 0.70 keeps 93.8% of tickets at 98.9% accuracy and rejects 69.2% of all errors; a 0.90 threshold keeps 81.9% of tickets at 100.0% accuracy.
- On the AI-generated synthetic test set the raw 8-class predictions are much more overconfident (+0.248 gap, ECE 0.248). At a 0.70 threshold, coverage is 65.3% with 63.5% accuracy on accepted tickets; at 0.90 it is 35.8% coverage and 76.7% accuracy. A threshold tuned in-domain would therefore not be safe on this shifted test set.
- Practical takeaway: use abstention on in-domain data, but recalibrate thresholds on labelled target-domain tickets (or use temperature scaling / a held-out validation set from the target domain) before routing.

## Reproduction

```powershell
.venv\Scripts\python.exe scripts\abstention.py
```
