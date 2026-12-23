# Robustness to input perturbations

- Checkpoint: `models/kaggle_topic_attention.pt`
- Test set: 7,176 Kaggle test tickets (seed 42)
- Perturbations are applied to raw text before tokenization.

| Condition | Accuracy | Macro F1 | Accuracy drop | Predictions changed | Mean confidence |
|---|---:|---:|---:|---:|---:|
| Clean | 0.861 | 0.862 | 0.000 | 0.0% | 0.902 |
| 15% character typos | 0.829 | 0.830 | 0.032 | 8.1% | 0.896 |
| 20% word dropout | 0.829 | 0.827 | 0.032 | 8.1% | 0.899 |
| 40% word dropout | 0.784 | 0.782 | 0.077 | 15.7% | 0.891 |
| Truncate to first half | 0.796 | 0.796 | 0.065 | 16.1% | 0.900 |
| Shuffle word order | 0.860 | 0.859 | 0.001 | 2.2% | 0.901 |

![Robustness by perturbation](figures/robustness.png)

## Key findings

- The worst case is **40% word dropout** (accuracy 0.784, down 0.077). Cutting off the second half of tickets also hurts (0.796).
- Shuffling word order barely changes results (0.860, down 0.001), so the model relies mostly on keywords, not word order.
- Confidence stays around 0.89-0.90 even when accuracy drops, so confidence is not a reliable noise detector.
- These are synthetic, uniform perturbations; real tickets have more varied noise.

## Reproduce

```powershell
.venv\Scripts\python.exe scripts\robustness.py
```
