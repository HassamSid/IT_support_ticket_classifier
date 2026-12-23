# Robustness to input perturbations

- Checkpoint: `E:\D Backup\VS\Ticket_model\models\kaggle_topic_attention.pt`
- Test split: 7,176 Kaggle test tickets (stratified 70/15/15 split, seed 42)
- Device: `cuda`
- Perturbations are applied to the raw text before tokenization; each condition uses a
  fresh `numpy.random.default_rng(42)` stream so results are deterministic.

## Perturbations

| Condition | Perturbation |
|---|---|
| `clean` | No perturbation |
| `typos_15pct` | One character edit on ~15% of tokens |
| `dropout_20pct` | Randomly drop 20% of tokens |
| `dropout_40pct` | Randomly drop 40% of tokens |
| `truncate_half` | Keep only the first half of the tokens |
| `shuffle_words` | Randomly permute token order |

## Results

| Condition | Accuracy | Macro F1 | Accuracy drop | Pred. change vs clean | Mean confidence | Token ratio |
|---|---:|---:|---:|---:|---:|---:|
| `clean` | 0.861 | 0.862 | +0.000 | 0.0% | 0.902 | 1.00 |
| `typos_15pct` | 0.829 | 0.830 | +0.032 | 8.1% | 0.896 | 1.00 |
| `dropout_20pct` | 0.829 | 0.827 | +0.032 | 8.1% | 0.899 | 0.80 |
| `dropout_40pct` | 0.784 | 0.782 | +0.077 | 15.7% | 0.891 | 0.60 |
| `truncate_half` | 0.796 | 0.796 | +0.065 | 16.1% | 0.900 | 0.49 |
| `shuffle_words` | 0.860 | 0.859 | +0.001 | 2.2% | 0.901 | 1.00 |

Clean accuracy here (0.861) and macro F1 (0.862) match the checkpoint's stored test metrics (0.861 / 0.862).

![Robustness by perturbation](figures/robustness.png)

## Key findings

- **Character typos (15% of tokens):** accuracy 0.829 (drop of 0.032), macro F1 0.830 (drop of 0.032). Character-level noise is the mildest perturbation, which is expected for a word-vocabulary model: corrupted tokens mostly become `<unk>` rather than changing the tokens that remain.
- **Word dropout 20%:** accuracy 0.829 (drop of 0.032), macro F1 0.827. Dropping tokens removes routing evidence; the model is sensitive to missing keywords.
- **Truncation to the first half:** accuracy 0.796 (drop of 0.065), macro F1 0.796. On long tickets, the informative keywords are not always at the start.
- **Word shuffling:** accuracy 0.860 (drop of 0.001), with 2.2% of predictions changing. Because the model uses positional embeddings and self-attention, this quantifies how much it relies on token order versus keyword presence.
- **Worst condition:** `dropout_40pct` (accuracy 0.784, drop of 0.077); largest prediction churn: `truncate_half` (16.1%).
- Mean confidence stays relatively high under every perturbation, the same
  overconfidence pattern examined in `scripts/abstention.py`.
- Caveat: these perturbations are synthetic and uniform; real tickets have
  non-uniform noise (domain jargon, non-English text, copy-pasted headers).

## Reproduction

```powershell
.venv\Scripts\python.exe scripts\robustness.py
```

