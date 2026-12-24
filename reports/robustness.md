# Robustness to input perturbations

- Checkpoint: `models/it_ticket_triage_attention.pt`
- Test split: 404 IT Ticket Triage test tickets (official dataset split)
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
| `clean` | 0.968 | 0.968 | +0.000 | 0.0% | 0.925 | 1.00 |
| `typos_15pct` | 0.903 | 0.907 | +0.064 | 8.7% | 0.902 | 1.00 |
| `dropout_20pct` | 0.911 | 0.910 | +0.057 | 7.9% | 0.908 | 0.80 |
| `dropout_40pct` | 0.822 | 0.814 | +0.146 | 16.8% | 0.880 | 0.60 |
| `truncate_half` | 0.975 | 0.975 | -0.007 | 2.7% | 0.927 | 0.49 |
| `shuffle_words` | 0.965 | 0.965 | +0.002 | 0.5% | 0.924 | 1.00 |

Clean accuracy here (0.968) and macro F1 (0.968) match the checkpoint's stored test metrics (0.968 / 0.968).

![Robustness by perturbation](figures/robustness.png)

## Key findings

- **Character typos (15% of tokens):** accuracy 0.903 (drop of 0.064), macro F1 0.907 (drop of 0.061). Corrupted tokens often become `<unk>` in the word-level vocabulary, so typos add noise without changing the remaining tokens.
- **Word dropout 20%:** accuracy 0.911 (drop of 0.057), macro F1 0.910. Dropping tokens removes routing evidence; the model is sensitive to missing keywords.
- **Truncation to the first half:** accuracy 0.975 (drop of -0.007), macro F1 0.975. Cutting tickets to their first half did not hurt accuracy; many tickets are short, and the subject plus early body tokens carry most of the routing signal.
- **Word shuffling:** accuracy 0.965 (drop of 0.002), with 0.5% of predictions changing. Because the model uses positional embeddings and self-attention, this quantifies how much it relies on token order versus keyword presence.
- **Worst condition:** `dropout_40pct` (accuracy 0.822, drop of 0.146); largest prediction churn: `dropout_40pct` (16.8%).
- Mean confidence stays between 0.880 and 0.927 across all conditions, the same high-confidence pattern examined in `abstention.py`.
- Caveat: these perturbations are synthetic and uniform; real tickets have
  non-uniform noise (domain jargon, non-English text, copy-pasted headers).

## Reproduction

```powershell
.venv\Scripts\python.exe scripts\robustness.py
```
