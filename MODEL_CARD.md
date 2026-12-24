# Model Card: TicketAttentionClassifier

## Overview

| Field | Value |
|---|---|
| Model | TicketAttentionClassifier |
| Version | 0.2.0 |
| Task | IT support ticket classification |
| Classes | **8:** Access/Accounts, Email, Hardware, Network, Other, Printer, Security, Software |
| Parameters | 478,728 (0.48M) |
| Framework | PyTorch 2.14.1, CUDA 13.0, Python 3.14 |
| Training data | IT Ticket Triage (`shreyabatra6/it-ticket-triage`, Apache-2.0), 3,996 tickets |
| Test data | AI-generated synthetic test set (`dataset/synthetic.csv`), 600 tickets, 75 per class |
| Input text | `subject` + `body` |
| Checkpoint | `models/it_ticket_triage_attention.pt` |

### Architecture

```text
tokens -> token embedding + positional embedding
       -> 2 x attention block (4-head self-attention + feed-forward)
       -> LayerNorm
       -> attention pooling (returns token weights)
       -> linear head (128 -> 8 classes)
```

- Vocabulary: 1,274 tokens. Max sequence length: 256 tokens (longest dataset ticket: 96 tokens).
- Main checkpoint: best epoch 7; early stopping patience 5 on validation macro F1.
- Training: AdamW, lr 1e-3, weight decay 1e-4, batch 64, dropout 0.2, label smoothing 0.05, cosine schedule, grad clip 1.0.
- Split: official template-disjoint dataset split, 3,218 train / 374 validation / 404 test. Template IDs do not overlap across any pair of splits.

## In-domain results (IT Ticket Triage test, 404 tickets)

| Metric | Value |
|---|---:|
| Accuracy | **0.968** |
| Macro F1 | **0.968** |
| Weighted F1 | 0.968 |
| Test loss | 0.124 |
| Weakest classes by F1 | Hardware (0.936), Printer (0.935) |
| Lowest recall | Access/Accounts (0.926) |

| Proposed model | Test accuracy | Test macro F1 |
|---|---:|---:|
| Full attention (2 blocks) | 0.968 | 0.968 |
| No attention blocks | 0.864 | 0.836 |
| One attention block | 0.938 | 0.903 |
| Mean pooling (2 blocks) | 0.906 | 0.880 |
| TF-IDF + LogisticRegression | 0.903 | 0.884 |
| TF-IDF + LinearSVC | 0.973 | 0.975 |

**Interpretation:** the full attention model is the strongest neural variant in this single-seed run. TF-IDF + LinearSVC edges it by 0.007 macro F1 (0.975 vs 0.968), which is effectively a tie on 404 test tickets. The attention model's value is inspectability, not a clear accuracy advantage. All results are single-seed and the test split is small.

## Synthetic test results (AI-generated `dataset/synthetic.csv`)

`dataset/synthetic.csv` contains **600 AI-generated synthetic tickets** (75 per class across the same 8 classes). **The synthetic test data was generated using AI** and was never used for training, validation, or model selection. All 600 tickets are scored with each model's raw argmax over the 8 classes; no tickets are excluded and no label mapping is needed.

| Model | Synthetic accuracy | Synthetic macro F1 | Mean confidence | In-domain macro F1 |
|---|---:|---:|---:|---:|
| Full attention (2 blocks) | 0.512 | 0.510 | 0.760 | 0.968 |
| No attention blocks | 0.458 | 0.447 | 0.639 | 0.836 |
| One attention block | 0.533 | 0.530 | 0.772 | 0.903 |
| Mean pooling (2 blocks) | 0.440 | 0.444 | 0.758 | 0.880 |
| TF-IDF + LogisticRegression | 0.520 | 0.510 | 0.284 | 0.884 |
| TF-IDF + LinearSVC | 0.610 | 0.611 | 0.204 | 0.975 |

Mean confidence for `tfidf_linearsvc` is a softmax over decision margins, not a calibrated probability; for `tfidf_logreg` it is `predict_proba`.

Full attention model per class on the synthetic test set:

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Access/Accounts | 0.547 | 0.693 | **0.612** | 75 |
| Email | 0.725 | 0.387 | 0.504 | 75 |
| Hardware | 0.391 | 0.813 | 0.528 | 75 |
| Network | 0.967 | 0.387 | 0.552 | 75 |
| Other | 0.415 | 0.360 | **0.386** | 75 |
| Printer | 0.636 | 0.467 | 0.538 | 75 |
| Security | 0.416 | 0.560 | 0.477 | 75 |
| Software | 0.552 | 0.427 | 0.481 | 75 |
| **Overall** | **0.581** | **0.512** | **0.510** | **600** |

- Accuracy: **0.512**; weighted F1: 0.510.
- TF-IDF + LinearSVC is the strongest model on the synthetic test set (0.610 accuracy / 0.611 macro F1); the full attention model is the strongest neural variant.
- Full attention strongest class: Access/Accounts (F1 0.612); weakest: Other (F1 0.386).
- Vocabulary coverage: 81.9% (18.1% OOV); content-word OOV: 38.6%; median per-ticket OOV: 17.7%; 1.7% of tickets have more than 30% unseen tokens.
- **Data caveat:** `synthetic.csv` was generated using AI. Synthetic-test scores measure generalization to AI-generated wording under the same 8-class taxonomy, not accuracy on real helpdesk tickets.
- Full report: `reports/synthetic_evaluation.md`; per-ticket predictions: `reports/synthetic_predictions.csv`.

## Robustness, calibration, and abstention

| Check | Result |
|---|---|
| 15% character typos | accuracy 0.903 (-0.064) |
| 20% word dropout | accuracy 0.911 (-0.057) |
| 40% word dropout | accuracy 0.822 (-0.146) |
| Truncate to first half | accuracy 0.975 (+0.007) |
| Shuffle word order | accuracy 0.965 (-0.002) |
| In-domain ECE | 0.048 (mean confidence 0.925 vs accuracy 0.968) |
| Synthetic-test ECE | 0.248 (mean confidence 0.760 vs accuracy 0.512) |
| In-domain threshold 0.70 | coverage 93.8%, accepted accuracy 98.9% |
| In-domain threshold 0.90 | coverage 81.9%, accepted accuracy 100.0% |
| Synthetic-test threshold 0.70 | coverage 65.3%, accepted accuracy 63.5% |
| Synthetic-test threshold 0.90 | coverage 35.8%, accepted accuracy 76.7% |

- The model is overconfident on the AI-generated synthetic test set; an in-domain confidence threshold is unsafe after distribution shift.
- Shuffling word order changes only 0.5% of predictions, so the model behaves mostly like a keyword classifier.
- Confidence remains high (0.880-0.927) under every input perturbation.

## Intended use and limitations

- **Intended:** portfolio/research demonstration of training, synthetic-test evaluation, robustness, calibration, ablation, and a Gradio demo.
- **Not intended:** production routing or any high-stakes decision.
- **Synthetic, templated training data:** 3,996 tickets generated from 205 templates (`source=template`). The English is natural and grammatical and splits are template-disjoint, but it is cleaner and more repetitive than real helpdesk traffic.
- **AI-generated synthetic test data:** `dataset/synthetic.csv` was generated using AI and is balanced across the same 8 classes. It is not real helpdesk traffic; synthetic-test scores measure wording shift, not production accuracy.
- **Small test sets:** 404 in-domain test tickets and 600 synthetic test tickets; a single seed gives no confidence intervals or multi-seed variance estimates.
- **Generalization gap:** the full attention model drops from 0.968 accuracy / 0.968 macro F1 in-domain to 0.512 accuracy / 0.510 macro F1 on the AI-generated synthetic test set. The best model there is TF-IDF + LinearSVC at 0.610 accuracy / 0.611 macro F1.
- **Vocabulary gap and overconfidence:** 18.1% of synthetic tokens (38.6% of content words) are unseen by the model; synthetic-test ECE is 0.248.
- **Small architecture effect vs baselines:** TF-IDF + LinearSVC matches or slightly exceeds the full attention model.
- **PII:** no additional PII handling beyond the source datasets; the AI-generated synthetic test set contains no real customer PII.

## Maintenance and reproduction

- Download/prepare training data: `.venv\Scripts\python.exe scripts\prepare_dataset.py`
- Train main model: `.venv\Scripts\python.exe scripts\train_full_attention.py`
- Train other proposed models: `scripts\train_no_blocks.py`, `train_one_layer.py`, `train_mean_pooling.py`, `train_tfidf_logreg.py`, `train_tfidf_linearsvc.py`
- Synthetic test evaluation (AI-generated `dataset/synthetic.csv`): `.venv\Scripts\python.exe scripts\evaluate.py`
- Ablation + comparison figures: `.venv\Scripts\python.exe scripts\ablation.py`
- Rebuild comparison only: `.venv\Scripts\python.exe scripts\compare_models.py`
- Robustness: `.venv\Scripts\python.exe scripts\robustness.py`
- Calibration/abstention: `.venv\Scripts\python.exe scripts\abstention.py`
- Attention examples: `.venv\Scripts\python.exe scripts\attention_examples.py`
- Demo: `.venv\Scripts\python.exe scripts\app.py`

Reports and figures: `reports/` and `reports/figures/`. Raw data (`dataset/`) and checkpoints (`models/`) are gitignored.
