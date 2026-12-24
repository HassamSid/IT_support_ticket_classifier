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

## External transfer (Zenodo, all 657 tickets mapped to model classes)

Each Zenodo queue maps directly to one of the model's 8 classes: `Active Directory` and `Fileservice` -> `Access/Accounts`; `Computer-Services` and `EOL` -> `Hardware`; `O365` -> `Email`; `Software` -> `Software`; `Support general` -> `Other`. All 657 tickets are scored with the raw argmax; no tickets are excluded.

| Mapped class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Access/Accounts | 0.462 | 0.230 | 0.307 | 187 |
| Email | 0.277 | 0.587 | **0.376** | 92 |
| Hardware | 0.043 | 0.051 | 0.047 | 99 |
| Other | 0.333 | 0.005 | 0.009 | 221 |
| Software | 0.312 | 0.172 | 0.222 | 58 |
| **Overall** | **0.286** | **0.209** | **0.192** (macro F1) | **657** |

- Accuracy: **0.172**; weighted F1: 0.170.
- Queue accuracy: O365 58.7%, Active Directory 34.7%, Fileservice 18.8%, Software 17.2%, Computer-Services 12.2%, Support general 0.5%, EOL 0.0%.
- Vocabulary coverage: 54.1% (45.9% OOV); content-word OOV: 49.2%; median per-ticket OOV: 40.0%.
- 76.1% of Zenodo tickets have more than 30% unseen tokens.
- 33.3% of predictions fall in model classes not used by the mapping (Network, Printer, Security).
- The manual mapping is approximate, not an exact 1:1 taxonomy. External transfer is a distribution-shift estimate, not a production accuracy claim.

## Robustness, calibration, and abstention

| Check | Result |
|---|---|
| 15% character typos | accuracy 0.903 (-0.064) |
| 20% word dropout | accuracy 0.911 (-0.057) |
| 40% word dropout | accuracy 0.822 (-0.146) |
| Truncate to first half | accuracy 0.975 (+0.007) |
| Shuffle word order | accuracy 0.965 (-0.002) |
| In-domain ECE | 0.048 (mean confidence 0.925 vs accuracy 0.968) |
| Zenodo ECE | 0.581 (mean confidence 0.753 vs accuracy 0.172) |
| In-domain threshold 0.70 | coverage 93.8%, accepted accuracy 98.9% |
| In-domain threshold 0.90 | coverage 81.9%, accepted accuracy 100.0% |
| Zenodo threshold 0.70 | coverage 61.8%, accepted accuracy 20.0% |
| Zenodo threshold 0.90 | coverage 25.7%, accepted accuracy 30.8% |

- The model is severely overconfident on real external tickets; an in-domain confidence threshold is unsafe after distribution shift.
- Shuffling word order changes only 0.5% of predictions, so the model behaves mostly like a keyword classifier.
- Confidence remains high (0.880-0.927) under every input perturbation.

## Intended use and limitations

- **Intended:** portfolio/research demonstration of training, external evaluation, robustness, calibration, ablation, and a Gradio demo.
- **Not intended:** production routing or any high-stakes decision.
- **Synthetic, templated training data:** 3,996 tickets generated from 205 templates (`source=template`). The English is natural and grammatical and splits are template-disjoint, but it is cleaner and more repetitive than real helpdesk traffic.
- **Small test split:** 404 tickets; a single seed gives no confidence intervals or multi-seed variance estimates.
- **Taxonomy and domain shift:** Zenodo's 7 queues are manually mapped to the model's 8 classes; external accuracy is 0.172 and ECE is 0.581.
- **Large vocabulary gap:** 45.9% of Zenodo tokens are unseen by the model.
- **Small architecture effect vs baselines:** TF-IDF + LinearSVC matches or slightly exceeds the full attention model.
- **PII:** no additional PII handling beyond the source datasets.

## Maintenance and reproduction

- Download/prepare training data: `.venv\Scripts\python.exe scripts\prepare_dataset.py`
- Train main model: `.venv\Scripts\python.exe scripts\train_full_attention.py`
- Train other proposed models: `scripts\train_no_blocks.py`, `train_one_layer.py`, `train_mean_pooling.py`, `train_tfidf_logreg.py`, `train_tfidf_linearsvc.py`
- External evaluation: `.venv\Scripts\python.exe scripts\evaluate.py`
- Ablation + comparison figures: `.venv\Scripts\python.exe scripts\ablation.py`
- Rebuild comparison only: `.venv\Scripts\python.exe scripts\compare_models.py`
- Robustness: `.venv\Scripts\python.exe scripts\robustness.py`
- Calibration/abstention: `.venv\Scripts\python.exe scripts\abstention.py`
- Attention examples: `.venv\Scripts\python.exe scripts\attention_examples.py`
- Demo: `.venv\Scripts\python.exe scripts\app.py`

Reports and figures: `reports/` and `reports/figures/`. Raw data (`dataset/`) and checkpoints (`models/`) are gitignored.
