# Model Card: TicketAttentionClassifier

## Overview

| Field | Value |
|---|---|
| Model | TicketAttentionClassifier |
| Version | 0.1.0 |
| Task | IT support ticket classification |
| Classes | **8:** Access, Administrative rights, HR Support, Hardware, Internal Project, Miscellaneous, Purchase, Storage |
| Parameters | 1,423,496 (1.4M) |
| Framework | PyTorch 2.14.1, CUDA 13.0, Python 3.14 |
| Training data | Kaggle IT Service Ticket Classification, 47,837 tickets |
| Checkpoint | `models/kaggle_topic_attention.pt` (gitignored) |

### Architecture

```text
tokens -> token embedding + positional embedding
       -> 2 x attention block (4-head self-attention + feed-forward)
       -> LayerNorm
       -> attention pooling (returns token weights)
       -> linear head (128 -> 8 classes)
```

- Vocabulary: 8,655 tokens. Max sequence length: 256 tokens.
- Main checkpoint: best epoch 4; early stopped after epoch 9.
- Training: AdamW, lr 1e-3, batch 64, dropout 0.2, label smoothing 0.05, cosine schedule, early stopping patience 5.
- Split: stratified 70 / 15 / 15, seed 42 -> 33,485 / 7,176 / 7,176.

## In-domain results (Kaggle test, 7,176 tickets)

| Metric | Value |
|---|---:|
| Accuracy | **0.861** |
| Macro F1 | **0.862** |
| Test loss | 0.456 |
| Weakest class | Administrative rights (F1 0.789, recall 0.758) |

| Proposed model | Test accuracy | Test macro F1 |
|---|---:|---:|
| Full attention (2 blocks) | 0.861 | 0.862 |
| No attention blocks | 0.858 | 0.859 |
| One attention block | 0.864 | 0.866 |
| Mean pooling (2 blocks) | 0.861 | 0.860 |
| TF-IDF + LogisticRegression | 0.850 | 0.841 |
| TF-IDF + LinearSVC | 0.858 | 0.858 |

**Interpretation:** all neural variants are within 0.007 macro F1, which is within single-seed noise. TF-IDF + LinearSVC is within 0.004 of the full model. The attention model's value is inspectability, not a large accuracy gain.

## External transfer (Zenodo, all 657 tickets mapped to model classes)

Each Zenodo queue maps directly to one of the model's 8 classes: `Active Directory` -> `Access`; `Computer-Services` and `EOL` -> `Hardware`; `Fileservice` -> `Storage`; `Software` -> `Administrative rights`; `O365` and `Support general` -> `Miscellaneous`. All 657 tickets are scored with the raw argmax; no tickets are excluded.

| Mapped class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Miscellaneous | 0.496 | 0.617 | 0.550 | 313 |
| Storage | 0.913 | 0.688 | **0.785** | 138 |
| Hardware | 0.061 | 0.020 | 0.030 | 99 |
| Administrative rights | 0.083 | 0.034 | 0.049 | 58 |
| Access | 0.206 | 0.429 | 0.278 | 49 |
| **Overall** | **0.352** | **0.358** | **0.338** (macro F1) | **657** |

- Accuracy: **0.476**; weighted F1: 0.456.
- Queue accuracy: Fileservice 68.8%, Support general 62.4%, O365 59.8%, Active Directory 42.9%, Computer-Services 4.9%, Software 3.4%, EOL 0.0%.
- Token coverage: 74.0% (26.0% OOV); content-word OOV: 28.7%.
- 25.9% of Zenodo tickets have more than 30% unseen words.
- Hardware and Administrative rights fail mostly because EOL, Software, and Computer-Services tickets are predicted as Miscellaneous. The manual mapping is approximate, not an exact 1:1 taxonomy.

## Robustness, calibration, and abstention

| Check | Result |
|---|---|
| 15% character typos | accuracy 0.829 (-0.032) |
| 20% word dropout | accuracy 0.829 (-0.032) |
| 40% word dropout | accuracy 0.784 (-0.077) |
| Truncate to first half | accuracy 0.796 (-0.065) |
| Shuffle word order | accuracy 0.860 (-0.001) |
| Kaggle ECE | 0.041 (mean confidence 0.902 vs accuracy 0.861) |
| Zenodo ECE | 0.361 (mean confidence 0.838 vs accuracy 0.476) |
| Kaggle threshold 0.70 | coverage 89.9%, accepted accuracy 90.2% |
| Kaggle threshold 0.90 | coverage 74.1%, accepted accuracy 94.7% |
| Zenodo threshold 0.70 | coverage 78.5%, accepted accuracy 54.3% |

- The model is overconfident on real external tickets; a Kaggle-tuned threshold is unsafe after distribution shift.
- Word order barely matters, so the model behaves mostly like a keyword classifier.

## Excluded dataset

`customer_support_tickets.csv` (8,469 rows, 5 classes) was audited and excluded. TF-IDF scores 70.1% train / 19.2% test; the attention model scores 65.3% train / 19.4% test, against ~20% chance. Its labels appear independent of the text.

## Intended use and limitations

- **Intended:** portfolio/research demonstration of training, external evaluation, robustness, calibration, ablation, and a Gradio demo.
- **Not intended:** production routing or any high-stakes decision.
- **Text artifact:** Kaggle `Document` text is preprocessed/anonymized and garbled.
- **Taxonomy mismatch:** Zenodo's 7 queues are manually mapped to the model's 8 classes; transfer accuracy is 0.476.
- **Small architecture effect:** attention layers do not clearly beat simpler variants.
- **Single seed:** no confidence intervals or multi-seed runs.
- **Truncation:** 1.3% of Kaggle tickets exceed 256 tokens.
- **PII:** no additional PII handling beyond the source dataset.

## Maintenance and reproduction

- Train main model: `.venv\Scripts\python.exe scripts\train_full_attention.py`
- Train other proposed models: `scripts\train_no_blocks.py`, `train_one_layer.py`, `train_mean_pooling.py`, `train_tfidf_logreg.py`, `train_tfidf_linearsvc.py`
- External evaluation: `.venv\Scripts\python.exe scripts\evaluate.py`
- Ablation + comparison figures: `.venv\Scripts\python.exe scripts\ablation.py`
- Rebuild comparison only: `.venv\Scripts\python.exe scripts\compare_models.py`
- Robustness: `.venv\Scripts\python.exe scripts\robustness.py`
- Calibration/abstention: `.venv\Scripts\python.exe scripts\abstention.py`
- Data audit: `.venv\Scripts\python.exe scripts\data_audit.py`
- Attention examples: `.venv\Scripts\python.exe scripts\attention_examples.py`
- Demo: `.venv\Scripts\python.exe scripts\app.py`

Reports and figures: `reports/` and `reports/figures/`. Raw data (`dataset/`) and checkpoints (`models/`) are gitignored.
