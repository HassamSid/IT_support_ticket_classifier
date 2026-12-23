# IT Ticket Routing with an Attention Classifier

A PyTorch ticket-classification prototype that routes IT support tickets into queues, with an emphasis on **honest evaluation**: in-domain accuracy, cross-dataset transfer to real helpdesk tickets, robustness to input noise, calibration/abstention, architecture ablations, and a small interactive demo.

The headline is not just a high in-domain score. It is the full picture:

- **In-domain (Kaggle test, 7,176 tickets, 8 classes):** 86.1% accuracy / 0.862 macro F1.
- **External transfer (Zenodo real tickets, 449 mapped tickets):** 57.7% accuracy / 0.451 macro F1, with 26.0% of tokens unseen by the training vocabulary.
- **Calibration under shift:** expected calibration error rises from 0.041 in-domain to 0.354 on real tickets, so a confidence threshold tuned on Kaggle does not transfer safely.
- **Robustness:** 40% word dropout costs 7.7 accuracy points; shuffling word order costs only 0.1 points, confirming that the model behaves mostly like a keyword-driven bag-of-tokens classifier.
- **Ablation:** a one-layer variant (0.866 macro F1) and TF-IDF + LinearSVC (0.858 macro F1) are essentially tied with the two-layer attention model (0.862 macro F1). The neural model's value here is interpretability, not a large accuracy win.
- **Model comparison artifacts:** each proposed model has its own training script under [`scripts/`](scripts/), with per-model and combined confusion-matrix figures plus per-metric comparison figures in [`reports/figures/`](reports/figures/).

A full model card is in [`MODEL_CARD.md`](MODEL_CARD.md). Every number below is reproducible with the scripts in this repo and is stored under [`reports/`](reports/).

---

## Results at a glance

| Evaluation | Data | Metric | Result |
|---|---|---|---|
| In-domain test | Kaggle, 7,176 tickets, 8 classes | Accuracy / macro F1 | **0.861 / 0.862** |
| Best classical baseline | TF-IDF (1-2 grams) + LinearSVC | Accuracy / macro F1 | 0.858 / 0.858 |
| External transfer | Zenodo, 449 mapped tickets, 4 coarse buckets | Accuracy / macro F1 | **0.577 / 0.451** |
| Token coverage on Zenodo | 657 real tickets, 22,009 tokens | Tokens in training vocab | 74.0% (OOV 26.0%) |
| Robustness, worst case | Kaggle test, 40% word dropout | Accuracy drop | 7.7 points |
| Calibration, in-domain | Kaggle test, 15 bins | ECE (mean conf - acc) | 0.041 (+0.041) |
| Calibration, shifted | Zenodo mapped tickets | ECE (mean conf - acc) | 0.354 (+0.324) |
| Abstention, in-domain | Threshold 0.70 | Coverage / accuracy on accepted | 89.9% / 90.2% |
| Abstention, shifted | Zenodo, threshold 0.70 | Coverage / accuracy on accepted | 90.6% / 58.2% |

---

## 1. Problem statement

IT helpdesks receive tickets that must be routed to the right queue (Access, Hardware, Storage, HR Support, Purchase, and so on). Manual triage is slow and inconsistent; automatic routing can cut response time, but a confident misroute is worse than an explicit "send to a person".

This project builds an inspectable attention-based classifier and asks the questions a reviewer should ask:

1. Does it work on held-out data from the same distribution?
2. Does it generalize to real tickets from another company and taxonomy?
3. How does it fail when text is noisy, truncated, or reordered?
4. Can its confidence be trusted enough to abstain from routing?
5. Which parts of the architecture actually matter?

---

## 2. Datasets and their roles

| Dataset | Rows | Role | Used for |
|---|---:|---|---|
| **Kaggle IT Service Ticket Classification** (`all_tickets_processed_improved_v3.csv`) | 47,837 | Primary train / validation / test | Train the model, tune it on validation, report in-domain test metrics |
| **Zenodo IT support tickets** (`X_test.csv` + `y_test.csv`) | 657 | External test only, never trained on | Cross-dataset transfer, OOV analysis, calibration under shift |
| **`customer_support_tickets.csv`** | 8,469 | **Excluded** | Documented as a data-audit negative result only |

### Kaggle primary benchmark

- 47,837 rows, 8 classes: `Hardware` (13,617), `HR Support` (10,915), `Access` (7,125), `Miscellaneous` (7,060), `Storage` (2,777), `Purchase` (2,464), `Internal Project` (2,119), `Administrative rights` (1,760).
- Text column: `Document`; label column: `Topic_group`.
- Stratified **70 / 15 / 15** split with seed 42: 33,485 train / 7,176 validation / 7,176 test.
- Input length: mean 43.6 tokens, median 26, max 981; truncated or padded to 256 tokens.
- Training vocabulary: 8,655 tokens (minimum frequency 2, cap 30,000).

**Important caveat about the text:** the `Document` column has clearly been through a preprocessing/anonymization pipeline (PII masks, token scrambling, paraphrasing). It looks like:

> `connection with icon icon dear please setup icon per icon engineers please let other details needed thanks...`

It is not how customers write. The model learns lexical cues from this processed artifact, which is exactly why the external evaluation matters.

### Zenodo external test

- `X_test.csv` + `y_test.csv`: 657 genuine, manually labelled tickets from a different company and helpdesk, with different queue names and multilingual text. The Zenodo *train* split (1,572 tickets) is present in `dataset/` but is not used. No Zenodo data is used for training or tuning.
- The two taxonomies differ, so transfer is scored on a manually defined **coarse four-bucket mapping** (published in [`reports/zenodo_transfer.md`](reports/zenodo_transfer.md)):

| Coarse bucket | Kaggle classes | Zenodo queues |
|---|---|---|
| Accounts & Access | Access, Administrative rights | Active Directory |
| Hardware & Devices | Hardware | Computer-Services |
| Files & Storage | Storage | Fileservice |
| General / Other | Miscellaneous | Support general |

- Kaggle classes with no defensible counterpart (`HR Support`, `Internal Project`, `Purchase`) and Zenodo queues with no counterpart (`O365` 92, `Software` 58, `EOL` 58) are excluded from scoring. **449 of 657** Zenodo test tickets are scored; **208 (31.7%)** are excluded.
- Coarse predictions are constrained to the four buckets: probabilities of unmapped Kaggle classes are dropped and the remaining mass is renormalized. The unconstrained raw-argmax agreement is also reported (0.572).

### Excluded: `customer_support_tickets.csv` (data audit)

This 8,469-row dataset with 5 `Ticket Type` classes was audited and excluded. Its labels are statistically independent of the text:

| Model | Train accuracy | Test accuracy | Chance level |
|---|---:|---:|---:|
| TF-IDF + LogisticRegression | 70.1% | **19.2%** | 20.0% (majority class: 20.7%) |
| Attention classifier (`scripts/train.py`) | 65.3% | **19.4%** | 20.0% |

Both models memorize the training set and score at chance on held-out text, the signature of randomized/synthetic labels. Documenting this negative result is part of the project's data rigor; see [`reports/data_audit.md`](reports/data_audit.md). The dataset is never used for training or evaluation.

---

## 3. Model architecture

`TicketAttentionClassifier` in [`scripts/train.py`](scripts/train.py) is a compact transformer-style encoder with additive attention pooling:

```text
Ticket text
  -> lowercase tokenization ([a-z0-9_]+), truncate to 256 tokens
  -> token embedding (8,655 x 128) * sqrt(128)
   + learned positional embedding (256 x 128)
  -> dropout (0.2), zero out padding positions

  -> 2 x AttentionBlock (pre-norm, residual):
       x = x + MultiheadAttention(LayerNorm(x))     # 4 heads, padding-aware
       x = x + FFN(LayerNorm(x))                    # 128 -> 256 -> 128, GELU, dropout 0.2

  -> LayerNorm
  -> AttentionPooling:  score_t = v^T tanh(W h_t)
                        weights = softmax(scores over real tokens only)
                        pooled  = sum_t weights_t * h_t
  -> dropout -> Linear(128 -> 8 classes)
```

- **Parameters:** 1,423,496 (most of them in the token embedding).
- **Attention pooling** returns token weights, which power the attention examples and the Gradio visualization.
- A masked **mean-pooling** variant (`MeanPooling`) is included for the ablation study and selected with `--pooling mean`; `--num-layers` controls the number of attention blocks (0, 1, 2, ...). The full, 0-block, 1-block, and mean-pooling configurations also have dedicated training scripts under `scripts/`.

---

## 4. Training setup

| Setting | Value |
|---|---|
| Split | Stratified 70 / 15 / 15, seed 42 |
| Optimizer | AdamW, lr 1e-3, weight decay 1e-4 |
| Schedule | CosineAnnealingLR over 20 epochs, eta_min = 1e-5 |
| Regularization | Dropout 0.2, label smoothing 0.05, gradient clipping max norm 1.0 |
| Batch size | 64 |
| Epochs | Up to 20, early stopping patience 5 on validation macro F1 |
| Best checkpoint | Epoch 4 (val accuracy 0.859, val macro F1 0.861); stopped after epoch 9 |
| Checkpoint | `models/kaggle_topic_attention.pt` (gitignored, regenerated by `scripts/train_full_attention.py` / `scripts/train.py`) |

Validation macro F1 is the early-stopping/checkpoint criterion; the test split is scored once after restoring the best validation checkpoint.

---

## 5. Results

### 5.1 In-domain Kaggle test (7,176 tickets)

**Accuracy 0.861, macro F1 0.862, test loss 0.456.**

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Access | 0.858 | 0.908 | 0.882 | 1,069 |
| Administrative rights | 0.823 | 0.758 | 0.789 | 264 |
| HR Support | 0.866 | 0.888 | 0.877 | 1,638 |
| Hardware | 0.859 | 0.833 | 0.846 | 2,042 |
| Internal Project | 0.841 | 0.899 | 0.869 | 318 |
| Miscellaneous | 0.847 | 0.813 | 0.829 | 1,059 |
| Purchase | 0.924 | 0.889 | 0.906 | 370 |
| Storage | 0.879 | 0.911 | 0.895 | 416 |
| **Macro average** | **0.862** | **0.862** | **0.862** | **7,176** |

Main confusions (full matrix printed by `scripts/train.py` and saved as [`reports/figures/confusion_full.png`](reports/figures/confusion_full.png)): Hardware -> HR Support (108) and Hardware -> Miscellaneous (75); Miscellaneous -> Hardware (87); HR Support -> Hardware (70). `Administrative rights` is the weakest class by recall (0.758) and has the smallest support.

### 5.2 Baselines and ablation (`reports/ablation.md`)

All neural rows use the same split, optimizer, schedule, and early stopping. Test metrics on the 7,176-row test split:

| Variant | Blocks | Pooling | Parameters | Test accuracy | Test macro F1 | Delta vs full |
|---|---:|---|---:|---:|---:|---:|
| `full` (main model) | 2 | attention | 1,423,496 | 0.861 | 0.862 | +0.000 |
| `no_blocks` | 0 | attention | 1,158,536 | 0.858 | 0.859 | -0.002 |
| `one_layer` | 1 | attention | 1,291,016 | 0.864 | 0.866 | +0.004 |
| `mean_pooling` | 2 | mean | 1,406,856 | 0.861 | 0.860 | -0.002 |

| Classical baseline | Features | Test accuracy | Test macro F1 | Delta vs full |
|---|---:|---:|---:|---:|
| Majority class (always Hardware) | 0 | 0.285 | 0.055 | -0.806 |
| TF-IDF (1-2 grams) + LogisticRegression | 100,000 | 0.850 | 0.841 | -0.021 |
| TF-IDF (1-2 grams) + LinearSVC | 100,000 | 0.858 | 0.858 | -0.004 |

**Takeaways:**

- The attention blocks and attention pooling do not meaningfully beat simpler variants on this dataset; all four neural variants sit within 0.007 macro F1, and the one-layer variant is nominally best. With a single seed, differences around 0.01 are within noise.
- A linear TF-IDF baseline is within 0.004 macro F1 of the full model. The text is short and keyword-driven, so the attention model's practical advantage is inspectability (token weights and the abstention-friendly confidence), not raw accuracy.
- The main checkpoint remains the two-layer attention model as the reference architecture; the ablation is reported honestly rather than selecting the best test variant post hoc.

Each proposed model has a standalone training script: [`train_full_attention.py`](scripts/train_full_attention.py), [`train_no_blocks.py`](scripts/train_no_blocks.py), [`train_one_layer.py`](scripts/train_one_layer.py), [`train_mean_pooling.py`](scripts/train_mean_pooling.py), [`train_tfidf_logreg.py`](scripts/train_tfidf_logreg.py), [`train_tfidf_linearsvc.py`](scripts/train_tfidf_linearsvc.py), and [`train_majority_class.py`](scripts/train_majority_class.py). Each writes its own metrics artifact and confusion-matrix figure. The combined comparison is in [`reports/model_comparison.md`](reports/model_comparison.md); comparison figures and per-model confusion matrices are under [`reports/figures/`](reports/figures/):

![Model metric comparison](reports/figures/comparison_metrics.png)

![Confusion matrix comparison](reports/figures/confusion_matrices_comparison.png)

### 5.3 External transfer: Kaggle -> real Zenodo tickets (`reports/zenodo_transfer.md`)

Trained only on Kaggle, evaluated on 449 mapped Zenodo tickets with the coarse buckets:

| Bucket | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Files & Storage | 0.979 | 0.688 | **0.809** | 138 |
| General / Other | 0.597 | 0.624 | 0.611 | 221 |
| Accounts & Access | 0.235 | 0.490 | 0.318 | 49 |
| Hardware & Devices | 0.105 | 0.049 | **0.067** | 41 |
| **Overall** | **0.479** | **0.463** | **0.451** (macro) | **449** |

- Overall accuracy: **0.577**; macro F1: **0.451**; unconstrained raw-argmax agreement: 0.572; 0.8% of predictions fall outside the coarse scheme.
- **Vocabulary shift:** 22,009 Zenodo test tokens; **74.0%** are in the Kaggle vocabulary (26.0% OOV), and content-word coverage is 71.3% (28.7% OOV). Per-ticket OOV: median 21.0%, p90 41.7%; **25.9%** of tickets have more than 30% OOV.
- **Hardware collapse:** true `Computer-Services` tickets (printers, copiers, scanners, often in Spanish/Portuguese) are routed to `Miscellaneous` / General in 37 of 41 cases. Examples: "Instalar scanner" (confidence 0.99), "Impresoras mal funcionamiento" (0.97), "Update names on the Shakopee Copier" (0.97).
- **Accounts & Access** has high recall (0.490) but low precision (0.235): many General/Other tickets are predicted as Access.
- **Files & Storage** transfers best because "file share", "folder", and similar tokens survive the vocabulary gap and map cleanly to `Storage`.
- This is a cross-company distribution-shift estimate, not a production accuracy claim.

### 5.4 Robustness to input perturbations (`reports/robustness.md`)

Deterministic perturbations applied to the raw 7,176 test tickets (fresh `numpy.random.default_rng(42)` per condition):

| Condition | Accuracy | Macro F1 | Accuracy drop | Predictions changed | Mean confidence |
|---|---:|---:|---:|---:|---:|
| clean | 0.861 | 0.862 | 0.000 | 0.0% | 0.902 |
| 15% char typos | 0.829 | 0.830 | 0.032 | 8.1% | 0.896 |
| 20% word dropout | 0.829 | 0.827 | 0.032 | 8.1% | 0.899 |
| 40% word dropout | 0.784 | 0.782 | 0.077 | 15.7% | 0.891 |
| Truncate to first half | 0.796 | 0.796 | 0.065 | 16.1% | 0.900 |
| Shuffle word order | 0.860 | 0.859 | 0.001 | 2.2% | 0.901 |

![Robustness by perturbation](reports/figures/robustness.png)

- Removing keywords (dropout) or cutting off the second half of a ticket hurts most, as expected for a keyword-driven classifier.
- Shuffling order changes almost nothing: despite positional embeddings and self-attention, the model is effectively order-insensitive on this dataset.
- Confidence stays around 0.89-0.90 under every perturbation, another sign that softmax confidence is not a reliable robustness signal.

### 5.5 Calibration and abstention (`reports/abstention.md`)

**In-domain (Kaggle test):** mean top-1 confidence 0.902 vs accuracy 0.861 (gap +0.041), **ECE 0.041** over 15 equal-width bins. Most predictions sit in [0.93, 1.00), where accuracy is 0.958 vs mean confidence 0.969. Lower-confidence bins are slightly *under*confident (accuracy above confidence), while the overall gap is mild overconfidence.

| Threshold | Accepted | Coverage | Accuracy on accepted | Selective macro F1 | Share of errors rejected |
|---:|---:|---:|---:|---:|---:|
| 0.00 | 7,176 | 100.00% | 0.861 | 0.862 | 0.0% |
| 0.50 | 7,018 | 97.80% | 0.872 | 0.873 | 9.8% |
| 0.60 | 6,748 | 94.05% | 0.888 | 0.890 | 24.4% |
| 0.70 | 6,454 | 89.94% | 0.902 | 0.903 | 36.7% |
| 0.80 | 6,048 | 84.28% | 0.920 | 0.920 | 51.5% |
| 0.90 | 5,320 | 74.14% | 0.947 | 0.948 | 71.5% |
| 0.95 | 4,441 | 61.89% | 0.967 | 0.969 | 85.2% |

**Under shift (Zenodo, 449 mapped tickets):** coarse-bucket mean confidence 0.901 vs accuracy 0.577 (**gap +0.324, ECE 0.354**). The raw 8-class top-1 confidence averages 0.838 across all 657 tickets. A Kaggle-tuned threshold is therefore unsafe:

| Threshold | Accepted | Coverage | Accuracy on accepted | Share of errors rejected |
|---:|---:|---:|---:|---:|
| 0.00 | 449 | 100.00% | 0.577 | 0.0% |
| 0.70 | 407 | 90.65% | 0.582 | 10.5% |
| 0.80 | 384 | 85.52% | 0.583 | 15.8% |
| 0.90 | 331 | 73.72% | 0.565 | 24.2% |

![Reliability and abstention curves](reports/figures/abstention.png)

**Takeaway:** abstention works in-domain (a 0.90 threshold raises accuracy from 0.861 to 0.947 while keeping 74.1% coverage), but under distribution shift the model stays confident while becoming wrong. Production use requires recalibrating on labelled target-domain tickets (or temperature scaling) and monitoring OOV rate and confidence drift.

### 5.6 Attention examples (`reports/attention_examples.md`)

Token weights from additive attention pooling (they sum to 1 over real tokens; diagnostic only, not causal explanation):

| Case | True -> Predicted (confidence) | Top attended tokens |
|---|---|---|
| Correct Hardware | Hardware -> Hardware (0.979) | `certificates` (0.102), `assign` (0.093), `by` (0.087), `sonar` (0.056), `integration` (0.054) |
| Correct Storage | Storage -> Storage (0.983) | `mailbox` (0.079), `location` (0.076), `head` (0.071), `created` (0.062), `november` (0.061) |
| Confident error | HR Support -> Hardware (0.977) | `train` (0.050 x3), `access` (0.046), `server` (0.039), `via` (0.038) |

The error example text ("access to train test db server ... tester registered under ...") is garbled, and the model latches onto `server`/`access`/`train` cues to confidently predict Hardware. Repeated tokens each receive their own weight, which is visible in the token list.

---

## 6. Error analysis and limitations

- **Preprocessed source text:** the Kaggle `Document` column is not natural language; the demo works on garbled token sequences. Clean English in the Gradio demo is out-of-distribution and often triggers abstention or wrong labels with high confidence.
- **Taxonomy mismatch:** Zenodo has queues (O365, Software, EOL) with no Kaggle counterpart; 31.7% of external test tickets are excluded, and the four-bucket mapping is manual. Transfer numbers are indicative, not like-for-like.
- **Vocabulary gap:** 26.0% token OOV and 28.7% content-word OOV on real tickets; 25.9% of tickets have >30% OOV. Domain words such as `nexthink`, `firewall`, `skype`, `office`, `company`, `username` map to `<unk>`.
- **Hardware bucket collapse:** minority/hardware-like tickets in another language and phrasing are the biggest transfer failure (F1 0.067).
- **Overconfidence under shift:** ECE rises from 0.041 to 0.354; confidence thresholds do not transfer.
- **Small architectural effect:** the attention model is within 0.004 macro F1 of TF-IDF + LinearSVC; single-seed ablations have run-to-run noise around 0.01.
- **Single seed / no full hyperparameter search:** results are point estimates; no confidence intervals or bootstrap tests are reported.
- **Truncation at 256 tokens:** 1.3% of Kaggle tickets (612 of 47,837) exceed this (p99 284, max 981 tokens); informative text in very long tickets may be dropped.
- **Not production-ready:** no real helpdesk data, no time-based split, no monitoring, no PII handling beyond what the source data already masks, no human-in-the-loop feedback.

---

## 7. Interactive demo (Gradio)

[`scripts/app.py`](scripts/app.py) is a small Gradio 6 app (verified with Gradio 6.34.0 on Python 3.14):

```powershell
.venv\Scripts\python.exe scripts\app.py
# open http://127.0.0.1:7860/
```

Features:

- Ticket text box with example tickets and a **Classify** button.
- Predicted category and top-3 probabilities.
- Attention-highlighted tokens (low / medium / high weight) with a color legend.
- **Abstention banner** when confidence is below the slider threshold (default 0.70): shows the suggested category and asks for human triage instead of auto-routing.
- Detail panel with the top attended tokens, unseen-token (OOV) rate, truncation warning, and shading legend.
- Importable `predict(text, threshold=0.70)` function for tests or reuse.

The demo is a research interface, not a production router. Example smoke-test result: the realistic ticket "outlook won t open error 0x8004010f after update, please reset password and grant mailbox access" is predicted `Administrative rights` at 59.5% confidence and therefore **abstained** under the 0.70 threshold.

---

## 8. How to run

Requirements: Python >= 3.14, [`uv`](https://docs.astral.sh/uv/), and the dataset files placed under `dataset/` (the folder is gitignored):

```text
dataset/
  all_tickets_processed_improved_v3.csv   # Kaggle primary dataset
  X_test.csv, y_test.csv                  # Zenodo external test (657 tickets)
  customer_support_tickets.csv            # audited and excluded (optional, for data_audit.py)
  X_train.csv, y_train.csv                # Zenodo train (not used)
```

```powershell
# Install dependencies (torch cu130, gradio, scikit-learn, pandas, matplotlib, ...)
uv sync

# 1. Train the main attention classifier on Kaggle (writes models/kaggle_topic_attention.pt)
.venv\Scripts\python.exe scripts\train_full_attention.py

# 1b. Or train any other proposed model with its own script
.venv\Scripts\python.exe scripts\train_no_blocks.py
.venv\Scripts\python.exe scripts\train_one_layer.py
.venv\Scripts\python.exe scripts\train_mean_pooling.py
.venv\Scripts\python.exe scripts\train_tfidf_logreg.py
.venv\Scripts\python.exe scripts\train_tfidf_linearsvc.py
.venv\Scripts\python.exe scripts\train_majority_class.py

# 2. External evaluation on Zenodo real tickets (writes reports/zenodo_transfer.md + predictions CSV)
.venv\Scripts\python.exe scripts\evaluate.py

# 3. Run/reuse all model training scripts, make comparison tables + figures (writes reports/ablation.*, reports/model_comparison.*)
.venv\Scripts\python.exe scripts\ablation.py
# Rebuild only the comparison figures/tables from existing artifacts
.venv\Scripts\python.exe scripts\compare_models.py

# 4. Robustness perturbations (writes reports/robustness.md, CSV, and figure)
.venv\Scripts\python.exe scripts\robustness.py

# 5. Calibration and abstention (writes reports/abstention.md, thresholds CSV, and figure)
.venv\Scripts\python.exe scripts\abstention.py

# 6. Data audit of the excluded dataset (writes reports/data_audit.md)
.venv\Scripts\python.exe scripts\data_audit.py

# 7. Attention examples used in this README (writes reports/attention_examples.md)
.venv\Scripts\python.exe scripts\attention_examples.py

# 8. Gradio demo
.venv\Scripts\python.exe scripts\app.py
```

Run each model's training script with `--help` for its options (`--csv`, `--epochs`, `--device`, `--seed`, `--skip-existing`, report directories). On a machine without CUDA, pass `--device cpu` (slower). Training the main model takes roughly half a minute on an RTX 4070 SUPER. `scripts/ablation.py --force-retrain` retrains all seven proposed models from scratch; by default it reuses saved artifacts/checkpoints.

---

## 9. Project structure

```text
Ticket_model/
├── scripts/                          # all program files
│   ├── train.py                      # model, tokenizer, training loop, checkpointing
│   ├── train_full_attention.py       # proposed model: 2 attention blocks + attention pooling
│   ├── train_no_blocks.py            # proposed model: 0 blocks + attention pooling
│   ├── train_one_layer.py            # proposed model: 1 block + attention pooling
│   ├── train_mean_pooling.py         # proposed model: 2 blocks + mean pooling
│   ├── train_tfidf_logreg.py         # proposed baseline: TF-IDF + LogisticRegression
│   ├── train_tfidf_linearsvc.py      # proposed baseline: TF-IDF + LinearSVC
│   ├── train_majority_class.py       # proposed baseline: majority class
│   ├── model_utils.py                # shared paths, registry, artifacts, per-model plots
│   ├── compare_models.py             # comparison tables + per-metric/confusion figures
│   ├── ablation.py                   # runs all model scripts and builds ablation.*
│   ├── evaluate.py                   # external Zenodo evaluation + label mapping + OOV stats
│   ├── robustness.py                 # typos/dropout/truncation/shuffle stress tests
│   ├── abstention.py                 # ECE, reliability diagram, coverage/accuracy curves
│   ├── data_audit.py                 # negative-result audit of customer_support_tickets.csv
│   ├── attention_examples.py         # attention-weight examples for the README
│   ├── app.py                        # Gradio demo (abstention + attention highlighting)
│   └── eda.ipynb                     # exploratory data analysis
├── reports/
│   ├── zenodo_transfer.md
│   ├── zenodo_predictions.csv
│   ├── ablation.md / ablation.csv
│   ├── model_comparison.md / model_comparison.csv
│   ├── model_results/                # per-model metrics JSON + confusion CSV
│   ├── robustness.md / robustness.csv
│   ├── abstention.md / abstention_thresholds.csv
│   ├── data_audit.md
│   ├── attention_examples.md
│   └── figures/
│       ├── robustness.png
│       ├── abstention.png
│       ├── confusion_<model>.png     # per-model confusion matrix (counts + normalized)
│       ├── confusion_matrices_comparison.png
│       ├── comparison_metrics.png
│       ├── comparison_<metric>.png   # accuracy, macro_f1, weighted_f1, precision, recall
│       └── comparison_per_class_f1.png
├── models/                           # checkpoints / fitted baselines (gitignored)
├── dataset/                          # raw CSV files (gitignored)
├── pyproject.toml / uv.lock          # dependencies, pytorch-cu130 index, gradio
├── MODEL_CARD.md                     # intended use, out-of-scope use, metrics, limitations
└── README.md
```

---

## 10. What I would do next

1. **Get real labelled tickets from one helpdesk** (even 1,000-3,000) and fine-tune on them with a time-based split; treat Kaggle only as a warm start and benchmark.
2. **Replace word-level tokenization with subword BPE/WordPiece** and/or a pretrained transformer encoder (DistilBERT/DeBERTa) to eliminate the 26% OOV and handle typos, paraphrase, and multilingual tickets. Keep attention pooling or a simple classification head on top.
3. **Calibrate on the target domain:** temperature scaling or Platt scaling on a real validation set, then tune the abstention threshold for a chosen error budget; monitor OOV rate and confidence drift in production.
4. **Active learning loop:** route abstained tickets to humans, log corrections, and retrain - every reassignment is a free label.
5. **Cost-sensitive routing:** per-class thresholds and confusion costs rather than one global confidence threshold.
6. **Statistical rigor:** multi-seed runs, bootstrap confidence intervals, and a small hyperparameter search; report effect sizes for ablations.

---

## 11. Model card and reports

- [`MODEL_CARD.md`](MODEL_CARD.md) - intended use, out-of-scope use, training data, metrics, ethical considerations, maintenance.
- [`reports/zenodo_transfer.md`](reports/zenodo_transfer.md) - mapping, OOV statistics, per-bucket F1, confusion matrix, qualitative examples.
- [`reports/ablation.md`](reports/ablation.md) - neural ablations, TF-IDF/trivial baselines, and comparison figures.
- [`reports/model_comparison.md`](reports/model_comparison.md) - standalone proposed-model comparison with per-metric, per-class F1, and confusion-matrix figures.
- [`reports/robustness.md`](reports/robustness.md) - perturbation stress test and figure.
- [`reports/abstention.md`](reports/abstention.md) - calibration, ECE, abstention thresholds, and figure.
- [`reports/data_audit.md`](reports/data_audit.md) - why `customer_support_tickets.csv` was excluded.
- [`reports/attention_examples.md`](reports/attention_examples.md) - attended tokens for correct and incorrect predictions.
