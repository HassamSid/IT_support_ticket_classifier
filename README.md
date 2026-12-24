# IT Ticket Routing with an Attention Classifier

A PyTorch ticket classifier for IT support tickets, evaluated in-domain, on real external tickets, under input noise, and with calibration / abstention checks.

**How many classes?** The main model predicts **8 classes** from the IT Ticket Triage dataset:

`Access/Accounts`, `Email`, `Hardware`, `Network`, `Other`, `Printer`, `Security`, `Software`.

For external Zenodo evaluation, each of the 7 Zenodo queues is mapped directly to one of the model's 8 classes. All 657 external tickets are scored with the model's raw argmax; no tickets are excluded.

## Results at a glance

| Evaluation | Data | Result |
|---|---|---|
| In-domain accuracy | IT Ticket Triage test, 404 tickets, 8 classes | **0.968** |
| In-domain macro F1 | IT Ticket Triage test | **0.968** |
| Best baseline | TF-IDF + LinearSVC | 0.973 accuracy / 0.975 macro F1 |
| External transfer accuracy | Zenodo, all 657 tickets mapped to model classes | **0.172** |
| External transfer macro F1 | Zenodo, 5 mapped target classes | **0.192** |
| Vocabulary coverage on Zenodo | 22,009 tokens | 54.1% (45.9% OOV) |
| Worst robustness case | 40% word dropout | accuracy drops 0.146 (0.968 -> 0.822) |
| Calibration, in-domain | ECE (15 bins) | 0.048 |
| Calibration, external | ECE (15 bins) | 0.581 |
| Abstention at threshold 0.70, in-domain | coverage 93.8% | accuracy on accepted 98.9% |
| Abstention at threshold 0.70, external | coverage 61.8% | accuracy on accepted 20.0% |

Main takeaway: natural-language training text gives strong in-domain performance, but the training set is small, synthetic, and templated. Transfer to real Zenodo tickets is very weak because the vocabulary and taxonomy shift sharply (45.9% of tokens are unseen), and confidence is badly overconfident under that shift. The neural attention model is also not clearly more accurate than a simple TF-IDF baseline; its main advantage is inspectability.

## Datasets

| Dataset | Source | Size | Use |
|---|---|---|---|
| IT Ticket Triage | [Hugging Face](https://huggingface.co/datasets/shreyabatra6/it-ticket-triage) (Apache-2.0) | 3,996 tickets, 8 classes, 205 templates | Train / validation / test |
| Classification of IT Support Tickets | [Zenodo](https://zenodo.org/records/7648117) ([DOI](https://doi.org/10.5281/zenodo.7648117)) | 2,229 tickets total; 657-ticket test split, 7 queues | External test only, never trained on |

- **Training data:** `dataset/it_ticket_triage.csv`, generated with `python scripts/prepare_dataset.py`. It has columns `id,subject,body,category,priority,source,template_id,split`.
- **Input and target:** the model reads `subject` + `body` and predicts `category`.
- **Official splits:** the dataset's own template-disjoint splits are preserved: 3,218 train / 374 validation / 404 test. Template IDs do not overlap across any pair of splits (165 train, 20 validation, 20 test).
- **Text caveat:** the tickets are synthetic but grammatically natural English. Because all rows come from 205 templates, the dataset is cleaner and more repetitive than real helpdesk traffic.
- **External data:** place Zenodo `X_test.csv` and `y_test.csv` in `dataset/`. The `dataset/` folder is gitignored.
- **Zenodo mapping:** `Active Directory` -> `Access/Accounts`; `Fileservice` -> `Access/Accounts`; `Computer-Services` and `EOL` -> `Hardware`; `O365` -> `Email`; `Software` -> `Software`; `Support general` -> `Other`. All 657 tickets are scored.

## Model

`TicketAttentionClassifier` in `scripts/train.py`:

```text
tokens -> token embedding + positional embedding
       -> 2 x attention block (multi-head self-attention + feed-forward)
       -> LayerNorm
       -> attention pooling (returns token weights)
       -> linear classification head
```

- **Parameters:** 478,728; vocabulary 1,274 tokens; max length 256 tokens.
- Attention pooling weights are used for the attention examples and Gradio highlighting.
- `--num-layers` and `--pooling mean` support the ablation variants.
- Default checkpoint: `models/it_ticket_triage_attention.pt`.

## Training setup

| Setting | Value |
|---|---|
| Split | Official dataset split: 3,218 train / 374 validation / 404 test |
| Optimizer | AdamW, lr 1e-3, weight decay 1e-4 |
| Schedule | Cosine annealing over 20 epochs |
| Batch size | 64 |
| Regularization | Dropout 0.2, label smoothing 0.05, grad clip 1.0 |
| Early stopping | Patience 5 on validation macro F1 |
| Main checkpoint | Best epoch 7; validation accuracy 0.933, validation macro F1 0.932 |

## Results

### 1. In-domain IT Ticket Triage test

**Accuracy 0.968, macro F1 0.968, test loss 0.124.**

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Access/Accounts | 1.000 | 0.926 | 0.961 | 94 |
| Email | 0.975 | 1.000 | 0.987 | 39 |
| Hardware | 0.879 | 1.000 | 0.936 | 51 |
| Network | 1.000 | 0.932 | 0.965 | 59 |
| Other | 0.964 | 0.964 | 0.964 | 28 |
| Printer | 0.879 | 1.000 | 0.935 | 29 |
| Security | 1.000 | 1.000 | 1.000 | 33 |
| Software | 1.000 | 0.986 | 0.993 | 71 |

`Hardware` and `Printer` are the lowest classes by F1 (0.936 and 0.935), and `Access/Accounts` is the lowest by recall (0.926). The 13 test errors are scattered; the largest groups are 4 `Access/Accounts` tickets predicted as `Printer` and 3 `Network` tickets predicted as `Hardware`.

### 2. Proposed model comparison

All models use the same official split; each has its own training script under `scripts/`.

| Model | Test accuracy | Test macro F1 | Script |
|---|---:|---:|---|
| Full attention (2 blocks) | 0.968 | 0.968 | `train_full_attention.py` |
| No attention blocks | 0.864 | 0.836 | `train_no_blocks.py` |
| One attention block | 0.938 | 0.903 | `train_one_layer.py` |
| Mean pooling (2 blocks) | 0.906 | 0.880 | `train_mean_pooling.py` |
| TF-IDF + LogisticRegression | 0.903 | 0.884 | `train_tfidf_logreg.py` |
| TF-IDF + LinearSVC | 0.973 | 0.975 | `train_tfidf_linearsvc.py` |

- The full attention model is the strongest neural variant in this single-seed run. Removing both blocks costs 0.131 macro F1, one block costs 0.064, and replacing attention pooling with mean pooling costs 0.087.
- TF-IDF + LinearSVC edges the full model by 0.007 macro F1 (0.975 vs 0.968) and 0.005 accuracy; on 404 test tickets this is effectively a tie.
- TF-IDF + LogisticRegression trails both at 0.884 macro F1.
- Comparison figures: `reports/figures/comparison_metrics.png`, `reports/figures/confusion_matrices_comparison.png`, and one confusion matrix per model `reports/figures/confusion_<model>.png`.

![Model metric comparison](reports/figures/comparison_metrics.png)

![Confusion matrix comparison](reports/figures/confusion_matrices_comparison.png)

### 3. Prediction resources and trade-offs

All predictions run locally; no model calls an external API. File sizes are the current saved artifacts, which contain everything needed at inference (neural: weights + vocabulary/config; TF-IDF: fitted vectorizer + classifier). The main checkpoint is `models/it_ticket_triage_attention.pt`; the other models use `models/ablations/no_blocks.pt`, `one_layer.pt`, `mean_pooling.pt`, `tfidf_logreg.joblib`, and `tfidf_linearsvc.joblib`.

| Model | Prediction path for one ticket | Input / learned state | Compute and output | Model file |
|---|---|---|---|---|
| Full attention (2 blocks) | lowercase tokens -> embeddings -> 2 self-attention blocks -> attention pooling -> linear head | 1,274-token vocabulary; 256-token cap; 478,728 parameters | PyTorch CPU/GPU; 2 quadratic self-attention blocks (~O(L^2)); returns token attention weights | 1.95 MB `.pt` |
| No attention blocks | embeddings -> attention pooling -> linear head | 1,274-token vocabulary; 256-token cap; 213,768 parameters | PyTorch CPU/GPU; no self-attention blocks (~O(L)); returns pooling weights | 0.88 MB `.pt` |
| One attention block | embeddings -> 1 self-attention block -> attention pooling -> linear head | 1,274-token vocabulary; 256-token cap; 346,248 parameters | PyTorch CPU/GPU; 1 quadratic self-attention block; returns token attention weights | 1.42 MB `.pt` |
| Mean pooling (2 blocks) | embeddings -> 2 self-attention blocks -> masked mean -> linear head | 1,274-token vocabulary; 256-token cap; 462,088 parameters | PyTorch CPU/GPU; 2 quadratic self-attention blocks; uniform pooling weights, no learned token highlighting | 1.88 MB `.pt` |
| TF-IDF + LogisticRegression | ticket -> sparse 1-2 gram TF-IDF vector -> 8 linear class scores | 7,930 features; 8 x 7,930 coefficients | scikit-learn on CPU; sparse vector-matrix multiply; no hard token cap; returns class probabilities | 0.83 MB `.joblib` |
| TF-IDF + LinearSVC | ticket -> sparse 1-2 gram TF-IDF vector -> 8 margin scores -> argmax | 7,930 features; 8 x 7,930 coefficients | scikit-learn on CPU; sparse vector-matrix multiply; no calibrated probabilities or attention weights | 0.83 MB `.joblib` |

- **Neural variants:** reducing from 2 to 1 attention block saves ~132k parameters and ~0.53 MB, but macro F1 drops 0.064. Removing all attention blocks saves ~265k parameters and ~1.07 MB, with a 0.131 macro F1 drop. Mean pooling saves ~17k parameters and ~0.07 MB but gives up learned token highlighting (0.880 macro F1).
- **TF-IDF vs attention:** the TF-IDF artifacts (0.83 MB) are much smaller than the full attention checkpoint (1.95 MB) because the vocabulary is small (7,930 features). LinearSVC matches or slightly exceeds full attention (0.975 vs 0.968 macro F1) using scikit-learn on CPU without PyTorch or a GPU. LogisticRegression uses the same feature count but scores 0.884.
- **Overall trade-off:** the full attention model is the main checkpoint for its token-level weights and inspectability, not for a clear accuracy advantage over the cheaper baselines.

### 4. External transfer: IT Ticket Triage -> Zenodo

Trained only on IT Ticket Triage, scored on all 657 Zenodo tickets mapped to model classes:

| Mapped class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Access/Accounts | 0.462 | 0.230 | 0.307 | 187 |
| Email | 0.277 | 0.587 | **0.376** | 92 |
| Hardware | 0.043 | 0.051 | 0.047 | 99 |
| Other | 0.333 | 0.005 | 0.009 | 221 |
| Software | 0.312 | 0.172 | 0.222 | 58 |
| **Overall** | **0.286** | **0.209** | **0.192** | **657** |

- Accuracy **0.172**, macro F1 **0.192**, weighted F1 **0.170**; no tickets excluded.
- **Email transfers best** (F1 0.376; O365 queue accuracy 58.7%). `Fileservice` has 18.8% accuracy and `Active Directory` 34.7%, both mapped to `Access/Accounts`.
- **Hardware and Other fail** (F1 0.047 and 0.009): EOL has 0.0% accuracy, Computer-Services 12.2%, and Support general 0.5%. Most mapped tickets are predicted as `Security`, `Email`, or `Access/Accounts` instead.
- **Vocabulary gap:** 45.9% of Zenodo tokens are unseen; content-word OOV is 49.2%; 76.1% of tickets have >30% OOV (median 40.0%).
- **Outside mapping:** 33.3% of predictions fall in model classes not used by the mapping (`Network`, `Printer`, `Security`).
- **Mapping caveat:** the queue-to-class mapping is manual and not an exact 1:1 taxonomy. This is a distribution-shift estimate, not a production accuracy claim.

### 5. Robustness to noise

| Condition | Accuracy | Macro F1 | Accuracy drop | Predictions changed |
|---|---:|---:|---:|---:|
| Clean | 0.968 | 0.968 | 0.000 | 0.0% |
| 15% character typos | 0.903 | 0.907 | 0.064 | 8.7% |
| 20% word dropout | 0.911 | 0.910 | 0.057 | 7.9% |
| 40% word dropout | 0.822 | 0.814 | 0.146 | 16.8% |
| Truncate to first half | 0.975 | 0.975 | -0.007 | 2.7% |
| Shuffle word order | 0.965 | 0.965 | 0.002 | 0.5% |

- Dropping 40% of words is the worst condition; typos and 20% dropout cost roughly 0.06 accuracy.
- Cutting tickets to their first half slightly improved accuracy, likely because the subject and early body carry most routing cues while some later noise is removed.
- Shuffling word order barely changes results (0.5% of predictions change), confirming that the model behaves mostly like a keyword classifier.
- Confidence stays high (0.880-0.927) under every perturbation.

![Robustness](reports/figures/robustness.png)

### 6. Calibration and abstention

- **IT Ticket Triage test:** mean confidence 0.925 vs accuracy 0.968; ECE **0.048**. A 0.70 threshold keeps **93.8%** of tickets at **98.9%** accuracy; a 0.90 threshold keeps **81.9%** at **100.0%** accuracy.
- **Zenodo:** raw mean confidence 0.753 vs accuracy 0.172; ECE **0.581**. At threshold 0.70, coverage is **61.8%** and accuracy on accepted tickets is **20.0%**; at 0.90 it is **25.7%** coverage and **30.8%** accuracy.
- The model is severely overconfident on real tickets. A threshold tuned in-domain should not be trusted after a distribution shift.

![Calibration and abstention](reports/figures/abstention.png)

### 7. Attention examples

Attention pooling highlights tokens such as `charge` / `health` for a laptop battery ticket and `printer` / `print` for a printer ticket. A confident wrong prediction (true `Access/Accounts`, predicted `Printer`) attends to `mfa` / `prompt` / `never`. These are model diagnostics, not causal explanations. Full examples: `reports/attention_examples.md`.

## Demo

```powershell
.venv\Scripts\python.exe scripts\app.py
# open http://127.0.0.1:7860/
```

The Gradio demo has a **Model** dropdown to switch between the six trained models (`full`, `no_blocks`, `one_layer`, `mean_pooling`, `tfidf_logreg`, `tfidf_linearsvc`) and re-scores the current ticket when the selection changes. It shows the predicted class, top-3 probabilities, highlighted attention tokens, OOV rate, and an abstention banner when confidence is below the threshold (default 0.70). TF-IDF baselines show probabilities only; token attention is not available for them. It is a research demo, not a production router.

The six example tickets in the app are natural, grammatically correct tickets. The full model classifies all six correctly with confidence above 0.97.

Pass `--model` to choose the initial dropdown model (default `full`), or `--checkpoint` to override its saved artifact path.

## How to run

Requirements: Python >= 3.14, `uv`, and the data files under `dataset/` (gitignored).

```powershell
uv sync

# Download and convert the IT Ticket Triage dataset
.venv\Scripts\python.exe scripts\prepare_dataset.py

# For the external Zenodo evaluation, place X_test.csv and y_test.csv in dataset/

# Train the main model
.venv\Scripts\python.exe scripts\train_full_attention.py

# Or train any other proposed model
.venv\Scripts\python.exe scripts\train_no_blocks.py
.venv\Scripts\python.exe scripts\train_one_layer.py
.venv\Scripts\python.exe scripts\train_mean_pooling.py
.venv\Scripts\python.exe scripts\train_tfidf_logreg.py
.venv\Scripts\python.exe scripts\train_tfidf_linearsvc.py

# External Zenodo evaluation
.venv\Scripts\python.exe scripts\evaluate.py

# Run/reuse all model scripts + comparison tables/figures
.venv\Scripts\python.exe scripts\ablation.py
.venv\Scripts\python.exe scripts\compare_models.py

# Other analyses
.venv\Scripts\python.exe scripts\robustness.py
.venv\Scripts\python.exe scripts\abstention.py
.venv\Scripts\python.exe scripts\attention_examples.py
.venv\Scripts\python.exe scripts\app.py
```

`scripts/ablation.py --force-retrain` retrains all six models. Use `--device cpu` if CUDA is unavailable. Run any script with `--help` for options.

## Project structure

```text
Ticket_model/
|-- scripts/
|   |-- prepare_dataset.py
|   |-- train.py
|   |-- train_full_attention.py
|   |-- train_no_blocks.py
|   |-- train_one_layer.py
|   |-- train_mean_pooling.py
|   |-- train_tfidf_logreg.py
|   |-- train_tfidf_linearsvc.py
|   |-- model_utils.py
|   |-- compare_models.py
|   |-- ablation.py
|   |-- evaluate.py
|   |-- robustness.py
|   |-- abstention.py
|   |-- attention_examples.py
|   |-- app.py
|   `-- eda.ipynb
|-- reports/
|   |-- *.md / *.csv
|   |-- model_results/
|   `-- figures/
|-- models/          # gitignored checkpoints and fitted baselines
|-- dataset/         # gitignored raw CSVs
|-- README.md
|-- MODEL_CARD.md
|-- pyproject.toml
`-- uv.lock
```

## Limitations

- **Synthetic and templated:** the 3,996 training tickets come from 205 templates (all `source=template`). Splits are template-disjoint, but the language is cleaner and more repetitive than real customer traffic.
- **Small test set:** 404 test tickets and a single seed. One ticket is about 0.25 percentage points of accuracy, so small differences between models are noise.
- **Not production-ready:** no real helpdesk labels, no time-based split, and no monitoring.
- **Taxonomy and domain mismatch:** Zenodo's 7 queues are manually mapped to the model's 8 classes; external accuracy is 0.172 and macro F1 0.192, with 33.3% of predictions outside the mapped classes.
- **Overconfident under shift:** external ECE is 0.581, so in-domain confidence thresholds do not transfer.
- **Keyword-like behavior:** shuffling tokens barely changes predictions, and TF-IDF + LinearSVC matches or slightly beats the attention model.
- **Truncation:** max sequence length is 256 tokens; the longest ticket in this dataset is 96 tokens, so truncation is not a practical limitation here.

## Reports

- `reports/model_comparison.md` - all proposed models, per-metric and confusion figures
- `reports/ablation.md` - ablations and baselines
- `reports/zenodo_transfer.md` - external transfer, mapping, OOV stats
- `reports/robustness.md` - noise stress test
- `reports/abstention.md` - calibration and abstention
- `reports/attention_examples.md` - attended tokens
- `MODEL_CARD.md` - intended use, metrics, limitations
