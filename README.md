# IT Ticket Routing with an Attention Classifier

A PyTorch ticket classifier for IT support tickets, evaluated in-domain, on real external tickets, under input noise, and with calibration / abstention checks.

**How many classes?** The main model predicts **8 classes**:

`Access`, `Administrative rights`, `HR Support`, `Hardware`, `Internal Project`, `Miscellaneous`, `Purchase`, `Storage`.

For external Zenodo evaluation, each of the 7 Zenodo queues is mapped directly to one of the model's 8 classes. All 657 external tickets are scored with the model's raw argmax; no tickets are excluded.

## Results at a glance

| Evaluation | Data | Result |
|---|---|---|
| In-domain accuracy | Kaggle test, 7,176 tickets, 8 classes | **0.861** |
| In-domain macro F1 | Kaggle test | **0.862** |
| Best baseline | TF-IDF + LinearSVC | 0.858 accuracy / 0.858 macro F1 |
| External transfer accuracy | Zenodo, all 657 tickets mapped to model classes | **0.476** |
| External transfer macro F1 | Zenodo, 5 mapped target classes | **0.338** |
| Vocabulary coverage on Zenodo | 22,009 tokens | 74.0% (26.0% OOV) |
| Worst robustness case | 40% word dropout | accuracy drops 0.077 (0.861 -> 0.784) |
| Calibration, in-domain | ECE (15 bins) | 0.041 |
| Calibration, external | ECE (15 bins) | 0.361 |
| Abstention at threshold 0.70, in-domain | coverage 89.9% | accuracy on accepted 0.902 |
| Abstention at threshold 0.70, external | coverage 78.5% | accuracy on accepted 0.543 |

Main takeaway: the model works reasonably in-domain, but transfer to real helpdesk tickets is weak, especially for hardware, software, and EOL queues. The neural attention model is also not much more accurate than a simple TF-IDF baseline; its main advantage is inspectability.

## Datasets

| Dataset | Source | Size | Use |
|---|---|---|---|
| IT Service Ticket Classification | [Kaggle](https://www.kaggle.com/datasets/adisongoh/it-service-ticket-classification-dataset) | 47,837 tickets, 8 classes | Train / validation / test |
| Classification of IT Support Tickets | [Zenodo](https://zenodo.org/records/7648117) ([DOI](https://doi.org/10.5281/zenodo.7648117)) | 2,229 tickets total; 657-ticket test split, 7 queues | External test only, never trained on |

- **Download files:** place `all_tickets_processed_improved_v3.csv` from Kaggle in `dataset/`; place `X_test.csv` and `y_test.csv` from Zenodo in `dataset/`. The `dataset/` folder is gitignored.
- **Kaggle split:** stratified 70 / 15 / 15, seed 42 -> 33,485 train / 7,176 validation / 7,176 test.
- **Kaggle text caveat:** the `Document` column looks preprocessed/anonymized and garbled, not like raw customer text.
- **Zenodo mapping:** `Active Directory` -> `Access`; `Computer-Services` and `EOL` -> `Hardware`; `Fileservice` -> `Storage`; `Software` -> `Administrative rights`; `O365` and `Support general` -> `Miscellaneous`. All 657 tickets are scored.

## Model

`TicketAttentionClassifier` in `scripts/train.py`:

```text
tokens -> token embedding + positional embedding
       -> 2 x attention block (multi-head self-attention + feed-forward)
       -> LayerNorm
       -> attention pooling (returns token weights)
       -> linear classification head
```

- **Parameters:** 1,423,496; vocabulary 8,655 tokens; max length 256 tokens.
- Attention pooling weights are used for the attention examples and Gradio highlighting.
- `--num-layers` and `--pooling mean` support the ablation variants.

## Training setup

| Setting | Value |
|---|---|
| Split | Stratified 70 / 15 / 15, seed 42 |
| Optimizer | AdamW, lr 1e-3, weight decay 1e-4 |
| Schedule | Cosine annealing over 20 epochs |
| Batch size | 64 |
| Regularization | Dropout 0.2, label smoothing 0.05, grad clip 1.0 |
| Early stopping | Patience 5 on validation macro F1 |
| Main checkpoint | Best epoch 4; stopped after epoch 9 |

## Results

### 1. In-domain Kaggle test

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

`Administrative rights` is the weakest class by recall (0.758). Most errors confuse Hardware with HR Support or Miscellaneous.

### 2. Proposed model comparison

All models use the same split; each has its own training script under `scripts/`.

| Model | Test accuracy | Test macro F1 | Script |
|---|---:|---:|---|
| Full attention (2 blocks) | 0.861 | 0.862 | `train_full_attention.py` |
| No attention blocks | 0.858 | 0.859 | `train_no_blocks.py` |
| One attention block | 0.864 | 0.866 | `train_one_layer.py` |
| Mean pooling (2 blocks) | 0.861 | 0.860 | `train_mean_pooling.py` |
| TF-IDF + LogisticRegression | 0.850 | 0.841 | `train_tfidf_logreg.py` |
| TF-IDF + LinearSVC | 0.858 | 0.858 | `train_tfidf_linearsvc.py` |

- All neural variants are within 0.007 macro F1 of each other, which is within single-seed noise.
- TF-IDF + LinearSVC is only 0.004 macro F1 behind the full attention model.
- Comparison figures: `reports/figures/comparison_metrics.png`, `reports/figures/confusion_matrices_comparison.png`, and one confusion matrix per model `reports/figures/confusion_<model>.png`.

![Model metric comparison](reports/figures/comparison_metrics.png)

![Confusion matrix comparison](reports/figures/confusion_matrices_comparison.png)

### 3. Prediction resources and trade-offs

All predictions run locally; no model calls an external API. File sizes are the current saved artifacts, which contain everything needed at inference (neural: weights + vocabulary/config; TF-IDF: fitted vectorizer + classifier). The main checkpoint is `models/kaggle_topic_attention.pt`; the other models use `models/ablations/no_blocks.pt`, `one_layer.pt`, `mean_pooling.pt`, `tfidf_logreg.joblib`, and `tfidf_linearsvc.joblib`.

| Model | Prediction path for one ticket | Input / learned state | Compute and output | Model file |
|---|---|---|---|---|
| Full attention (2 blocks) | lowercase tokens -> embeddings -> 2 self-attention blocks -> attention pooling -> linear head | 8,655-token vocabulary; 256-token cap; 1.42M parameters | PyTorch CPU/GPU; 2 quadratic self-attention blocks (~O(L^2)); returns token attention weights | 5.9 MB `.pt` |
| No attention blocks | embeddings -> attention pooling -> linear head | 8,655-token vocabulary; 256-token cap; 1.16M parameters | PyTorch CPU/GPU; no self-attention blocks (~O(L)); returns pooling weights | 4.8 MB `.pt` |
| One attention block | embeddings -> 1 self-attention block -> attention pooling -> linear head | 8,655-token vocabulary; 256-token cap; 1.29M parameters | PyTorch CPU/GPU; 1 quadratic self-attention block; returns token attention weights | 5.3 MB `.pt` |
| Mean pooling (2 blocks) | embeddings -> 2 self-attention blocks -> masked mean -> linear head | 8,655-token vocabulary; 256-token cap; 1.41M parameters | PyTorch CPU/GPU; 2 quadratic self-attention blocks; uniform pooling weights, no learned token highlighting | 5.8 MB `.pt` |
| TF-IDF + LogisticRegression | ticket -> sparse 1-2 gram TF-IDF vector -> 8 linear class scores | 100,000 features; 8 x 100,000 coefficients | scikit-learn on CPU; sparse vector-matrix multiply; no hard token cap; no attention weights | 10.6 MB `.joblib` |
| TF-IDF + LinearSVC | ticket -> sparse 1-2 gram TF-IDF vector -> 8 margin scores -> argmax | 100,000 features; 8 x 100,000 coefficients | scikit-learn on CPU; sparse vector-matrix multiply; no probabilities or attention weights | 10.6 MB `.joblib` |

- **Neural variants:** reducing from 2 to 1 attention block saves ~0.13M parameters and ~0.5 MB, and the 1-block model is nominally best (0.866 macro F1). Removing all attention blocks saves ~0.26M parameters and ~1.1 MB with only 0.003 lower macro F1 (0.859). Mean pooling saves ~17k parameters and ~0.07 MB but gives up learned token highlighting (0.860). All differences are within single-seed noise.
- **TF-IDF vs attention:** each TF-IDF artifact (10.6 MB) is about 1.8x the full attention checkpoint because it stores the 100,000-feature vectorizer plus 800,000 coefficients. LinearSVC reaches 0.858 macro F1, only 0.004 behind full attention (0.862), using scikit-learn on CPU without PyTorch or a GPU. LogisticRegression uses the same feature count and file size but scores 0.841, 0.017 below LinearSVC.
- **Overall trade-off:** the full attention model is the main checkpoint for its token-level weights and inspectability, not for a clear accuracy advantage over the cheaper variants.

### 4. External transfer: Kaggle -> Zenodo

Trained only on Kaggle, scored on all 657 Zenodo tickets mapped to model classes:

| Mapped class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Miscellaneous | 0.496 | 0.617 | 0.550 | 313 |
| Storage | 0.913 | 0.688 | **0.785** | 138 |
| Hardware | 0.061 | 0.020 | 0.030 | 99 |
| Administrative rights | 0.083 | 0.034 | 0.049 | 58 |
| Access | 0.206 | 0.429 | 0.278 | 49 |
| **Overall** | **0.352** | **0.358** | **0.338** | **657** |

- Accuracy **0.476**, macro F1 **0.338**, weighted F1 **0.456**; no tickets excluded.
- **Storage transfers best** (F1 0.785): file-share wording survives the vocabulary gap; Fileservice queue accuracy is 68.8%.
- **Hardware and Administrative rights fail** (F1 0.030 and 0.049): EOL 0.0%, Software 3.4%, and Computer-Services 4.9% queue accuracy, mostly predicted as Miscellaneous.
- **Vocabulary gap:** 26.0% of Zenodo tokens are unseen; content-word OOV is 28.7%; 25.9% of tickets have >30% OOV.
- **Mapping caveat:** the queue-to-class mapping is manual and not an exact 1:1 taxonomy. This is a distribution-shift estimate, not a production accuracy claim.

### 5. Robustness to noise

| Condition | Accuracy | Macro F1 | Accuracy drop | Predictions changed |
|---|---:|---:|---:|---:|
| Clean | 0.861 | 0.862 | 0.000 | 0.0% |
| 15% character typos | 0.829 | 0.830 | 0.032 | 8.1% |
| 20% word dropout | 0.829 | 0.827 | 0.032 | 8.1% |
| 40% word dropout | 0.784 | 0.782 | 0.077 | 15.7% |
| Truncate to first half | 0.796 | 0.796 | 0.065 | 16.1% |
| Shuffle word order | 0.860 | 0.859 | 0.001 | 2.2% |

- Removing words or cutting off the second half of a ticket hurts most.
- Shuffling word order barely changes results: the model behaves mostly like a keyword classifier.
- Confidence stays high (~0.89-0.90) under every perturbation.

![Robustness](reports/figures/robustness.png)

### 6. Calibration and abstention

- **Kaggle test:** mean confidence 0.902 vs accuracy 0.861; ECE **0.041**. A 0.70 threshold keeps **89.9%** of tickets at **0.902** accuracy; a 0.90 threshold keeps **74.1%** at **0.947** accuracy.
- **Zenodo:** raw mean confidence 0.838 vs accuracy 0.476; ECE **0.361**. At threshold 0.70, coverage is **78.5%** and accuracy on accepted tickets is **54.3%**.
- The model is overconfident on real tickets. A threshold tuned on Kaggle should not be trusted after a distribution shift.

![Calibration and abstention](reports/figures/abstention.png)

### 7. Attention examples

Attention pooling highlights tokens such as `certificates` for Hardware, `mailbox` / `location` for Storage, and `server` / `access` for a confident wrong prediction. These are model diagnostics, not causal explanations. Full examples: `reports/attention_examples.md`.

## Demo

```powershell
.venv\Scripts\python.exe scripts\app.py
# open http://127.0.0.1:7860/
```

The Gradio demo has a **Model** dropdown to switch between the six trained models (`full`, `no_blocks`, `one_layer`, `mean_pooling`, `tfidf_logreg`, `tfidf_linearsvc`) and re-scores the current ticket when the selection changes. It shows the predicted class, top-3 probabilities, highlighted attention tokens, OOV rate, and an abstention banner when confidence is below the threshold (default 0.70). TF-IDF baselines show probabilities only; token attention is not available for them. It is a research demo, not a production router.

Pass `--model` to choose the initial dropdown model (default `full`), or `--checkpoint` to override its saved artifact path.

## How to run

Requirements: Python >= 3.14, `uv`, and the CSV files under `dataset/` (gitignored).

```powershell
uv sync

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
├── scripts/
│   ├── train.py
│   ├── train_full_attention.py
│   ├── train_no_blocks.py
│   ├── train_one_layer.py
│   ├── train_mean_pooling.py
│   ├── train_tfidf_logreg.py
│   ├── train_tfidf_linearsvc.py
│   ├── model_utils.py
│   ├── compare_models.py
│   ├── ablation.py
│   ├── evaluate.py
│   ├── robustness.py
│   ├── abstention.py
│   ├── attention_examples.py
│   ├── app.py
│   └── eda.ipynb
├── reports/
│   ├── *.md / *.csv
│   ├── model_results/
│   └── figures/
├── models/          # gitignored checkpoints and fitted baselines
├── dataset/         # gitignored raw CSVs
├── README.md
├── MODEL_CARD.md
├── pyproject.toml
└── uv.lock
```

## Limitations

- **Not production-ready:** no real helpdesk labels, no time-based split, no monitoring.
- **Text artifact:** Kaggle text is preprocessed and garbled, so the demo does not reflect natural customer writing.
- **Taxonomy mismatch:** Zenodo's 7 queues are manually mapped to the model's 8 classes; external transfer is weak (accuracy 0.476).
- **Overconfident under shift:** external ECE is 0.361, so confidence thresholds do not transfer.
- **Single seed:** ablation differences below ~0.01 macro F1 are noise.
- **Truncation:** 1.3% of Kaggle tickets exceed 256 tokens.

## Reports

- `reports/model_comparison.md` - all proposed models, per-metric and confusion figures
- `reports/ablation.md` - ablations and baselines
- `reports/zenodo_transfer.md` - external transfer, mapping, OOV stats
- `reports/robustness.md` - noise stress test
- `reports/abstention.md` - calibration and abstention
- `reports/attention_examples.md` - attended tokens
- `MODEL_CARD.md` - intended use, metrics, limitations
