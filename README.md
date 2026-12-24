# IT Ticket Routing with an Attention Classifier

A PyTorch ticket classifier for IT support tickets, evaluated in-domain, on an AI-generated synthetic test set, under input noise, and with calibration / abstention checks.

**How many classes?** The main model predicts **8 classes** from the IT Ticket Triage dataset:

`Access/Accounts`, `Email`, `Hardware`, `Network`, `Other`, `Printer`, `Security`, `Software`.

For synthetic testing we use `dataset/synthetic.csv`, an independent 600-ticket test set (75 per class) of **AI-generated synthetic tickets**. The synthetic data was generated using AI. Its labels use the same 8 classes, so all 600 tickets are scored with each model's raw argmax; no tickets are excluded.

## Results at a glance

| Evaluation | Data | Result |
|---|---|---|
| In-domain accuracy | IT Ticket Triage test, 404 tickets, 8 classes | **0.968** |
| In-domain macro F1 | IT Ticket Triage test | **0.968** |
| Best baseline (in-domain) | TF-IDF + LinearSVC | 0.973 accuracy / 0.975 macro F1 |
| Synthetic test accuracy, full model | AI-generated `synthetic.csv`, 600 tickets, 8 classes | **0.512** |
| Synthetic test macro F1, full model | AI-generated `synthetic.csv` | **0.510** |
| Best model on synthetic test | TF-IDF + LinearSVC | 0.610 accuracy / 0.611 macro F1 |
| Vocabulary coverage on synthetic test | 31,578 tokens | 81.9% (18.1% OOV) |
| Worst robustness case | 40% word dropout | accuracy drops 0.146 (0.968 -> 0.822) |
| Calibration, in-domain | ECE (15 bins) | 0.048 |
| Calibration, synthetic test | ECE (15 bins) | 0.248 |
| Abstention at threshold 0.70, in-domain | coverage 93.8% | accuracy on accepted 98.9% |
| Abstention at threshold 0.70, synthetic test | coverage 65.3% | accuracy on accepted 63.5% |

Main takeaway: natural-language training text gives strong in-domain performance, but the training set is small, synthetic, and templated. On the independent AI-generated synthetic test set (`synthetic.csv`) accuracy drops to 0.512 (macro F1 0.510) for the full attention model because the wording shifts (18.1% of tokens are unseen, 38.6% of content words), and confidence is overconfident there (ECE 0.248). The neural attention model is also not clearly more accurate than a simple TF-IDF baseline; its main advantage is inspectability.

## Datasets

| Dataset | Source | Size | Use |
|---|---|---|---|
| IT Ticket Triage | [Hugging Face](https://huggingface.co/datasets/shreyabatra6/it-ticket-triage) (Apache-2.0) | 3,996 tickets, 8 classes, 205 templates | Train / validation / test |
| AI-generated synthetic test set | Generated using AI (`dataset/synthetic.csv`) | 600 tickets, 8 classes (75 per class) | Held-out test only, never trained on |

- **Training data:** `dataset/it_ticket_triage.csv`, generated with `python scripts/prepare_dataset.py`. It has columns `id,subject,body,category,priority,source,template_id,split`.
- **Input and target:** the model reads `subject` + `body` and predicts `category`.
- **Official splits:** the dataset's own template-disjoint splits are preserved: 3,218 train / 374 validation / 404 test. Template IDs do not overlap across any pair of splits (165 train, 20 validation, 20 test).
- **Text caveat:** the training tickets are synthetic but grammatically natural English. Because all rows come from 205 templates, the dataset is cleaner and more repetitive than real helpdesk traffic.
- **Synthetic test data (`synthetic.csv`):** `dataset/synthetic.csv` has columns `description,category` and **the synthetic data was generated using AI**. It was not used for training, validation, or model selection. All 600 tickets are balanced across the same 8 classes and scored directly on the model taxonomy, with no label mapping and no excluded tickets.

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

### 4. Synthetic test: IT Ticket Triage models on AI-generated tickets

`dataset/synthetic.csv` is an independent test set of **600 AI-generated synthetic tickets** (generated using AI; 75 per class across the same 8 classes). It was never used for training, validation, or model selection. Every model scores all 600 tickets with its raw argmax; no tickets are excluded.

| Model | Synthetic accuracy | Synthetic macro F1 | Mean confidence | In-domain macro F1 |
|---|---:|---:|---:|---:|
| Full attention (2 blocks) | 0.512 | 0.510 | 0.760 | 0.968 |
| No attention blocks | 0.458 | 0.447 | 0.639 | 0.836 |
| One attention block | 0.533 | 0.530 | 0.772 | 0.903 |
| Mean pooling (2 blocks) | 0.440 | 0.444 | 0.758 | 0.880 |
| TF-IDF + LogisticRegression | 0.520 | 0.510 | 0.284 | 0.884 |
| TF-IDF + LinearSVC | 0.610 | 0.611 | 0.204 | 0.975 |

Mean confidence for `tfidf_linearsvc` is a softmax over decision-function margins, not a calibrated probability; for `tfidf_logreg` it is `predict_proba`.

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

- Accuracy **0.512**, macro F1 **0.510**, weighted F1 **0.510**; no tickets excluded.
- **TF-IDF + LinearSVC is the best model on the synthetic set** (accuracy 0.610, macro F1 0.611); the full attention model is the strongest neural variant (0.510 macro F1).
- Full attention strongest class: `Access/Accounts` (F1 0.612); weakest: `Other` (F1 0.386). `Hardware` has high recall (0.813) but low precision (0.391); `Network` has high precision (0.967) but low recall (0.387).
- **Vocabulary gap:** 18.1% of tokens are unseen (token coverage 81.9%); content-word OOV is 38.6%; median per-ticket OOV is 17.7%, and 1.7% of tickets have >30% OOV.
- **Data caveat:** `synthetic.csv` was generated using AI. Scores on it measure generalization to AI-generated wording under the same 8-class taxonomy, not accuracy on real helpdesk tickets.
- Full report: `reports/synthetic_evaluation.md`; per-ticket predictions: `reports/synthetic_predictions.csv`.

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
- **AI-generated synthetic test (`synthetic.csv`):** raw mean confidence 0.760 vs accuracy 0.512; ECE **0.248** (+0.248 overconfidence gap). At threshold 0.70, coverage is **65.3%** and accuracy on accepted tickets is **63.5%**; at 0.90 it is **35.8%** coverage and **76.7%** accuracy.
- The model is overconfident on the AI-generated synthetic test set. A threshold tuned in-domain should not be trusted on shifted text.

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

Requirements: Python >= 3.14, `uv`, and the data files under `dataset/`: `it_ticket_triage.csv` for training and `synthetic.csv` for testing.

```powershell
uv sync

# Download and convert the IT Ticket Triage dataset
.venv\Scripts\python.exe scripts\prepare_dataset.py

# Synthetic test data (AI-generated) is expected at dataset/synthetic.csv

# Train the main model
.venv\Scripts\python.exe scripts\train_full_attention.py

# Or train any other proposed model
.venv\Scripts\python.exe scripts\train_no_blocks.py
.venv\Scripts\python.exe scripts\train_one_layer.py
.venv\Scripts\python.exe scripts\train_mean_pooling.py
.venv\Scripts\python.exe scripts\train_tfidf_logreg.py
.venv\Scripts\python.exe scripts\train_tfidf_linearsvc.py

# Synthetic test evaluation (AI-generated test set)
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

- **Synthetic and templated training data:** the 3,996 training tickets come from 205 templates (all `source=template`). Splits are template-disjoint, but the language is cleaner and more repetitive than real customer traffic.
- **AI-generated synthetic test data:** `dataset/synthetic.csv` was generated using AI and is balanced across the same 8 classes. It is not real helpdesk traffic; synthetic-test scores measure wording shift, not a production accuracy claim.
- **Small test sets and single seed:** 404 in-domain test tickets and 600 synthetic test tickets, with a single training seed. One in-domain ticket is about 0.25 percentage points of accuracy, so small differences between models are noise.
- **Not production-ready:** no real helpdesk labels, no time-based split, and no monitoring.
- **Generalization gap:** the full attention model drops from 0.968 accuracy / 0.968 macro F1 in-domain to 0.512 accuracy / 0.510 macro F1 on the AI-generated synthetic test set; the best model there is TF-IDF + LinearSVC at 0.610 accuracy / 0.611 macro F1. 18.1% of tokens (38.6% of content words) are unseen by the model.
- **Overconfident under shift:** synthetic-test ECE is 0.248 (mean confidence 0.760 vs accuracy 0.512), so in-domain confidence thresholds do not transfer.
- **Keyword-like behavior:** shuffling tokens barely changes predictions, and TF-IDF + LinearSVC matches or slightly beats the attention model.
- **Truncation:** max sequence length is 256 tokens; the longest training ticket is 96 tokens, so truncation is not a practical limitation here.

## Reports

- `reports/model_comparison.md` - all proposed models, per-metric and confusion figures
- `reports/ablation.md` - ablations and baselines
- `reports/synthetic_evaluation.md` - AI-generated synthetic test results, per-class metrics, OOV stats, disclosure
- `reports/robustness.md` - noise stress test
- `reports/abstention.md` - calibration and abstention
- `reports/attention_examples.md` - attended tokens
- `MODEL_CARD.md` - intended use, metrics, limitations

## License

This repository is free to use, copy, modify, and distribute for any purpose, including commercial use, provided that you cite this repository in any public use, publication, or derivative work.

**Citation:**

> Hassam. *IT Ticket Routing with an Attention Classifier*. GitHub repository, https://github.com/HassamSid/IT_support_ticket_classifier.

If you reuse substantial portions of the code or trained models, please retain this notice and link back to the repository. The IT Ticket Triage dataset remains subject to its own Apache-2.0 license.
