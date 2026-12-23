# Data audit: why `customer_support_tickets.csv` was excluded

- Dataset: `E:\D Backup\VS\Ticket_model\dataset\customer_support_tickets.csv`
- Rows with a `Ticket Type` label: **8,469**
- Classes (5): ['Billing inquiry', 'Cancellation request', 'Product inquiry', 'Refund request', 'Technical issue']
- Majority-class share (accuracy of always predicting one class): **20.7%**
- Uniform chance level: **20.0%**
- Text columns: Ticket Subject + Ticket Description
- Words per ticket: mean 48.5, median 51, p95 59
- Duplicate text share: 1.7%

## Class distribution

| Class | Rows | Share |
|---|---:|---:|
| Billing inquiry | 1,634 | 19.3% |
| Cancellation request | 1,695 | 20.0% |
| Product inquiry | 1,641 | 19.4% |
| Refund request | 1,752 | 20.7% |
| Technical issue | 1,747 | 20.6% |

## TF-IDF + Logistic Regression (70 / 15 / 15 split, seed 42)

- TF-IDF features: 13,120
- Train accuracy: **70.1%**
- Test accuracy: **19.2%** (chance 20.0%, majority 20.7%)
- Test macro F1: **0.191**

## Attention classifier (`scripts/train.py`, same split)

- Best epoch: 5
- Validation accuracy: **20.5%** (macro F1 0.202)
- Test accuracy: **19.4%** (macro F1 0.188)
- Last-epoch train accuracy: **65.3%**
- Checkpoint: `E:\D Backup\VS\Ticket_model\models\ablations\customer_support_attention.pt`

## Interpretation

- The TF-IDF classifier fits the training labels well (70.1%) but scores at chance on held-out text (19.2% vs 20.0% chance).
- The attention model shows the same pattern: 19.4% test accuracy, indistinguishable from predicting at random, while its training accuracy is far higher.
- This is the signature of labels that are statistically independent of the text
  (or synthetically randomized). No model can learn a generalizable mapping from
  these inputs to these labels.
- Decision: **excluded from all training and evaluation** for the main project.
  It is documented here as a data-audit negative result.

## Reproduction

```powershell
.venv\Scripts\python.exe scripts\data_audit.py
```

