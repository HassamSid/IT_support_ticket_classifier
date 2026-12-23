# Data audit: why `customer_support_tickets.csv` was excluded

- Rows with a `Ticket Type` label: **8,469**
- Classes (5): Billing inquiry, Cancellation request, Product inquiry, Refund request, Technical issue
- Most frequent class share: 20.7%; uniform chance: 20.0%
- Text: `Ticket Subject` + `Ticket Description`

| Model | Train accuracy | Test accuracy | Test macro F1 |
|---|---:|---:|---:|
| TF-IDF + LogisticRegression | 70.1% | **19.2%** | 0.191 |
| Attention classifier | 65.3% | **19.4%** | 0.188 |

## Interpretation

- Both models fit the training labels but score at chance on held-out text (19.2% / 19.4% vs 20.0% chance).
- This is the signature of labels that are random or independent of the text.
- **Decision:** excluded from all training and evaluation; documented only as a negative result.

## Reproduce

```powershell
.venv\Scripts\python.exe scripts\data_audit.py
```
