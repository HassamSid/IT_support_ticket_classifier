# Attention-weight examples

Token weights come from attention pooling over the final token states (they sum to 1 over real tokens). They are a diagnostic view, not a causal explanation.

- Checkpoint: `models/kaggle_topic_attention.pt`
- Data: Kaggle test split, seed 42

| Case | True -> Predicted | Confidence | Top attended tokens |
|---|---|---:|---|
| Correct | Hardware -> Hardware | 0.979 | `certificates` 0.102, `assign` 0.093, `by` 0.087, `sonar` 0.056, `integration` 0.054 |
| Correct | Storage -> Storage | 0.983 | `mailbox` 0.079, `location` 0.076, `head` 0.071, `created` 0.062, `november` 0.061 |
| Confident error | HR Support -> Hardware | 0.977 | `train` 0.050, `access` 0.046, `server` 0.039, `via` 0.038 |

- Correct predictions attend to class-related keywords (`certificates`, `mailbox`).
- The error example is a garbled ticket where `server` / `access` / `train` push the model to Hardware.
- Repeated tokens receive separate weights, so the same word can appear multiple times in the token list.

## Reproduce

```powershell
.venv\Scripts\python.exe scripts\attention_examples.py
```
