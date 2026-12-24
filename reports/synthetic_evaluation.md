# Synthetic test evaluation: IT Ticket Triage models on AI-generated tickets

- Test data: `dataset/synthetic.csv`
- **Data disclosure:** `dataset/synthetic.csv` contains AI-generated synthetic tickets: the synthetic test data was generated using AI and was not used for training, validation, or model selection. It is not real helpdesk traffic.
- Models evaluated: `full`, `no_blocks`, `one_layer`, `mean_pooling`, `tfidf_logreg`, `tfidf_linearsvc`
- Device: `cuda`
- Full model checkpoint training metrics: epoch 7, val accuracy 0.933, val macro F1 0.932
- In-domain IT Ticket Triage test: accuracy 0.968, macro F1 0.968

## Dataset coverage

- Synthetic test rows: **600**
- Classes: **8** (all labels map directly to the model taxonomy)
- Rows per class: Access/Accounts 75, Email 75, Hardware 75, Network 75, Other 75, Printer 75, Security 75, Software 75
- Excluded from scoring: **0**

## Vocabulary coverage (full attention checkpoint)

- Tokens in synthetic test set: 31,578
- Token coverage by checkpoint vocabulary: **81.9%** (OOV 18.1%)
- Content-word coverage: **61.4%** (OOV 38.6%)
- Per-ticket OOV: median 17.7%, p90 25.0%
- Tickets with >30% OOV: **1.7%**

## Model results on the AI-generated synthetic test set

| Model | Accuracy | Macro precision | Macro recall | Macro F1 | Weighted F1 | Mean confidence | In-domain test macro F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full attention (2 blocks) | 0.512 | 0.581 | 0.512 | 0.510 | 0.510 | 0.760 | 0.968 |
| No attention blocks (0) | 0.458 | 0.478 | 0.458 | 0.447 | 0.447 | 0.639 | 0.836 |
| One attention block (1) | 0.533 | 0.598 | 0.533 | 0.530 | 0.530 | 0.772 | 0.903 |
| Mean pooling (2 blocks) | 0.440 | 0.599 | 0.440 | 0.444 | 0.444 | 0.758 | 0.880 |
| TF-IDF + LogisticRegression | 0.520 | 0.698 | 0.520 | 0.510 | 0.510 | 0.284 | 0.884 |
| TF-IDF + LinearSVC | 0.610 | 0.656 | 0.610 | 0.611 | 0.611 | 0.204 | 0.975 |

For `tfidf_linearsvc`, confidence is a softmax over decision-function margins and is not a calibrated probability; for `tfidf_logreg` it is `predict_proba`.

### Detailed per-class results (Full attention (2 blocks))

```
                 precision    recall  f1-score   support

Access/Accounts      0.547     0.693     0.612        75
          Email      0.725     0.387     0.504        75
       Hardware      0.391     0.813     0.528        75
        Network      0.967     0.387     0.552        75
          Other      0.415     0.360     0.386        75
        Printer      0.636     0.467     0.538        75
       Security      0.416     0.560     0.477        75
       Software      0.552     0.427     0.481        75

       accuracy                          0.512       600
      macro avg      0.581     0.512     0.510       600
   weighted avg      0.581     0.512     0.510       600
```

### Confusion matrix (Full attention (2 blocks); rows = true class, columns = predicted class)

```
                         Access/Accou        Email     Hardware      Network        Other      Printer     Security     Software
Access/Accounts                    52            1            8            0            6            1            6            1
Email                               7           29            8            1            7            3           13            7
Hardware                            2            0           61            0            3            1            7            1
Network                             6            1           11           29           10            5           11            2
Other                               7            4           21            0           27            2           11            3
Printer                             1            0           19            0            5           35            5           10
Security                           10            0           16            0            4            1           42            2
Software                           10            5           12            0            3            7            6           32
```

## Key findings

- Full attention model on the synthetic test set: accuracy **51.2%**, macro F1 **0.510** (in-domain IT Ticket Triage test macro F1: 0.968).
- Best model on the synthetic test set: **TF-IDF + LinearSVC** (accuracy 61.0%, macro F1 0.611); weakest: **Mean pooling (2 blocks)** (accuracy 44.0%, macro F1 0.444).
- Full attention strongest class: **Access/Accounts** (F1 0.612); weakest: **Other** (F1 0.386).
- Token coverage by the full model vocabulary: **81.9%** (OOV 18.1%); 1.7% of synthetic tickets have >30% OOV.
- This synthetic test set was generated using AI and is balanced across the 8 classes; it measures generalization to AI-generated wording, not accuracy on real helpdesk tickets.

## Qualitative examples (Full attention (2 blocks); 8 sampled)

| True class | Predicted | Confidence | Text |
|---|---|---:|---|
| Access/Accounts | Hardware | 0.59 | Hi support, I need some help. My surname changed after marriage and my username and display name still show the old one. Payroll and the directory need to match |
| Email | Email | 0.66 | I cannot book the meeting room calendar and my request is always declined. The room shows as free. It was fine at the end of last week. It is not critical, but  |
| Hardware | Hardware | 0.96 | Good morning, The desktop beeps three times at startup and shows nothing on screen. Nothing changed before this happened. I first noticed this today. I noted do |
| Network | Network | 0.75 | The VPN drops after about ten minutes when I work from home. I have to reconnect repeatedly. I have restarted and the situation is the same. We have a client de |
| Other | Other | 0.74 | Who should I talk to about sponsoring a certification exam? I am not sure if IT or HR handles it. It started about an hour ago. A colleague tried to help withou |
| Printer | Software | 0.87 | Dear Service Desk, The copier asks for a department code that our team was never given. We cannot make copies. It was fine at the end of last week. A colleague  |
| Security | Hardware | 0.95 | Dear Service Desk, A supplier emailed new bank details and the sender domain has one letter different. Finance has not paid yet. This has happened on and off fo |
| Software | Access/Accounts | 0.52 | Hi support, I need some help. The ERP client freezes when I export a large report. I have to end it from the task manager. I noted down what I saw and can share |
