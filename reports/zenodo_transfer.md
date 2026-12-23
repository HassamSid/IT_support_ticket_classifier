# External evaluation: Kaggle-trained model on real Zenodo tickets

- Checkpoint: `models/kaggle_topic_attention.pt`
- Zenodo test split: `dataset/X_test.csv` / `y_test.csv`
- Device: `cuda`
- Checkpoint training metrics: epoch 4, val accuracy 0.859, val macro F1 0.861
- In-domain Kaggle test: accuracy 0.861, macro F1 0.862
- Checkpoint classes: ['Access', 'Administrative rights', 'HR Support', 'Hardware', 'Internal Project', 'Miscellaneous', 'Purchase', 'Storage']

## Dataset coverage

- Zenodo test rows: **657**
- Mapped to one of the model's 8 classes: **657** (100.0%)
- Excluded from scoring: **0**

## Label mapping

| Zenodo queue | Tickets | Mapped Kaggle class |
|---|---:|---|
| Support general | 221 | Miscellaneous |
| Fileservice | 138 | Storage |
| O365 | 92 | Miscellaneous |
| EOL | 58 | Hardware |
| Software | 58 | Administrative rights |
| Active Directory | 49 | Access |
| Computer-Services | 41 | Hardware |

This is a manual queue-to-class mapping, not an exact 1:1 taxonomy. The classifier
predicts directly over its 8 Kaggle classes; predictions are the raw argmax, with no
bucketing, probability renormalisation, or excluded tickets.

## Vocabulary shift

- Tokens in Zenodo test set: 22,009
- Token coverage by checkpoint vocabulary: **74.0%** (OOV 26.0%)
- Content-word coverage: **71.3%** (OOV 28.7%)
- Per-ticket OOV: median 21.0%, p90 41.7%
- Tickets with >30% OOV: **25.9%**

## Transfer results (all 657 tickets)

- **Accuracy: 0.476**
- **Macro F1 (5 mapped classes): 0.338**
- Weighted F1: 0.456
- Predictions in model classes outside the mapped targets: 0.8%

### Per-class report

```
                       precision    recall  f1-score   support

               Access      0.206     0.429     0.278        49
Administrative rights      0.083     0.034     0.049        58
             Hardware      0.061     0.020     0.030        99
        Miscellaneous      0.496     0.617     0.550       313
              Storage      0.913     0.688     0.785       138

            micro avg      0.480     0.476     0.478       657
            macro avg      0.352     0.358     0.338       657
         weighted avg      0.460     0.476     0.456       657
```

### Accuracy by Zenodo queue

| Zenodo queue | Mapped class | Tickets | Accuracy |
|---|---|---:|---:|
| Support general | Miscellaneous | 221 | 0.624 |
| Fileservice | Storage | 138 | 0.688 |
| O365 | Miscellaneous | 92 | 0.598 |
| EOL | Hardware | 58 | 0.000 |
| Software | Administrative rights | 58 | 0.034 |
| Active Directory | Access | 49 | 0.429 |
| Computer-Services | Hardware | 41 | 0.049 |

### Confusion matrix (rows = mapped true class, columns = predicted model class)

```
                               Access Administrati   HR Support     Hardware Internal Pro Miscellaneou     Purchase      Storage
Access                             21            1            3            4            0           19            0            1
Administrative rights               7            2            0            2            1           46            0            0
Hardware                            2            0            0            2            0           95            0            0
Miscellaneous                      71           18            1           22            0          193            0            8
Storage                             1            3            0            3            0           36            0           95
```

## Key findings

- In-domain Kaggle test macro F1: **0.862**
- Transfer to real tickets: accuracy **47.6%**, macro F1 **0.338** on all 657 mapped tickets.
- Strongest mapped class: **Storage** (F1 0.785); weakest: **Hardware** (F1 0.030).
- Best queue: **Fileservice** (68.8%, n=138); weakest: **EOL** (0.0%, n=58).
- 0.8% of predictions fall in model classes not used by the mapping.
- 25.9% of real tickets have more than 30% unseen content words.
- This is a cross-company distribution-shift estimate, not a production accuracy claim.

## Qualitative examples (10 sampled)

| True queue | Mapped class | Predicted | Confidence | Text |
|---|---|---|---:|---|
| Active Directory | Access | Access | 0.89 | Leaving Employee - [TICKET ID] - [NAME] (AMA. [LOCATION])Service Request: Leaving Employee The user [NAME] (AMA. [LOCATION]) (Username: [USERNAME]) is going to  |
| Active Directory | Access | Miscellaneous | 0.90 | [TICKET ID] - A Support Ticket was forwarded to you - Basis User - [USERNAME] - [NAME] ([COMPANY]. [LOCATION]) |
| Software | Administrative rights | Miscellaneous | 0.97 | [TICKET ID] - New Support Ticket received - Update Rstudio |
| Software | Administrative rights | Miscellaneous | 0.89 | [TICKET ID] - New Support Ticket received - Software Installation |
| Computer-Services | Hardware | Access | 0.55 | Instalar impressoraBoa tarde. Gostaria de instalar em meu computador uma impressora. Impressora RENA. [COMPANY]elo Enveloper imager 2.5. É uma impressora para i |
| EOL | Hardware | Miscellaneous | 0.45 | The following system must be set to End Of Life in Nexthink and checked for[LOCATION]reservations: [SERVER] -Automated ticket creation-Please remove the system  |
| Support general | Miscellaneous | Access | 0.92 | Light User for external - [TICKET ID] - [NAME]. FelipeService Request: Light User for external Create Light user for [NAME]. Firstname: [NAME] Lastname: [NAME]  |
| Support general | Miscellaneous | Access | 0.93 | Basis User - [TICKET ID] - [NAME] ([COMPANY]. [LOCATION])Service Request: Basis User Create Windows account for internal user [USERNAME] ([COMPANY]. [LOCATION]) |
| Fileservice | Storage | Storage | 0.96 | File Share Access - [TICKET ID] -Service Request: File Share Access Grant access to file share for the following user: (Username: ) Access Type: (RW) Read / Wri |
| Fileservice | Storage | Miscellaneous | 0.94 | [TICKET ID] - A Support Ticket was forwarded to your role - File Share Access - [TICKET ID] - [ADDRESS] ([COMPANY]. [LOCATION]) |

