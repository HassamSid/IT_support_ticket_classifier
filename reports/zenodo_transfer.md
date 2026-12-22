# External evaluation: Kaggle-trained model on real Zenodo tickets

- Checkpoint: `E:\D Backup\VS\Ticket_model\models\kaggle_topic_attention.pt`
- Zenodo test split: `E:\D Backup\VS\Ticket_model\dataset\X_test.csv` / `y_test.csv`
- Device: `cuda`
- Checkpoint training metrics: epoch 4, val accuracy 0.859, val macro F1 0.861
- In-domain Kaggle test: accuracy 0.861, macro F1 0.862
- Checkpoint classes: ['Access', 'Administrative rights', 'HR Support', 'Hardware', 'Internal Project', 'Miscellaneous', 'Purchase', 'Storage']

## Dataset coverage

- Zenodo test rows: **657**
- Scored (mapped to the coarse scheme): **449**
- Excluded from scoring: **208** -> {'O365': 92, 'Software': 58, 'EOL': 58}

## Label mapping

| Kaggle class | Coarse bucket |
|---|---|
| Access | Accounts & Access |
| Administrative rights | Accounts & Access |
| HR Support | (excluded) |
| Hardware | Hardware & Devices |
| Internal Project | (excluded) |
| Miscellaneous | General / Other |
| Purchase | (excluded) |
| Storage | Files & Storage |

| Zenodo queue | Coarse bucket |
|---|---|
| Active Directory | Accounts & Access |
| Computer-Services | Hardware & Devices |
| EOL | (excluded) |
| Fileservice | Files & Storage |
| O365 | (excluded) |
| Software | (excluded) |
| Support general | General / Other |

This is a coarse, manually defined mapping, not a 1:1 taxonomy; it is published
so the transfer numbers can be interpreted. Coarse predictions are constrained to
the four mapped buckets: probabilities of unmapped Kaggle classes are dropped and
the remaining mass is renormalised.

## Vocabulary shift

- Tokens in Zenodo test set: 22,009
- Token coverage by checkpoint vocabulary: **74.0%** (OOV 26.0%)
- Content-word coverage: **71.3%** (OOV 28.7%)
- Per-ticket OOV: median 21.0%, p90 41.7%
- Tickets with >30% OOV: **25.9%**

## Transfer results (scored subset)

- **Accuracy: 0.577**
- **Macro F1: 0.451**
- Unconstrained agreement (raw argmax, unmapped predictions count as wrong): 0.572
- Share of predictions that fall outside the coarse scheme: 0.8%

### Per-bucket report

```
                    precision    recall  f1-score   support

 Accounts & Access      0.235     0.490     0.318        49
Hardware & Devices      0.105     0.049     0.067        41
   Files & Storage      0.979     0.688     0.809       138
   General / Other      0.597     0.624     0.611       221

          accuracy                          0.577       449
         macro avg      0.479     0.463     0.451       449
      weighted avg      0.630     0.577     0.590       449
```

### Confusion matrix (rows = true, columns = predicted)

```
                          Accounts & Acces  Hardware & Devic   Files & Storage   General / Other
Accounts & Access                       24                 4                 1                20
Hardware & Devices                       2                 2                 0                37
Files & Storage                          5                 2                95                36
General / Other                         71                11                 1               138
```

## Key findings

- In-domain Kaggle test macro F1: **0.862**
- Transfer to real tickets: accuracy **57.7%**, macro F1 **0.451** on 449 mapped tickets.
- Strongest bucket: **Files & Storage** (F1 0.809); weakest: **Hardware & Devices** (F1 0.067).
- 25.9% of real tickets have more than 30% unseen content words.
- 208 tickets (31.7%) belong to queues with no counterpart in the Kaggle taxonomy and are excluded from scoring.
- This is a cross-company distribution-shift estimate, not a production accuracy claim.

## Qualitative examples (12 sampled)

| True queue | True bucket | Predicted (Kaggle) | Coarse prediction | Confidence | Text |
|---|---|---|---|---|---|
| Support general | General / Other | Miscellaneous | General / Other | 0.51 | [TICKET ID] - A Support Ticket was forwarded to your role - Basis User - [USERNAME] - |
| Support general | General / Other | Miscellaneous | General / Other | 0.85 | [TICKET ID] - A Support Ticket was forwarded to your role - check_mk SD Hostalarm: ([SERVER]) [COMPANY] LS Site2Site[LOCATION]- UP -> DOWN |
| Support general | General / Other | Miscellaneous | General / Other | 0.98 | [TICKET ID] - New Support Ticket received - no internet |
| Fileservice | Files & Storage | Storage | Files & Storage | 0.97 | File Share Access - [TICKET ID] -Service Request: File Share Access Grant access to file share for the following user: (Username: ) Access Type: (RW) Read / Wri |
| Fileservice | Files & Storage | Miscellaneous | General / Other | 0.96 | [TICKET ID] - A Support Ticket was forwarded to your role - File Share Access - [TICKET ID] - [ADDRESS] ([COMPANY]. [LOCATION]) |
| Fileservice | Files & Storage | Storage | Files & Storage | 0.91 | File Share Access - [TICKET ID] - [NAME] ([COMPANY]. [LOCATION])Service Request: File Share Access Grant access to file share for the following user: [NAME] ([C |
| Computer-Services | Hardware & Devices | Miscellaneous | General / Other | 0.99 | [TICKET ID] - New Support Ticket received - Instalar scanner |
| Computer-Services | Hardware & Devices | Miscellaneous | General / Other | 0.97 | [TICKET ID] - A Support Ticket was forwarded to you - Impresoras mal funcionamiento |
| Computer-Services | Hardware & Devices | Miscellaneous | General / Other | 0.97 | [TICKET ID] - New Support Ticket received - Update names on the Shakopee Copier |
| Active Directory | Accounts & Access | Access | Accounts & Access | 0.92 | Leaving Employee - [TICKET ID] - [NAME] (AMA. [LOCATION])Service Request: Leaving Employee The user [NAME] (AMA. [LOCATION]) (Username: [USERNAME]) is going to  |
| Active Directory | Accounts & Access | Miscellaneous | General / Other | 0.92 | [TICKET ID] - A Support Ticket was forwarded to you - Basis User - [USERNAME] - [NAME] ([COMPANY]. [LOCATION]) |
| Active Directory | Accounts & Access | Miscellaneous | General / Other | 0.99 | [TICKET ID] - New Support Ticket received - Acesso |

