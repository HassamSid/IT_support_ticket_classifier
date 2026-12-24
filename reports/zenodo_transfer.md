# External evaluation: IT Ticket Triage model on real Zenodo tickets

- Checkpoint: `models/it_ticket_triage_attention.pt`
- Zenodo test split: `dataset/X_test.csv` / `y_test.csv`
- Device: `cuda`
- Checkpoint training metrics: epoch 7, val accuracy 0.933, val macro F1 0.932
- In-domain IT Ticket Triage test: accuracy 0.968, macro F1 0.968
- Checkpoint classes: ['Access/Accounts', 'Email', 'Hardware', 'Network', 'Other', 'Printer', 'Security', 'Software']

## Dataset coverage

- Zenodo test rows: **657**
- Mapped to one of the model's 8 classes: **657** (100.0%)
- Excluded from scoring: **0**

## Label mapping

| Zenodo queue | Tickets | Mapped model class |
|---|---:|---|
| Support general | 221 | Other |
| Fileservice | 138 | Access/Accounts |
| O365 | 92 | Email |
| EOL | 58 | Hardware |
| Software | 58 | Software |
| Active Directory | 49 | Access/Accounts |
| Computer-Services | 41 | Hardware |

This is a manual queue-to-class mapping, not an exact 1:1 taxonomy. The classifier
predicts directly over its 8 IT Ticket Triage classes; predictions are the raw argmax, with no
bucketing, probability renormalisation, or excluded tickets.

## Vocabulary shift

- Tokens in Zenodo test set: 22,009
- Token coverage by checkpoint vocabulary: **54.1%** (OOV 45.9%)
- Content-word coverage: **50.8%** (OOV 49.2%)
- Per-ticket OOV: median 40.0%, p90 60.0%
- Tickets with >30% OOV: **76.1%**

## Transfer results (all 657 tickets)

- **Accuracy: 0.172**
- **Macro F1 (5 mapped classes): 0.192**
- Weighted F1: 0.170
- Predictions in model classes outside the mapped targets: 33.3%

### Per-class report

```
                 precision    recall  f1-score   support

Access/Accounts      0.462     0.230     0.307       187
          Email      0.277     0.587     0.376        92
       Hardware      0.043     0.051     0.047        99
          Other      0.333     0.005     0.009       221
       Software      0.312     0.172     0.222        58

      micro avg      0.258     0.172     0.206       657
      macro avg      0.286     0.209     0.192       657
   weighted avg      0.317     0.172     0.170       657
```

### Accuracy by Zenodo queue

| Zenodo queue | Mapped class | Tickets | Accuracy |
|---|---|---:|---:|
| Support general | Other | 221 | 0.005 |
| Fileservice | Access/Accounts | 138 | 0.188 |
| O365 | Email | 92 | 0.587 |
| EOL | Hardware | 58 | 0.000 |
| Software | Software | 58 | 0.172 |
| Active Directory | Access/Accounts | 49 | 0.347 |
| Computer-Services | Hardware | 41 | 0.122 |

### Confusion matrix (rows = mapped true class, columns = predicted model class)

```
                         Access/Accou        Email     Hardware      Network        Other      Printer     Security     Software
Access/Accounts                    43           41           18            0            1            0           80            4
Email                               3           54           11            0            1            1           16            6
Hardware                            0           22            5            0            0            9           60            3
Other                              43           49           74           14            1            0           31            9
Software                            4           29            7            1            0            0            7           10
```

## Key findings

- In-domain IT Ticket Triage test macro F1: **0.968**
- Transfer to real tickets: accuracy **17.2%**, macro F1 **0.192** on all 657 mapped tickets.
- Strongest mapped class: **Email** (F1 0.376); weakest: **Other** (F1 0.009).
- Best queue: **O365** (58.7%, n=92); weakest: **EOL** (0.0%, n=58).
- 33.3% of predictions fall in model classes not used by the mapping.
- 76.1% of real tickets have more than 30% unseen content words.
- This is a cross-company distribution-shift estimate, not a production accuracy claim.

## Qualitative examples (10 sampled)

| True queue | Mapped class | Predicted | Confidence | Text |
|---|---|---|---:|---|
| Active Directory | Access/Accounts | Email | 0.87 | Missing[LOCATION]GPO for [LOCATION]/[ADDRESS] |
| Fileservice | Access/Accounts | Access/Accounts | 0.63 | File Share Access - [TICKET ID] - [NAME]. ([COMPANY]. [LOCATION])Service Request: File Share Access Grant access to file share for the following user: [NAME]dri |
| O365 | Email | Email | 0.60 | [TICKET ID] - A Support Ticket was forwarded to your role - Shared email address request |
| O365 | Email | Security | 0.82 | [TICKET ID] - A Support Ticket was forwarded to your role - Instalação do Visio |
| Computer-Services | Hardware | Hardware | 0.50 | Instalar impressoraBoa tarde. Gostaria de instalar em meu computador uma impressora. Impressora RENA. [COMPANY]elo Enveloper imager 2.5. É uma impressora para i |
| EOL | Hardware | Security | 0.54 | The following system must be set to End Of Life in Nexthink and checked for[LOCATION]reservations: [SERVER] -Automated ticket creation-Please remove the system  |
| Support general | Other | Access/Accounts | 0.73 | [TICKET ID] - A Support Ticket was forwarded to your role - Basis User - [USERNAME] - |
| Support general | Other | Hardware | 0.60 | [TICKET ID] - A Support Ticket was forwarded to your role - check_mk SD Hostalarm: ([SERVER]) [COMPANY] LS Site2Site[LOCATION]- UP -> DOWN |
| Software | Software | Software | 0.94 | [TICKET ID] - New Support Ticket received - Update Rstudio |
| Software | Software | Software | 0.54 | [TICKET ID] - New Support Ticket received - Software Installation |
