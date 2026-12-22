# Attention-weight examples

Token weights are the output of additive attention pooling over the final token states
(they sum to 1 over the tokens, padded positions excluded). High weight means the pooled
representation puts more emphasis on that token; it is a diagnostic view, not a causal
explanation.

- Checkpoint: `E:\D Backup\VS\Ticket_model\models\kaggle_topic_attention.pt`
- Test split: 7,176 Kaggle tickets (seed 42)

## Correct: Hardware

- True class: **Hardware** | Predicted: **Hardware** | Confidence: 0.979
- Text: and sonar integration sonar integration hi fixed issue with sonar integration by installing proper certificates sides please open thicket based assign thank you engineer
- Top attended tokens: `certificates` (0.102), `assign` (0.093), `by` (0.087), `and` (0.064), `based` (0.058), `sonar` (0.056), `sonar` (0.054), `integration` (0.054), `sonar` (0.052), `integration` (0.051)

## Correct: Storage

- True class: **Storage** | Predicted: **Storage** | Confidence: 0.983
- Text: and mailbox export november pm location hi review location addresses each location mailbox created receive thank head
- Top attended tokens: `mailbox` (0.079), `mailbox` (0.077), `location` (0.076), `location` (0.075), `location` (0.075), `head` (0.071), `created` (0.062), `november` (0.061), `pm` (0.060), `thank` (0.060)

## Confident error (true HR Support, predicted Hardware)

- True class: **HR Support** | Predicted: **Hardware** | Confidence: 0.977
- Text: access to train test db server via wednesday pm train test via dear please provide train test via please let details needed thanks tester registered under number whose registered old broad street kingdom provide clients each subsidiaries separate entity
- Top attended tokens: `train` (0.050), `train` (0.048), `train` (0.048), `access` (0.046), `to` (0.040), `server` (0.039), `via` (0.038), `via` (0.037), `via` (0.037), `let` (0.033)

