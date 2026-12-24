# Attention-weight examples

Token weights are the output of additive attention pooling over the final token states
(they sum to 1 over the tokens, padded positions excluded). High weight means the pooled
representation puts more emphasis on that token; it is a diagnostic view, not a causal
explanation.

- Checkpoint: `models/it_ticket_triage_attention.pt`
- Test split: 404 IT Ticket Triage test tickets (official dataset split)

## Correct: Hardware

- True class: **Hardware** | Predicted: **Hardware** | Confidence: 0.985
- Text: Battery not holding charge Hello team, The trackpad is lifting up, I think the battery might be swollen. Battery health in settings says 'Service recommended'. The laptop is about three years old. My manager asked me to raise a ticket. It keeps interrupting my
- Top attended tokens: `years` (0.042), `it` (0.031), `up` (0.030), `next` (0.029), `charge` (0.029), `health` (0.029), `elena` (0.027), `the` (0.026), `the` (0.026), `the` (0.026)

## Correct: Printer

- True class: **Printer** | Predicted: **Printer** | Confidence: 0.987
- Text: Print jobs stuck Dear Sir/Madam, The colour printer in Marketing shows as offline on my laptop. I restarted the print spooler. I'm totally blocked. The whole Design team is affected. Whenever you get a chance. Kindly help on priority.
- Top attended tokens: `printer` (0.039), `on` (0.034), `on` (0.034), `print` (0.032), `madam` (0.032), `print` (0.031), `chance` (0.029), `i` (0.029), `a` (0.029), `colour` (0.029)

## Confident error (true Access/Accounts, predicted Printer)

- True class: **Access/Accounts** | Predicted: **Printer** | Confidence: 0.864
- Text: help please the mfa prompt never arrives on my phone. in the next few days if possible.
- Top attended tokens: `next` (0.150), `never` (0.114), `arrives` (0.108), `the` (0.082), `the` (0.081), `on` (0.068), `my` (0.059), `help` (0.057), `prompt` (0.056), `mfa` (0.046)
