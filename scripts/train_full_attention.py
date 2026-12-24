"""Train the proposed full attention classifier: 2 blocks + attention pooling.

This is the main reference model. It wraps the model/training loop in
`train.py` with the full-attention configuration and then writes metrics,
per-class scores, a confusion matrix CSV, and a confusion-matrix figure.

Examples (run from the repository root):
    python scripts/train_full_attention.py
    python scripts/train_full_attention.py --epochs 30 --device cuda
    python scripts/train_full_attention.py --csv dataset/it_ticket_triage.csv
"""

from __future__ import annotations

from model_utils import parse_neural_args, run_neural_model

MODEL_KEY = "full"


def main(argv: list[str] | None = None) -> None:
    args = parse_neural_args(MODEL_KEY, argv)
    run_neural_model(MODEL_KEY, args)


if __name__ == "__main__":
    main()
