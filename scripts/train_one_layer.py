"""Train the one-layer attention ablation: 1 block + attention pooling.

Uses one pre-norm self-attention/feed-forward block instead of two, keeping the
rest of the training setup identical to the main model.

Examples (run from the repository root):
    python scripts/train_one_layer.py
    python scripts/train_one_layer.py --epochs 30 --device cuda
"""

from __future__ import annotations

from model_utils import parse_neural_args, run_neural_model

MODEL_KEY = "one_layer"


def main(argv: list[str] | None = None) -> None:
    args = parse_neural_args(MODEL_KEY, argv)
    run_neural_model(MODEL_KEY, args)


if __name__ == "__main__":
    main()
