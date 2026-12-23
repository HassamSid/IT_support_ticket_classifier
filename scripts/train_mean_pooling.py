"""Train the mean-pooling ablation: 2 blocks + masked mean pooling.

Replaces learned additive attention pooling with a masked mean over token
states while keeping two attention blocks.

Examples (run from the repository root):
    python scripts/train_mean_pooling.py
    python scripts/train_mean_pooling.py --epochs 30 --device cuda
"""

from __future__ import annotations

from model_utils import parse_neural_args, run_neural_model

MODEL_KEY = "mean_pooling"


def main(argv: list[str] | None = None) -> None:
    args = parse_neural_args(MODEL_KEY, argv)
    run_neural_model(MODEL_KEY, args)


if __name__ == "__main__":
    main()
