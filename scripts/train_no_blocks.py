"""Train the no-attention-blocks ablation: 0 blocks + attention pooling.

The token/positional embedding output is normalized and passed directly to
additive attention pooling, removing self-attention layers.

Examples (run from the repository root):
    python scripts/train_no_blocks.py
    python scripts/train_no_blocks.py --epochs 30 --device cuda
"""

from __future__ import annotations

from model_utils import parse_neural_args, run_neural_model

MODEL_KEY = "no_blocks"


def main(argv: list[str] | None = None) -> None:
    args = parse_neural_args(MODEL_KEY, argv)
    run_neural_model(MODEL_KEY, args)


if __name__ == "__main__":
    main()
