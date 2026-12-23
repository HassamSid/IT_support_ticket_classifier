"""Train the majority-class baseline.

Always predicts the most frequent training-set class. This is the trivial
reference point for accuracy and macro F1 on the imbalanced Kaggle test split.

Examples (run from the repository root):
    python scripts/train_majority_class.py
    python scripts/train_majority_class.py --skip-existing
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from model_utils import (
    load_supervised_split,
    parse_baseline_args,
    relative_to_root,
    save_artifact,
)

MODEL_KEY = "majority_class"


def main(argv: list[str] | None = None) -> None:
    args = parse_baseline_args(MODEL_KEY, argv)
    save_path = Path(args.save_path)
    _train_texts, _test_texts, train_labels, test_labels, classes = load_supervised_split(
        args.csv, args.target, args.text_cols, args.seed
    )

    note = "trained this run"
    if args.skip_existing and save_path.exists():
        print(f"[skip] {MODEL_KEY}: reusing fitted baseline {save_path}")
        bundle = json.loads(save_path.read_text(encoding="utf-8"))
        majority = int(bundle["majority_index"])
        note = "reused existing model"
    else:
        majority = int(
            np.bincount(train_labels, minlength=len(classes)).argmax()
        )
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_text(
            json.dumps(
                {
                    "majority_index": majority,
                    "majority_class": classes[majority],
                    "classes": classes,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    preds = np.full_like(test_labels, majority)
    metadata = {
        "n_params": 0,
        "seconds": 0.0 if note == "trained this run" else None,
        "note": f"{note}; always predicts {classes[majority]}",
        "model_path": relative_to_root(save_path),
    }
    save_artifact(
        MODEL_KEY,
        classes,
        test_labels,
        preds,
        metadata=metadata,
        results_dir=args.results_dir,
        figures_dir=args.figures_dir,
    )


if __name__ == "__main__":
    main()
