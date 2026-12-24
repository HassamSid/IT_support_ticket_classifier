"""Shared paths, model registry, artifacts, and plots for the training scripts.

Every proposed model has its own training script under `scripts/`. This module
holds the common pieces so each of those scripts stays small:

    - repository / report / model paths (resolved from this file, so commands can
      be launched from the repository root)
    - the registry of proposed models and their default checkpoints
    - metric / confusion-matrix artifact writing and per-model confusion figures
    - argument parsers shared by the neural and classical training scripts

Outputs per model (written by the individual training scripts):
    reports/model_results/<model>.json
    reports/model_results/<model>_confusion.csv
    reports/figures/confusion_<model>.png
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from evaluate import load_model, predict_proba
from train import (
    DEFAULT_CSV,
    DEFAULT_SPLIT_COL,
    DEFAULT_TARGET,
    DEFAULT_TEXT_COLS,
    load_training_frame,
    main as train_main,
    resolve_device,
    split_data,
)

SCRIPTS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPTS_DIR.parent
MODELS_DIR = PROJECT_ROOT / "models"
ABLATION_DIR = MODELS_DIR / "ablations"
REPORTS_DIR = PROJECT_ROOT / "reports"
RESULTS_DIR = REPORTS_DIR / "model_results"
FIGURES_DIR = REPORTS_DIR / "figures"

MODEL_ORDER = [
    "full",
    "no_blocks",
    "one_layer",
    "mean_pooling",
    "tfidf_logreg",
    "tfidf_linearsvc",
]

MODEL_SPECS: dict[str, dict[str, Any]] = {
    "full": {
        "display_name": "Full attention (2 blocks)",
        "family": "neural",
        "script": "train_full_attention.py",
        "save_path": MODELS_DIR / "it_ticket_triage_attention.pt",
        "num_layers": 2,
        "pooling": "attention",
    },
    "no_blocks": {
        "display_name": "No attention blocks (0)",
        "family": "neural",
        "script": "train_no_blocks.py",
        "save_path": ABLATION_DIR / "no_blocks.pt",
        "num_layers": 0,
        "pooling": "attention",
    },
    "one_layer": {
        "display_name": "One attention block (1)",
        "family": "neural",
        "script": "train_one_layer.py",
        "save_path": ABLATION_DIR / "one_layer.pt",
        "num_layers": 1,
        "pooling": "attention",
    },
    "mean_pooling": {
        "display_name": "Mean pooling (2 blocks)",
        "family": "neural",
        "script": "train_mean_pooling.py",
        "save_path": ABLATION_DIR / "mean_pooling.pt",
        "num_layers": 2,
        "pooling": "mean",
    },
    "tfidf_logreg": {
        "display_name": "TF-IDF + LogisticRegression",
        "family": "tfidf",
        "script": "train_tfidf_logreg.py",
        "save_path": ABLATION_DIR / "tfidf_logreg.joblib",
        "num_layers": None,
        "pooling": None,
    },
    "tfidf_linearsvc": {
        "display_name": "TF-IDF + LinearSVC",
        "family": "tfidf",
        "script": "train_tfidf_linearsvc.py",
        "save_path": ABLATION_DIR / "tfidf_linearsvc.joblib",
        "num_layers": None,
        "pooling": None,
    },
}

FAMILY_COLORS = {
    "neural": "#2f6db3",
    "tfidf": "#d9822b",
}

COMPARISON_METRICS = [
    ("accuracy", "Test accuracy"),
    ("macro_f1", "Test macro F1"),
    ("weighted_f1", "Test weighted F1"),
    ("macro_precision", "Test macro precision"),
    ("macro_recall", "Test macro recall"),
]


# ---------------------------------------------------------------------------
# Artifact paths
# ---------------------------------------------------------------------------


def result_path(key: str, results_dir: Path = RESULTS_DIR) -> Path:
    return Path(results_dir) / f"{key}.json"


def confusion_csv_path(key: str, results_dir: Path = RESULTS_DIR) -> Path:
    return Path(results_dir) / f"{key}_confusion.csv"


def confusion_figure_path(key: str, figures_dir: Path = FIGURES_DIR) -> Path:
    return Path(figures_dir) / f"confusion_{key}.png"


def load_artifact(key: str, results_dir: Path = RESULTS_DIR) -> dict[str, Any]:
    path = result_path(key, results_dir)
    if not path.exists():
        raise FileNotFoundError(f"Result artifact not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Data helpers shared by the training scripts
# ---------------------------------------------------------------------------


def load_supervised_split(
    csv_path: Path,
    target: str,
    text_cols: list[str],
    seed: int,
    split_col: str = DEFAULT_SPLIT_COL,
) -> tuple[pd.Series, pd.Series, np.ndarray, np.ndarray, list[str]]:
    """Recreate the split used by train.py (dataset split column when present)."""
    df, texts, _labels, classes, split_values = load_training_frame(
        csv_path, target, text_cols, split_col
    )
    class_to_idx = {name: i for i, name in enumerate(classes)}
    labels = df[target].map(class_to_idx).to_numpy(dtype=np.int64)
    train_texts, _val_texts, test_texts, train_labels, _val_labels, test_labels = split_data(
        texts, labels, 0.15, 0.15, seed, splits=split_values
    )
    return train_texts, test_texts, train_labels, test_labels, classes


# ---------------------------------------------------------------------------
# Artifact writing and per-model confusion figure
# ---------------------------------------------------------------------------


def _plot_confusion_matrix(
    key: str,
    classes: list[str],
    matrix: np.ndarray,
    result: dict[str, Any],
    figure_path: Path,
) -> None:
    matrix = np.asarray(matrix)
    row_totals = matrix.sum(axis=1, keepdims=True)
    normalized = matrix / np.maximum(row_totals, 1)
    display_name = MODEL_SPECS[key]["display_name"]

    fig, axes = plt.subplots(1, 2, figsize=(16, 6.8))
    panels = [
        (matrix, "Counts", "d", max(float(matrix.max()) if matrix.size else 1.0, 1.0)),
        (normalized, "Row-normalized (recall per row)", ".2f", 1.0),
    ]
    for ax, (data, subtitle, fmt, vmax) in zip(axes, panels):
        image = ax.imshow(data, cmap="Blues", vmin=0, vmax=vmax)
        ax.set_title(subtitle, fontsize=11)
        ax.set_xlabel("Predicted label")
        ax.set_ylabel("True label")
        ax.set_xticks(range(len(classes)))
        ax.set_xticklabels(classes, rotation=40, ha="right", fontsize=8)
        ax.set_yticks(range(len(classes)))
        ax.set_yticklabels(classes, fontsize=8)
        for i in range(data.shape[0]):
            for j in range(data.shape[1]):
                value = data[i, j]
                text = format(int(round(value)), "d") if fmt == "d" else format(value, fmt)
                color = "white" if value > 0.55 * vmax else "black"
                ax.text(j, i, text, ha="center", va="center", fontsize=7.5, color=color)
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(
        f"{display_name} - test confusion matrix "
        f"(accuracy {result['accuracy']:.3f}, macro F1 {result['macro_f1']:.3f})",
        fontsize=13,
    )
    fig.tight_layout()
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_artifact(
    key: str,
    classes: list[str],
    targets: np.ndarray,
    preds: np.ndarray,
    metadata: dict[str, Any] | None = None,
    test_loss: float | None = None,
    results_dir: Path = RESULTS_DIR,
    figures_dir: Path = FIGURES_DIR,
) -> dict[str, Any]:
    """Compute metrics / confusion matrix, save JSON + CSV, and plot the matrix."""
    spec = MODEL_SPECS[key]
    classes = [str(name) for name in classes]
    targets = np.asarray(targets)
    preds = np.asarray(preds)
    label_range = list(range(len(classes)))

    precision, recall, f1, support = precision_recall_fscore_support(
        targets,
        preds,
        labels=label_range,
        average=None,
        zero_division=0,
    )
    matrix = confusion_matrix(targets, preds, labels=label_range)
    metrics = {
        "accuracy": float(accuracy_score(targets, preds)),
        "macro_precision": float(np.mean(precision)),
        "macro_recall": float(np.mean(recall)),
        "macro_f1": float(
            f1_score(targets, preds, average="macro", labels=label_range, zero_division=0)
        ),
        "weighted_f1": float(
            f1_score(targets, preds, average="weighted", labels=label_range, zero_division=0)
        ),
    }

    metadata = dict(metadata or {})
    result: dict[str, Any] = {
        "key": key,
        "display_name": spec["display_name"],
        "family": spec["family"],
        "script": spec["script"],
        "num_layers": metadata.pop("num_layers", spec["num_layers"]),
        "pooling": metadata.pop("pooling", spec["pooling"]),
        "n_params": metadata.pop("n_params", None),
        "best_epoch": metadata.pop("best_epoch", None),
        "val_accuracy": metadata.pop("val_accuracy", None),
        "val_macro_f1": metadata.pop("val_macro_f1", None),
        "seconds": metadata.pop("seconds", None),
        "note": metadata.pop("note", ""),
        "model_path": metadata.pop("model_path", None),
        "test_loss": None if test_loss is None else float(test_loss),
        "n_test": int(len(targets)),
        **metrics,
        "classes": classes,
        "per_class": [
            {
                "class": name,
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i, name in enumerate(classes)
        ],
        "confusion_matrix": matrix.tolist(),
    }
    result.update(metadata)

    results_dir = Path(results_dir)
    figures_dir = Path(figures_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    result_path(key, results_dir).write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    pd.DataFrame(matrix, index=classes, columns=classes).to_csv(
        confusion_csv_path(key, results_dir)
    )
    _plot_confusion_matrix(
        key, classes, matrix, result, confusion_figure_path(key, figures_dir)
    )

    print(
        f"[{key}] test accuracy {result['accuracy']:.3f}, "
        f"macro F1 {result['macro_f1']:.3f}, weighted F1 {result['weighted_f1']:.3f}"
    )
    print(f"[{key}] result saved to {result_path(key, results_dir)}")
    print(f"[{key}] confusion figure saved to {confusion_figure_path(key, figures_dir)}")
    return result


# ---------------------------------------------------------------------------
# Neural training scripts
# ---------------------------------------------------------------------------


def parse_neural_args(key: str, argv: list[str] | None = None) -> argparse.Namespace:
    spec = MODEL_SPECS[key]
    parser = argparse.ArgumentParser(
        description=(
            f"Train {spec['display_name']} ({spec['num_layers']} attention block(s), "
            f"{spec['pooling']} pooling) and save metrics + confusion figure."
        )
    )
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV, help="Dataset CSV")
    parser.add_argument("--target", default=DEFAULT_TARGET, help="Name of the label column")
    parser.add_argument(
        "--text-cols",
        nargs="+",
        default=DEFAULT_TEXT_COLS,
        help="Column(s) concatenated to form the model input text",
    )
    parser.add_argument(
        "--split-col",
        default=DEFAULT_SPLIT_COL,
        help="Optional split column with train/validation/test values; falls back to stratified split when absent",
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="auto", help="'auto', 'cpu', 'cuda' or 'cuda:0'")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-path", type=Path, default=spec["save_path"])
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--figures-dir", type=Path, default=FIGURES_DIR)
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Reuse an existing checkpoint instead of training again",
    )
    return parser.parse_args(argv)


def _format_seconds(seconds_start: float | None) -> float | None:
    if seconds_start is None:
        return None
    value = time.perf_counter() - seconds_start
    return None if math.isnan(value) else round(float(value), 3)


def run_neural_model(key: str, args: argparse.Namespace) -> dict[str, Any]:
    """Train (or reuse) one neural variant, then create its result artifacts."""
    spec = MODEL_SPECS[key]
    save_path = Path(args.save_path)
    seconds: float | None = None
    note = "trained this run"

    if args.skip_existing and save_path.exists():
        print(f"[skip] {spec['display_name']}: reusing checkpoint {save_path}")
        note = "reused existing checkpoint"
    else:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        train_argv = [
            "--csv",
            str(args.csv),
            "--target",
            args.target,
            "--text-cols",
            *args.text_cols,
            "--split-col",
            args.split_col,
            "--save-path",
            str(save_path),
            "--num-layers",
            str(spec["num_layers"]),
            "--pooling",
            spec["pooling"],
            "--epochs",
            str(args.epochs),
            "--batch-size",
            str(args.batch_size),
            "--seed",
            str(args.seed),
            "--device",
            args.device,
        ]
        print(f"[train] {spec['display_name']}: " + " ".join(train_argv))
        start = time.perf_counter()
        train_main(train_argv)
        seconds = _format_seconds(start)

    device = resolve_device(args.device)
    model, config, checkpoint = load_model(save_path, device)
    texts, target, split_values = _load_checkpoint_frame(args.csv, config)
    classes: list[str] = config["classes"]
    class_to_idx = {name: i for i, name in enumerate(classes)}
    labels = df_map_labels(target, class_to_idx)
    _train_texts, _val_texts, test_texts, _train_labels, _val_labels, test_labels = split_data(
        texts, labels, 0.15, 0.15, args.seed, splits=split_values
    )
    probabilities = predict_proba(
        model,
        test_texts.tolist(),
        config["vocab"],
        config["max_len"],
        device,
        128,
    )
    preds = probabilities.argmax(axis=1)

    checkpoint_metrics = checkpoint.get("metrics", {})
    test_metrics = checkpoint.get("test_metrics", {})
    metadata = {
        "num_layers": config["num_layers"],
        "pooling": config.get("pooling", "attention"),
        "n_params": checkpoint_metrics.get("n_params"),
        "best_epoch": checkpoint_metrics.get("epoch"),
        "val_accuracy": checkpoint_metrics.get("val_accuracy"),
        "val_macro_f1": checkpoint_metrics.get("val_macro_f1"),
        "seconds": seconds,
        "note": note,
        "model_path": relative_to_root(save_path),
    }
    return save_artifact(
        key,
        classes,
        test_labels,
        preds,
        metadata=metadata,
        test_loss=test_metrics.get("loss"),
        results_dir=args.results_dir,
        figures_dir=args.figures_dir,
    )


def _load_checkpoint_frame(csv_path: Path, config: dict[str, Any]):
    df, texts, _labels, _classes, split_values = load_training_frame(
        csv_path,
        target=config["target_col"],
        text_cols=config["text_cols"],
        split_col=config.get("split_col", DEFAULT_SPLIT_COL),
    )
    return texts, df[config["target_col"]], split_values


def df_map_labels(target: pd.Series, class_to_idx: dict[str, int]) -> np.ndarray:
    labels = target.map(class_to_idx)
    if labels.isna().any():
        unknown = sorted(target[labels.isna()].unique())
        raise SystemExit(f"Found labels not seen in checkpoint classes: {unknown}")
    return labels.to_numpy(dtype=np.int64)


# ---------------------------------------------------------------------------
# Classical baseline scripts
# ---------------------------------------------------------------------------


def parse_baseline_args(key: str, argv: list[str] | None = None) -> argparse.Namespace:
    spec = MODEL_SPECS[key]
    parser = argparse.ArgumentParser(
        description=f"Train {spec['display_name']} baseline and save metrics + confusion figure."
    )
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV, help="Dataset CSV")
    parser.add_argument("--target", default=DEFAULT_TARGET, help="Label column")
    parser.add_argument("--text-cols", nargs="+", default=DEFAULT_TEXT_COLS, help="Text column(s)")
    parser.add_argument(
        "--split-col",
        default=DEFAULT_SPLIT_COL,
        help="Optional split column with train/validation/test values; falls back to stratified split when absent",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-path", type=Path, default=spec["save_path"])
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--figures-dir", type=Path, default=FIGURES_DIR)
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Reuse an existing fitted baseline instead of fitting again",
    )
    return parser.parse_args(argv)


def relative_to_root(path: Path) -> str:
    path = Path(path)
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)
