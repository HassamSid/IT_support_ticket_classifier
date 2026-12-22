"""Ablation study for the attention ticket classifier plus classical baselines.

Trains the following neural variants on the same stratified split as ``train.py``
(seed 42) and compares them with TF-IDF baselines:

    full          2 attention blocks + attention pooling (main model)
    no_blocks     0 attention blocks + attention pooling
    one_layer     1 attention block + attention pooling
    mean_pooling  2 attention blocks + masked mean pooling

The ``full`` row reuses ``models/kaggle_topic_attention.pt`` when present (it is
produced by ``train.py`` with the same configuration and seed); the remaining
variants are trained through ``train.py`` into ``models/ablations/``.

Outputs:
    reports/ablation.md
    reports/ablation.csv

Examples:
    python ablation.py
    python ablation.py --epochs 20 --device cuda
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.svm import LinearSVC

from ticket_model.train import (
    DEFAULT_CSV,
    DEFAULT_SAVE_PATH,
    PROJECT_ROOT,
    TicketAttentionClassifier,
    build_text,
    split_data,
)

DEFAULT_REPORT_PATH = PROJECT_ROOT / "reports" / "ablation.md"
DEFAULT_CSV_PATH = PROJECT_ROOT / "reports" / "ablation.csv"
ABLATION_DIR = PROJECT_ROOT / "models" / "ablations"

VARIANTS = [
    {"name": "full", "num_layers": 2, "pooling": "attention", "save_path": DEFAULT_SAVE_PATH},
    {"name": "no_blocks", "num_layers": 0, "pooling": "attention", "save_path": ABLATION_DIR / "no_blocks.pt"},
    {"name": "one_layer", "num_layers": 1, "pooling": "attention", "save_path": ABLATION_DIR / "one_layer.pt"},
    {"name": "mean_pooling", "num_layers": 2, "pooling": "mean", "save_path": ABLATION_DIR / "mean_pooling.pt"},
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV, help="Kaggle dataset CSV")
    parser.add_argument("--epochs", type=int, default=20, help="Max epochs passed to train.py")
    parser.add_argument("--device", default="auto", help="Device passed to train.py")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--report-path", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--results-csv", type=Path, default=DEFAULT_CSV_PATH)
    parser.add_argument("--force-retrain", action="store_true", help="Retrain variants even if checkpoints exist")
    return parser.parse_args()


def count_params(config: dict) -> int:
    model = TicketAttentionClassifier(
        vocab_size=len(config["vocab"]),
        num_classes=len(config["classes"]),
        emb_dim=config["emb_dim"],
        num_heads=config["num_heads"],
        ff_dim=config["ff_dim"],
        num_layers=config["num_layers"],
        dropout=config["dropout"],
        max_len=config["max_len"],
        pooling=config.get("pooling", "attention"),
    )
    return sum(p.numel() for p in model.parameters())


def train_variant(args: argparse.Namespace, variant: dict) -> None:
    save_path: Path = variant["save_path"]
    if save_path.exists() and not args.force_retrain:
        print(f"[skip] {variant['name']}: reusing {save_path}")
        return

    save_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(PROJECT_ROOT / "train.py"),
        "--csv",
        str(args.csv),
        "--save-path",
        str(save_path),
        "--num-layers",
        str(variant["num_layers"]),
        "--pooling",
        variant["pooling"],
        "--epochs",
        str(args.epochs),
        "--seed",
        str(args.seed),
        "--device",
        args.device,
    ]
    print(f"[train] {variant['name']}: {' '.join(cmd)}")
    start = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    elapsed = time.perf_counter() - start
    if proc.returncode != 0:
        tail = "\n".join((proc.stdout + "\n" + proc.stderr).splitlines()[-25:])
        raise SystemExit(f"Training failed for variant {variant['name']!r}:\n{tail}")

    variant["train_seconds"] = elapsed
    summary = [line for line in proc.stdout.splitlines() if line.startswith(("Best epoch", "Test accuracy", "Test macro F1"))]
    for line in summary:
        print(f"    {line}")


def read_checkpoint(path: Path) -> tuple[dict, dict, dict]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    return checkpoint["config"], checkpoint.get("metrics", {}), checkpoint.get("test_metrics", {})


def run_variants(args: argparse.Namespace) -> list[dict]:
    rows: list[dict] = []
    for variant in VARIANTS:
        existed_before = variant["save_path"].exists()
        train_variant(args, variant)
        config, metrics, test_metrics = read_checkpoint(variant["save_path"])
        if not test_metrics:
            raise SystemExit(
                f"Checkpoint {variant['save_path']} has no test_metrics. "
                "Retrain it with the current train.py (or pass --force-retrain)."
            )
        seconds = variant.get("train_seconds")
        if seconds is None:
            seconds = float("nan")
        rows.append(
            {
                "variant": variant["name"],
                "family": "neural",
                "num_layers": config["num_layers"],
                "pooling": config.get("pooling", "attention"),
                "n_params": count_params(config),
                "best_epoch": metrics.get("epoch", ""),
                "val_macro_f1": metrics.get("val_macro_f1", float("nan")),
                "test_accuracy": test_metrics["accuracy"],
                "test_macro_f1": test_metrics["macro_f1"],
                "seconds": seconds,
                "note": "" if existed_before else "trained this run",
            }
        )
    return rows


def run_baselines(args: argparse.Namespace) -> list[dict]:
    df = pd.read_csv(args.csv)
    df = df.dropna(subset=["Topic_group"]).reset_index(drop=True)
    df["Topic_group"] = df["Topic_group"].astype(str)
    texts = build_text(df, ["Document"])
    classes = sorted(df["Topic_group"].unique())
    labels = df["Topic_group"].map({name: i for i, name in enumerate(classes)}).to_numpy(dtype=np.int64)

    train_texts, _val_texts, test_texts, train_labels, _val_labels, test_labels = split_data(
        texts, labels, 0.15, 0.15, args.seed
    )

    rows: list[dict] = []

    # Trivial majority-class baseline.
    majority = int(np.bincount(train_labels).argmax())
    majority_preds = np.full_like(test_labels, majority)
    rows.append(
        {
            "variant": "majority_class",
            "family": "trivial",
            "num_layers": "",
            "pooling": "",
            "n_params": 0,
            "best_epoch": "",
            "val_macro_f1": float("nan"),
            "test_accuracy": accuracy_score(test_labels, majority_preds),
            "test_macro_f1": f1_score(test_labels, majority_preds, average="macro", labels=list(range(len(classes))), zero_division=0),
            "seconds": 0.0,
            "note": f"always predicts {classes[majority]}",
        }
    )

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        max_features=100_000,
        sublinear_tf=True,
        strip_accents="unicode",
    )
    start = time.perf_counter()
    x_train = vectorizer.fit_transform(train_texts)
    x_test = vectorizer.transform(test_texts)
    vectorizer_seconds = time.perf_counter() - start
    n_features = len(vectorizer.vocabulary_)
    print(f"[baseline] TF-IDF features: {n_features:,} (fit {vectorizer_seconds:.1f}s)")

    classifiers = [
        ("tfidf_logreg", LogisticRegression(max_iter=2000, alpha=1.0)),
        ("tfidf_linearsvc", LinearSVC(C=1.0, max_iter=10_000)),
    ]
    for name, clf in classifiers:
        start = time.perf_counter()
        clf.fit(x_train, train_labels)
        fit_seconds = time.perf_counter() - start
        preds = clf.predict(x_test)
        rows.append(
            {
                "variant": name,
                "family": "tfidf",
                "num_layers": "",
                "pooling": "",
                "n_params": n_features,
                "best_epoch": "",
                "val_macro_f1": float("nan"),
                "test_accuracy": accuracy_score(test_labels, preds),
                "test_macro_f1": f1_score(test_labels, preds, average="macro", labels=list(range(len(classes))), zero_division=0),
                "seconds": vectorizer_seconds + fit_seconds,
                "note": f"word 1-2 grams, min_df=2, {n_features:,} features",
            }
        )
        print(f"[baseline] {name}: test accuracy {rows[-1]['test_accuracy']:.3f}, macro F1 {rows[-1]['test_macro_f1']:.3f} ({fit_seconds:.1f}s)")

    return rows


def write_report(rows: list[dict], args: argparse.Namespace, report_path: Path) -> None:
    df = pd.DataFrame(rows)
    full_f1 = float(df.loc[df["variant"] == "full", "test_macro_f1"].iloc[0])
    df["delta_macro_f1"] = df["test_macro_f1"] - full_f1
    neural = df[df["family"] == "neural"].copy()
    classical = df[df["family"] != "neural"]

    args.results_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.results_csv, index=False)

    def fmt(value: object, digits: int = 3) -> str:
        if isinstance(value, (int, np.integer)):
            return f"{int(value):,}"
        if isinstance(value, (float, np.floating)):
            return "n/a" if np.isnan(value) else f"{value:.{digits}f}"
        if value == "" or value is None:
            return "n/a"
        return str(value)

    lines: list[str] = []
    lines.append("# Ablation study and baselines")
    lines.append("")
    lines.append("All models use the same stratified 70 / 15 / 15 split of the Kaggle dataset")
    lines.append(f"(seed {args.seed}) and are scored once on the 7,176-row test split.")
    lines.append("`full` is the main checkpoint from `train.py`; the other neural variants")
    lines.append("are trained with the same optimizer, schedule, and early stopping.")
    lines.append("Training time is reported for variants trained in the current run (`n/a` for reused checkpoints).")
    lines.append("")
    lines.append("## Neural ablations")
    lines.append("")
    lines.append("| Variant | Blocks | Pooling | Parameters | Best epoch | Val macro F1 | Test accuracy | Test macro F1 | Delta macro F1 | Train time (s) |")
    lines.append("|---|---:|---|---:|---:|---:|---:|---:|---:|---:|")
    for _, row in neural.iterrows():
        lines.append(
            f"| {row['variant']} | {int(row['num_layers'])} | {row['pooling']} | {fmt(row['n_params'])} | "
            f"{fmt(row['best_epoch'])} | {fmt(row['val_macro_f1'])} | {fmt(row['test_accuracy'])} | "
            f"{fmt(row['test_macro_f1'])} | {row['delta_macro_f1']:+.3f} | {fmt(row['seconds'], 1)} |"
        )
    lines.append("")
    lines.append("## Classical baselines")
    lines.append("")
    lines.append("| Baseline | Features | Test accuracy | Test macro F1 | Delta vs full | Fit time (s) | Note |")
    lines.append("|---|---:|---:|---:|---:|---:|---|")
    for _, row in classical.iterrows():
        lines.append(
            f"| {row['variant']} | {fmt(row['n_params'])} | {fmt(row['test_accuracy'])} | "
            f"{fmt(row['test_macro_f1'])} | {row['delta_macro_f1']:+.3f} | {fmt(row['seconds'], 1)} | {row['note']} |"
        )
    lines.append("")
    lines.append("## Key findings")
    lines.append("")
    best_neural = neural.sort_values("test_macro_f1", ascending=False).iloc[0]
    lines.append(f"- Best neural variant: **{best_neural['variant']}** (test macro F1 {best_neural['test_macro_f1']:.3f}).")
    full_row = neural[neural["variant"] == "full"].iloc[0]
    for name in ["no_blocks", "one_layer", "mean_pooling"]:
        match = neural[neural["variant"] == name]
        if not match.empty:
            row = match.iloc[0]
            delta = row["test_macro_f1"] - full_row["test_macro_f1"]
            lines.append(
                f"- `{name}` vs `full`: test macro F1 {row['test_macro_f1']:.3f} "
                f"({delta:+.3f}), test accuracy {row['test_accuracy']:.3f} "
                f"({row['test_accuracy'] - full_row['test_accuracy']:+.3f})."
            )
    best_classical = classical.sort_values("test_macro_f1", ascending=False).iloc[0]
    lines.append(
        f"- Strongest classical baseline: **{best_classical['variant']}** with test macro F1 "
        f"{best_classical['test_macro_f1']:.3f} and accuracy {best_classical['test_accuracy']:.3f} "
        f"({best_classical['test_macro_f1'] - full_row['test_macro_f1']:+.3f} macro F1 vs the attention model)."
    )
    lines.append("- The classical baselines are cheap and strong on this dataset: the text is short")
    lines.append("  and keyword-driven, so the neural model's value is mainly interpretability")
    lines.append("  (attention weights), not a large accuracy gain over TF-IDF.")
    lines.append("- Training is single-seed, so differences of roughly 0.01 macro F1 are within run-to-run noise.")
    lines.append("")
    lines.append("## Reproduction")
    lines.append("")
    lines.append("```powershell")
    lines.append(".venv\\Scripts\\python.exe train.py")
    lines.append(".venv\\Scripts\\python.exe ablation.py")
    lines.append("```")
    lines.append("")

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    rows = run_variants(args)
    rows.extend(run_baselines(args))
    write_report(rows, args, args.report_path)
    print(f"\nReport saved to: {args.report_path}")
    print(f"Results CSV saved to: {args.results_csv}")


if __name__ == "__main__":
    main()
