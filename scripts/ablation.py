"""Run all proposed model training scripts and write the ablation comparison.

The proposed models each have a standalone training script under ``scripts/``:

    train_full_attention.py   full          2 attention blocks + attention pooling (main model)
    train_no_blocks.py        no_blocks     0 attention blocks + attention pooling
    train_one_layer.py        one_layer     1 attention block + attention pooling
    train_mean_pooling.py     mean_pooling  2 attention blocks + masked mean pooling
    train_tfidf_logreg.py     tfidf_logreg  TF-IDF (1-2 grams) + LogisticRegression
    train_tfidf_linearsvc.py  tfidf_linearsvc  TF-IDF (1-2 grams) + LinearSVC

This script invokes those scripts on the same IT Ticket Triage split (the
dataset's official template-disjoint train / validation / test split), reuses
existing result artifacts unless ``--force-retrain`` is passed, then builds
comparison tables and figures.

Outputs:
    reports/ablation.md
    reports/ablation.csv
    reports/model_comparison.{md,csv}
    reports/model_results/<model>.json
    reports/model_results/<model>_confusion.csv
    reports/figures/comparison_*.png
    reports/figures/confusion_<model>.png
    reports/figures/confusion_matrices_comparison.png

Examples (run from the repository root):
    python scripts/ablation.py
    python scripts/ablation.py --force-retrain --epochs 20 --device cuda
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import compare_models
from model_utils import (
    DEFAULT_CSV,
    FIGURES_DIR,
    MODEL_ORDER,
    MODEL_SPECS,
    REPORTS_DIR,
    RESULTS_DIR,
    SCRIPTS_DIR,
    PROJECT_ROOT,
    load_artifact,
    result_path,
)

DEFAULT_REPORT_PATH = REPORTS_DIR / "ablation.md"
DEFAULT_CSV_PATH = REPORTS_DIR / "ablation.csv"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV, help="IT Ticket Triage dataset CSV")
    parser.add_argument("--epochs", type=int, default=20, help="Max epochs for neural scripts")
    parser.add_argument("--device", default="auto", help="Device passed to neural scripts")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--report-path", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--results-csv", type=Path, default=DEFAULT_CSV_PATH)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--figures-dir", type=Path, default=FIGURES_DIR)
    parser.add_argument(
        "--force-retrain",
        action="store_true",
        help="Retrain all models even if result artifacts / fitted models already exist",
    )
    return parser.parse_args(argv)


def _run_script(cmd: list[str], label: str, timeout: float | None = None) -> None:
    print(f"[run] {label}: {' '.join(cmd)}")
    start = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )
    elapsed = time.perf_counter() - start
    if proc.returncode != 0:
        tail = "\n".join((proc.stdout + "\n" + proc.stderr).splitlines()[-30:])
        raise SystemExit(f"Training failed for {label!r}:\n{tail}")
    last_lines = [line for line in proc.stdout.splitlines() if line.strip()][-4:]
    for line in last_lines:
        print(f"    {line}")
    print(f"    elapsed {elapsed:.1f}s")


def ensure_model(key: str, args: argparse.Namespace) -> None:
    spec = MODEL_SPECS[key]
    artifact = result_path(key, args.results_dir)
    if artifact.exists() and not args.force_retrain:
        print(f"[skip] {key}: reusing result artifact {artifact}")
        return

    cmd = [
        sys.executable,
        str(SCRIPTS_DIR / spec["script"]),
        "--csv",
        str(args.csv),
        "--seed",
        str(args.seed),
        "--results-dir",
        str(args.results_dir),
        "--figures-dir",
        str(args.figures_dir),
    ]
    if spec["family"] == "neural":
        cmd.extend(["--epochs", str(args.epochs), "--device", args.device])
    save_path = Path(spec["save_path"])
    if save_path.exists() and not args.force_retrain:
        cmd.append("--skip-existing")
    _run_script(cmd, spec["display_name"])


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None or value == "":
        return "n/a"
    if isinstance(value, (int, np.integer)):
        return f"{int(value):,}"
    if isinstance(value, (float, np.floating)):
        if np.isnan(value):
            return "n/a"
        return f"{value:.{digits}f}"
    return str(value)


def build_rows(results_dir: Path) -> list[dict[str, Any]]:
    results = [load_artifact(key, results_dir) for key in MODEL_ORDER]
    full = next(result for result in results if result["key"] == "full")
    rows: list[dict[str, Any]] = []
    for result in results:
        rows.append(
            {
                "variant": result["key"],
                "display_name": result["display_name"],
                "family": result["family"],
                "training_script": f"scripts/{result['script']}",
                "num_layers": result.get("num_layers"),
                "pooling": result.get("pooling"),
                "n_params": result.get("n_params"),
                "best_epoch": result.get("best_epoch"),
                "val_macro_f1": result.get("val_macro_f1"),
                "n_test": result.get("n_test"),
                "test_accuracy": result["accuracy"],
                "test_macro_precision": result["macro_precision"],
                "test_macro_recall": result["macro_recall"],
                "test_macro_f1": result["macro_f1"],
                "test_weighted_f1": result["weighted_f1"],
                "delta_macro_f1": result["macro_f1"] - full["macro_f1"],
                "seconds": result.get("seconds"),
                "note": result.get("note", ""),
            }
        )
    return rows


def write_report(rows: list[dict[str, Any]], args: argparse.Namespace) -> None:
    df = pd.DataFrame(rows)
    neural = df[df["family"] == "neural"].copy()
    classical = df[df["family"] != "neural"].copy()
    full_f1 = float(df.loc[df["variant"] == "full", "test_macro_f1"].iloc[0])
    full_acc = float(df.loc[df["variant"] == "full", "test_accuracy"].iloc[0])
    n_test_values = df["n_test"].dropna()
    n_test = int(n_test_values.iloc[0]) if not n_test_values.empty else 0

    lines: list[str] = []
    lines.append("# Ablation study and baselines")
    lines.append("")
    lines.append(
        "All proposed models use the same IT Ticket Triage split (official "
        "template-disjoint train / validation / test split) and are scored once on the "
        f"{n_test:,}-row test split. Every model has its own standalone training script "
        "under `scripts/`; this report is produced by running them through "
        "`scripts/ablation.py` and comparing the saved result artifacts."
    )
    lines.append("")
    lines.append("## Neural ablations")
    lines.append("")
    lines.append(
        "| Variant | Training script | Blocks | Pooling | Parameters | Best epoch | "
        "Val macro F1 | Test accuracy | Test macro F1 | Delta macro F1 | "
        "Train time (s) |"
    )
    lines.append("|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|")
    for _, row in neural.iterrows():
        script = str(row["training_script"]).split("/")[-1]
        lines.append(
            f"| {row['variant']} | [`{script}`](../scripts/{script}) | "
            f"{int(row['num_layers'])} | {row['pooling']} | "
            f"{_fmt(row['n_params'])} | {_fmt(row['best_epoch'], 0)} | "
            f"{_fmt(row['val_macro_f1'])} | {_fmt(row['test_accuracy'])} | "
            f"{_fmt(row['test_macro_f1'])} | {row['delta_macro_f1']:+.3f} | "
            f"{_fmt(row['seconds'], 1)} |"
        )
    lines.append("")
    lines.append("## Classical baselines")
    lines.append("")
    lines.append(
        "| Baseline | Training script | Features / params | Test accuracy | "
        "Test macro F1 | Delta vs full | Fit time (s) | Note |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---|")
    for _, row in classical.iterrows():
        script = str(row["training_script"]).split("/")[-1]
        lines.append(
            f"| {row['variant']} | [`{script}`](../scripts/{script}) | "
            f"{_fmt(row['n_params'])} | {_fmt(row['test_accuracy'])} | "
            f"{_fmt(row['test_macro_f1'])} | {row['delta_macro_f1']:+.3f} | "
            f"{_fmt(row['seconds'], 1)} | {row['note']} |"
        )
    lines.append("")
    lines.append("`n/a` training time means an existing checkpoint / fitted model was reused.")
    lines.append("")

    lines.append("## Key findings")
    lines.append("")
    best_neural = neural.sort_values("test_macro_f1", ascending=False).iloc[0]
    lines.append(
        f"- Best neural variant: **{best_neural['variant']}** "
        f"(test macro F1 {best_neural['test_macro_f1']:.3f})."
    )
    full_row = neural[neural["variant"] == "full"].iloc[0]
    for name in ["no_blocks", "one_layer", "mean_pooling"]:
        match = neural[neural["variant"] == name]
        if not match.empty:
            row = match.iloc[0]
            lines.append(
                f"- `{name}` vs `full`: test macro F1 {row['test_macro_f1']:.3f} "
                f"({row['test_macro_f1'] - full_f1:+.3f}), test accuracy "
                f"{row['test_accuracy']:.3f} "
                f"({row['test_accuracy'] - full_acc:+.3f})."
            )
    best_classical = classical.sort_values("test_macro_f1", ascending=False).iloc[0]
    lines.append(
        f"- Strongest non-neural baseline: **{best_classical['variant']}** with test "
        f"macro F1 {best_classical['test_macro_f1']:.3f} and accuracy "
        f"{best_classical['test_accuracy']:.3f} "
        f"({best_classical['test_macro_f1'] - full_f1:+.3f} macro F1 vs full)."
    )
    lines.append(
        "- The classical baselines are cheap and strong on this dataset: the text is "
        "short and keyword-driven, so the neural model's value is mainly "
        "interpretability (attention weights), not a large accuracy gain over TF-IDF."
    )
    lines.append(
        "- Training is single-seed, so differences of roughly 0.01 macro F1 are "
        "within run-to-run noise."
    )
    lines.append("")

    lines.append("## Comparison figures")
    lines.append("")
    lines.append("### Metrics across models")
    lines.append("")
    lines.append("![Comparison across metrics](figures/comparison_metrics.png)")
    lines.append("")
    lines.append(
        "Per-metric comparison figures: "
        + " | ".join(
            f"[{title}](figures/comparison_{metric_key}.png)"
            for metric_key, title in compare_models.COMPARISON_METRICS
        )
    )
    lines.append("")
    lines.append("### Confusion matrices")
    lines.append("")
    lines.append(
        "Each model has its own confusion-matrix figure (counts + row-normalized "
        "matrix) under `reports/figures/confusion_<variant>.png`, plus the combined "
        "comparison below."
    )
    lines.append("")
    lines.append(
        "![Confusion matrix comparison](figures/confusion_matrices_comparison.png)"
    )
    lines.append("")
    lines.append("| Variant | Test accuracy | Test macro F1 | Per-model confusion figure |")
    lines.append("|---|---:|---:|---|")
    for _, row in df.iterrows():
        variant = row["variant"]
        lines.append(
            f"| {variant} | {_fmt(row['test_accuracy'])} | "
            f"{_fmt(row['test_macro_f1'])} | "
            f"[`confusion_{variant}.png`](figures/confusion_{variant}.png) |"
        )
    lines.append("")
    lines.append("### Per-class F1")
    lines.append("")
    lines.append("![Per-class F1 comparison](figures/comparison_per_class_f1.png)")
    lines.append("")
    lines.append(
        "The standalone comparison report is in "
        "[`reports/model_comparison.md`](model_comparison.md)."
    )
    lines.append("")

    lines.append("## Reproduction")
    lines.append("")
    lines.append("```powershell")
    for key in MODEL_ORDER:
        lines.append(
            f".venv\\Scripts\\python.exe scripts\\{MODEL_SPECS[key]['script']}"
        )
    lines.append(".venv\\Scripts\\python.exe scripts\\ablation.py")
    lines.append(".venv\\Scripts\\python.exe scripts\\compare_models.py")
    lines.append("```")
    lines.append("")

    args.report_path.parent.mkdir(parents=True, exist_ok=True)
    args.report_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    for key in MODEL_ORDER:
        ensure_model(key, args)

    results = compare_models.generate_comparison(
        results_dir=args.results_dir,
        figures_dir=args.figures_dir,
        csv_path=REPORTS_DIR / "model_comparison.csv",
        report_path=REPORTS_DIR / "model_comparison.md",
        require_all=True,
    )

    rows = build_rows(args.results_dir)
    args.results_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.results_csv, index=False)
    write_report(rows, args)
    print(f"\nAblation report saved to: {args.report_path}")
    print(f"Ablation CSV saved to: {args.results_csv}")
    print(f"Comparison report saved to: {REPORTS_DIR / 'model_comparison.md'}")
    print(f"Models compared: {', '.join(result['key'] for result in results)}")


if __name__ == "__main__":
    main()
