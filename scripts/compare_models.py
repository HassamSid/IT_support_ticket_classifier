"""Compare all proposed models and build per-metric / confusion-matrix figures.

Reads the artifacts written by the per-model training scripts
(`reports/model_results/<model>.json`) and produces:

    reports/model_comparison.csv
    reports/model_comparison.md
    reports/figures/comparison_<metric>.png   (one bar figure per metric)
    reports/figures/comparison_metrics.png    (all metrics in one figure)
    reports/figures/comparison_per_class_f1.png
    reports/figures/confusion_matrices_comparison.png

Per-model confusion figures (`reports/figures/confusion_<model>.png`) are
written by the individual training scripts.

Examples (run from the repository root):
    python scripts/compare_models.py
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from model_utils import (
    COMPARISON_METRICS,
    FAMILY_COLORS,
    FIGURES_DIR,
    MODEL_ORDER,
    MODEL_SPECS,
    REPORTS_DIR,
    RESULTS_DIR,
    confusion_figure_path,
    load_artifact,
    result_path,
)

DEFAULT_CSV_PATH = REPORTS_DIR / "model_comparison.csv"
DEFAULT_REPORT_PATH = REPORTS_DIR / "model_comparison.md"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--figures-dir", type=Path, default=FIGURES_DIR)
    parser.add_argument("--csv-path", type=Path, default=DEFAULT_CSV_PATH)
    parser.add_argument("--report-path", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument(
        "--allow-missing",
        action="store_true",
        help="Build comparison from whatever model artifacts already exist",
    )
    return parser.parse_args(argv)


def load_results(results_dir: Path, require_all: bool = True) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    missing: list[str] = []
    for key in MODEL_ORDER:
        path = result_path(key, results_dir)
        if path.exists():
            results.append(load_artifact(key, results_dir))
        else:
            missing.append(key)
    if missing and require_all:
        scripts = ", ".join(MODEL_SPECS[key]["script"] for key in missing)
        raise SystemExit(
            "Missing model result artifact(s): "
            + ", ".join(missing)
            + f". Run the matching training script(s) first: {scripts}"
        )
    if not results:
        raise SystemExit(f"No model result artifacts found under {results_dir}")
    if missing:
        print(f"[warn] missing model artifacts (skipped): {', '.join(missing)}")
    return results


def result_to_row(result: dict[str, Any]) -> dict[str, Any]:
    return {
        "model": result["key"],
        "display_name": result["display_name"],
        "family": result["family"],
        "training_script": f"scripts/{result['script']}",
        "num_layers": result.get("num_layers"),
        "pooling": result.get("pooling"),
        "n_params": result.get("n_params"),
        "best_epoch": result.get("best_epoch"),
        "val_accuracy": result.get("val_accuracy"),
        "val_macro_f1": result.get("val_macro_f1"),
        "test_accuracy": result["accuracy"],
        "test_macro_precision": result["macro_precision"],
        "test_macro_recall": result["macro_recall"],
        "test_macro_f1": result["macro_f1"],
        "test_weighted_f1": result["weighted_f1"],
        "test_loss": result.get("test_loss"),
        "seconds": result.get("seconds"),
        "note": result.get("note", ""),
        "confusion_figure": f"reports/figures/confusion_{result['key']}.png",
    }


def _style_axis(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", alpha=0.25)
    ax.set_axisbelow(True)


def _bar_panel(
    ax: plt.Axes,
    results: list[dict[str, Any]],
    metric_key: str,
    title: str,
    annotate_size: float = 8.0,
) -> None:
    names = [result["display_name"] for result in results]
    values = [float(result[metric_key]) for result in results]
    colors = [FAMILY_COLORS.get(result["family"], "#555555") for result in results]
    positions = np.arange(len(results))
    ax.barh(positions, values, color=colors, alpha=0.9)
    ax.set_yticks(positions)
    ax.set_yticklabels(names, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("Score")
    ax.set_title(title, fontsize=11)
    _style_axis(ax)
    for position, value in zip(positions, values):
        ax.text(
            min(value + 0.015, 0.99),
            position,
            f"{value:.3f}",
            va="center",
            ha="left",
            fontsize=annotate_size,
        )


def _test_count(results: list[dict[str, Any]]) -> int:
    counts = [int(result["n_test"]) for result in results if result.get("n_test") is not None]
    return max(counts) if counts else 0


def plot_metric_figures(results: list[dict[str, Any]], figures_dir: Path) -> None:
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)

    for metric_key, title in COMPARISON_METRICS:
        fig, ax = plt.subplots(figsize=(9.5, 4.8))
        _bar_panel(ax, results, metric_key, title)
        fig.tight_layout()
        fig.savefig(figures_dir / f"comparison_{metric_key}.png", dpi=160, bbox_inches="tight")
        plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(16, 9.5))
    axes_flat = axes.ravel()
    for ax, (metric_key, title) in zip(axes_flat, COMPARISON_METRICS):
        _bar_panel(ax, results, metric_key, title, annotate_size=7.2)
    axes_flat[-1].axis("off")
    family_handles = [
        plt.Rectangle((0, 0), 1, 1, color=color, label=label)
        for label, color in [
            ("Neural variants", FAMILY_COLORS["neural"]),
            ("TF-IDF baselines", FAMILY_COLORS["tfidf"]),
        ]
    ]
    fig.legend(handles=family_handles, loc="lower right", ncol=3, frameon=False, fontsize=9)
    n_test = _test_count(results)
    fig.suptitle(
        f"Model comparison on the IT Ticket Triage test split ({n_test:,} tickets)",
        fontsize=14,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(figures_dir / "comparison_metrics.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_per_class_f1(results: list[dict[str, Any]], figures_dir: Path) -> None:
    classes: list[str] = results[0]["classes"]
    matrix = np.array(
        [[entry["f1"] for entry in result["per_class"]] for result in results],
        dtype=float,
    )
    row_labels = [result["display_name"] for result in results]

    fig, ax = plt.subplots(
        figsize=(max(11, 1.35 * len(classes) + 4), max(5, 0.65 * len(results) + 2.5))
    )
    image = ax.imshow(matrix, cmap="YlGnBu", vmin=0.0, vmax=1.0, aspect="auto")
    ax.set_xticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=35, ha="right", fontsize=9)
    ax.set_yticks(range(len(results)))
    ax.set_yticklabels(row_labels, fontsize=9)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value = matrix[i, j]
            ax.text(
                j,
                i,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=8,
                color="white" if value > 0.6 else "black",
            )
    ax.set_title("Per-class F1 by model (IT Ticket Triage test split)", fontsize=12)
    fig.colorbar(image, ax=ax, fraction=0.025, pad=0.02, label="F1")
    fig.tight_layout()
    fig.savefig(figures_dir / "comparison_per_class_f1.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_grid(results: list[dict[str, Any]], figures_dir: Path) -> None:
    n_models = len(results)
    ncols = 2
    nrows = int(np.ceil(n_models / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(14, 6.2 * nrows))
    axes_flat = np.atleast_1d(axes).ravel()

    for ax, result in zip(axes_flat, results):
        classes: list[str] = result["classes"]
        matrix = np.asarray(result["confusion_matrix"], dtype=float)
        normalized = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1.0)
        ax.imshow(normalized, cmap="Blues", vmin=0.0, vmax=1.0)
        ax.set_title(
            f"{result['display_name']}\n"
            f"accuracy {result['accuracy']:.3f} | macro F1 {result['macro_f1']:.3f}",
            fontsize=10,
        )
        ax.set_xticks(range(len(classes)))
        ax.set_xticklabels(classes, rotation=45, ha="right", fontsize=6.5)
        ax.set_yticks(range(len(classes)))
        ax.set_yticklabels(classes, fontsize=6.5)
        ax.set_xlabel("Predicted", fontsize=8)
        ax.set_ylabel("True", fontsize=8)
        for i in range(normalized.shape[0]):
            for j in range(normalized.shape[1]):
                value = normalized[i, j]
                if value >= 0.005:
                    ax.text(
                        j,
                        i,
                        f"{value:.2f}",
                        ha="center",
                        va="center",
                        fontsize=6,
                        color="white" if value > 0.55 else "black",
                    )

    for ax in axes_flat[n_models:]:
        ax.axis("off")

    fig.suptitle(
        "Confusion matrix comparison (row-normalized; true class per row)",
        fontsize=14,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(
        figures_dir / "confusion_matrices_comparison.png",
        dpi=150,
        bbox_inches="tight",
    )
    plt.close(fig)


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None or value == "":
        return "n/a"
    if isinstance(value, (int, np.integer)):
        return f"{int(value):,}"
    if isinstance(value, (float, np.floating)):
        if np.isnan(value):
            return "n/a"
        return f"{float(value):.{digits}f}"
    return str(value)


def write_report(
    results: list[dict[str, Any]],
    report_path: Path,
    show_figures: bool = True,
) -> None:
    rows = [result_to_row(result) for result in results]
    n_test = _test_count(results)
    lines: list[str] = []
    lines.append("# Proposed model comparison")
    lines.append("")
    lines.append(
        "All models use the same IT Ticket Triage split (official template-disjoint "
        f"train / validation / test split) and are scored once on the {n_test:,}-ticket "
        "test split. Each model has its own training script under `scripts/`."
    )
    lines.append("")
    lines.append("## Test metrics")
    lines.append("")
    lines.append(
        "| Model | Training script | Parameters / features | Best epoch | "
        "Test accuracy | Macro precision | Macro recall | Macro F1 | Weighted F1 | "
        "Train time (s) |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for row in rows:
        lines.append(
            f"| {row['display_name']} | "
            f"[`scripts/{row['training_script'].split('/')[-1]}`]"
            f"(../scripts/{row['training_script'].split('/')[-1]}) | "
            f"{_fmt(row['n_params'])} | {_fmt(row['best_epoch'])} | "
            f"{_fmt(row['test_accuracy'])} | {_fmt(row['test_macro_precision'])} | "
            f"{_fmt(row['test_macro_recall'])} | {_fmt(row['test_macro_f1'])} | "
            f"{_fmt(row['test_weighted_f1'])} | {_fmt(row['seconds'], 1)} |"
        )
    lines.append("")
    lines.append("Notes:")
    lines.append("- `n/a` training time means an existing checkpoint or fitted model was reused.")
    lines.append(
        "- TF-IDF rows report the number of vectorizer features in the parameters column."
    )
    lines.append("")

    if show_figures:
        lines.append("## Comparison figures")
        lines.append("")
        lines.append("### Metrics")
        lines.append("")
        lines.append("![Comparison across metrics](figures/comparison_metrics.png)")
        lines.append("")
        lines.append("Per-metric figures: " + " | ".join(
            f"[{title}](figures/comparison_{metric_key}.png)"
            for metric_key, title in COMPARISON_METRICS
        ))
        lines.append("")
        lines.append("### Confusion matrices")
        lines.append("")
        lines.append(
            "Each model's own (raw + row-normalized) confusion matrix is saved as "
            "`reports/figures/confusion_<model>.png`; the combined row-normalized "
            "comparison is below."
        )
        lines.append("")
        lines.append(
            "![Confusion matrix comparison](figures/confusion_matrices_comparison.png)"
        )
        lines.append("")
        lines.append("| Model | Accuracy | Macro F1 | Per-model confusion figure |")
        lines.append("|---|---:|---:|---|")
        for row in rows:
            model = row["model"]
            lines.append(
                f"| {row['display_name']} | {_fmt(row['test_accuracy'])} | "
                f"{_fmt(row['test_macro_f1'])} | "
                f"[`confusion_{model}.png`](figures/confusion_{model}.png) |"
            )
        lines.append("")
        lines.append("### Per-class F1")
        lines.append("")
        lines.append("![Per-class F1 comparison](figures/comparison_per_class_f1.png)")
        lines.append("")

    lines.append("## Reproduction")
    lines.append("")
    lines.append("```powershell")
    for spec in MODEL_SPECS.values():
        lines.append(f".venv\\Scripts\\python.exe scripts\\{spec['script']}")
    lines.append(".venv\\Scripts\\python.exe scripts\\compare_models.py")
    lines.append("```")
    lines.append("")
    lines.append(
        "Training is single-seed, so differences of roughly 0.01 macro F1 are "
        "within run-to-run noise."
    )
    lines.append("")

    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def generate_comparison(
    results_dir: Path = RESULTS_DIR,
    figures_dir: Path = FIGURES_DIR,
    csv_path: Path = DEFAULT_CSV_PATH,
    report_path: Path = DEFAULT_REPORT_PATH,
    require_all: bool = True,
    write_markdown: bool = True,
) -> list[dict[str, Any]]:
    results = load_results(results_dir, require_all=require_all)
    rows = [result_to_row(result) for result in results]

    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    figures_dir = Path(figures_dir)
    plot_metric_figures(results, figures_dir)
    plot_per_class_f1(results, figures_dir)
    plot_confusion_grid(results, figures_dir)

    if write_markdown:
        write_report(results, report_path)

    print(f"Comparison CSV saved to: {csv_path}")
    if write_markdown:
        print(f"Comparison report saved to: {report_path}")
    print(f"Comparison figures saved to: {figures_dir}")
    return results


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    generate_comparison(
        results_dir=args.results_dir,
        figures_dir=args.figures_dir,
        csv_path=args.csv_path,
        report_path=args.report_path,
        require_all=not args.allow_missing,
    )


if __name__ == "__main__":
    main()
