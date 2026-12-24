"""Calibration and abstention analysis for the ticket classifier.

Two questions are answered:

1. In-domain (IT Ticket Triage test split): how well do softmax confidences
   match accuracy (ECE, reliability diagram), and what happens to accuracy and
   coverage when low-confidence predictions are rejected?
2. Under distribution shift (Zenodo real tickets): does the same confidence
   threshold still mean the same thing? Raw 8-class confidence is compared
   with accuracy after mapping each Zenodo queue to a model class on all 657 tickets.

Outputs:
    reports/abstention.md
    reports/abstention_thresholds.csv
    reports/figures/abstention.png

Examples:
    python scripts/abstention.py
    python scripts/abstention.py --checkpoint models/it_ticket_triage_attention.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from evaluate import (
    ZENODO_TO_MODEL,
    coverage_stats,
    display_path,
    load_model,
    predict_proba,
)
from train import (
    DEFAULT_CSV,
    DEFAULT_SAVE_PATH,
    DEFAULT_SPLIT_COL,
    PROJECT_ROOT,
    load_training_frame,
    resolve_device,
    split_data,
)

DEFAULT_DATA_DIR = PROJECT_ROOT / "dataset"
DEFAULT_REPORT_PATH = PROJECT_ROOT / "reports" / "abstention.md"
DEFAULT_THRESHOLDS_CSV = PROJECT_ROOT / "reports" / "abstention_thresholds.csv"
DEFAULT_FIGURE_PATH = PROJECT_ROOT / "reports" / "figures" / "abstention.png"

IN_DOMAIN_THRESHOLDS = [0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]
ZENODO_THRESHOLDS = [0.0, 0.5, 0.6, 0.7, 0.8, 0.9]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV, help="IT Ticket Triage dataset CSV")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_SAVE_PATH)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="Folder with Zenodo X_test.csv / y_test.csv")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bins", type=int, default=15, help="Number of equal-width confidence bins for ECE")
    parser.add_argument("--report-path", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--thresholds-csv", type=Path, default=DEFAULT_THRESHOLDS_CSV)
    parser.add_argument("--figure-path", type=Path, default=DEFAULT_FIGURE_PATH)
    return parser.parse_args()


def calibration_bins(
    confidences: np.ndarray, correct: np.ndarray, n_bins: int = 15
) -> tuple[float, list[dict]]:
    """Equal-width confidence bins, accuracy/confidence per bin, and ECE."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_indices = np.clip(np.digitize(confidences, edges[1:-1], right=False), 0, n_bins - 1)
    rows: list[dict] = []
    ece = 0.0
    for b in range(n_bins):
        mask = bin_indices == b
        count = int(mask.sum())
        if count == 0:
            rows.append(
                {
                    "bin": b,
                    "lower": float(edges[b]),
                    "upper": float(edges[b + 1]),
                    "count": 0,
                    "mean_confidence": float("nan"),
                    "accuracy": float("nan"),
                    "gap": float("nan"),
                }
            )
            continue
        mean_conf = float(confidences[mask].mean())
        acc = float(correct[mask].mean())
        ece += count / len(confidences) * abs(acc - mean_conf)
        rows.append(
            {
                "bin": b,
                "lower": float(edges[b]),
                "upper": float(edges[b + 1]),
                "count": count,
                "mean_confidence": mean_conf,
                "accuracy": acc,
                "gap": acc - mean_conf,
            }
        )
    return float(ece), rows


def threshold_table(
    confidences: np.ndarray,
    correct: np.ndarray,
    labels: np.ndarray,
    preds: np.ndarray,
    thresholds: list[float],
    num_classes: int,
) -> list[dict]:
    rows: list[dict] = []
    total_errors = int((~correct).sum())
    for threshold in thresholds:
        accepted = confidences >= threshold
        coverage = float(accepted.mean())
        if accepted.any():
            selective_accuracy = float(correct[accepted].mean())
            selective_macro_f1 = float(
                f1_score(
                    labels[accepted],
                    preds[accepted],
                    labels=list(range(num_classes)),
                    average="macro",
                    zero_division=0,
                )
            )
            mean_confidence = float(confidences[accepted].mean())
        else:
            selective_accuracy = float("nan")
            selective_macro_f1 = float("nan")
            mean_confidence = float("nan")
        accepted_errors = int((accepted & ~correct).sum())
        rejected_errors = int((~accepted & ~correct).sum())
        error_capture_rate = float(rejected_errors / total_errors) if total_errors else float("nan")
        rows.append(
            {
                "threshold": threshold,
                "accepted": int(accepted.sum()),
                "coverage": coverage,
                "selective_accuracy": selective_accuracy,
                "selective_macro_f1": selective_macro_f1,
                "mean_confidence": mean_confidence,
                "accepted_errors": accepted_errors,
                "error_capture_rate": error_capture_rate,
            }
        )
    return rows


def fmt_pct(value: float) -> str:
    return "n/a" if not np.isfinite(value) else f"{value:.1%}"


def fmt_score(value: float, digits: int = 3) -> str:
    return "n/a" if not np.isfinite(value) else f"{value:.{digits}f}"


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    model, config, checkpoint = load_model(args.checkpoint, device)
    vocab: dict[str, int] = config["vocab"]
    max_len: int = config["max_len"]
    classes: list[str] = config["classes"]

    # ------------------------------------------------------------------
    # In-domain: IT Ticket Triage test split
    # ------------------------------------------------------------------
    target_col = config["target_col"]
    df, texts, _labels, _classes, split_values = load_training_frame(
        args.csv,
        target_col,
        config["text_cols"],
        config.get("split_col", DEFAULT_SPLIT_COL),
    )
    class_to_idx = {name: i for i, name in enumerate(classes)}
    labels_all_series = df[target_col].map(class_to_idx)
    if labels_all_series.isna().any():
        unknown = sorted(df.loc[labels_all_series.isna(), target_col].unique().tolist())
        raise SystemExit(f"Found labels not seen in checkpoint classes: {unknown}")
    labels_all = labels_all_series.to_numpy(dtype=np.int64)
    _train_texts, _val_texts, test_texts, _train_labels, _val_labels, test_labels = split_data(
        texts, labels_all, 0.15, 0.15, args.seed, splits=split_values
    )
    split_source = (
        "official dataset split"
        if split_values is not None
        else f"stratified 70/15/15 split, seed {args.seed}"
    )

    probs = predict_proba(model, test_texts.tolist(), vocab, max_len, device, args.batch_size)
    preds = probs.argmax(axis=1)
    confidences = probs.max(axis=1)
    correct = preds == test_labels
    accuracy = float(correct.mean())

    ece, bins = calibration_bins(confidences, correct, args.bins)
    in_domain_thresholds = threshold_table(
        confidences, correct, test_labels, preds, IN_DOMAIN_THRESHOLDS, len(classes)
    )

    # ------------------------------------------------------------------
    # External: Zenodo real tickets, mapped directly to model classes
    # ------------------------------------------------------------------
    x_test = pd.read_csv(args.data_dir / "X_test.csv")
    y_test = pd.read_csv(args.data_dir / "y_test.csv")
    zen = x_test.merge(y_test, on="id", how="inner")
    zen["text"] = zen["text"].fillna("").astype(str)
    zen["category_truth"] = zen["category_truth"].astype(str).str.strip()
    zen["true_label"] = zen["category_truth"].map(ZENODO_TO_MODEL)
    if zen["true_label"].isna().any():
        missing = sorted(zen.loc[zen["true_label"].isna(), "category_truth"].unique().tolist())
        raise SystemExit(f"Zenodo queues missing from ZENODO_TO_MODEL: {missing}")

    zen_probs = predict_proba(model, zen["text"].tolist(), vocab, max_len, device, args.batch_size)
    zen_preds = zen_probs.argmax(axis=1)
    zen_conf = zen_probs.max(axis=1)
    mapped_labels = zen["true_label"].map(class_to_idx).to_numpy(dtype=np.int64)
    mapped_correct = zen_preds == mapped_labels
    mapped_accuracy = float(mapped_correct.mean())
    zen_mean_conf = float(zen_conf.mean())
    zen_overconfidence = zen_mean_conf - mapped_accuracy
    zen_ece, zen_bins = calibration_bins(zen_conf, mapped_correct, args.bins)
    zen_thresholds = threshold_table(
        zen_conf, mapped_correct, mapped_labels, zen_preds, ZENODO_THRESHOLDS, len(classes)
    )
    vocab_stats = coverage_stats(zen["text"].tolist(), vocab)

    # ------------------------------------------------------------------
    # Outputs: threshold CSV
    # ------------------------------------------------------------------
    table_rows: list[dict] = []
    for row in in_domain_thresholds:
        table_rows.append({"dataset": "it_ticket_triage_test", **row})
    for row in zen_thresholds:
        table_rows.append({"dataset": "zenodo_mapped", **row})
    thresholds_df = pd.DataFrame(table_rows)
    args.thresholds_csv.parent.mkdir(parents=True, exist_ok=True)
    thresholds_df.to_csv(args.thresholds_csv, index=False)

    # ------------------------------------------------------------------
    # Figure: reliability diagram + coverage/selective accuracy curve
    # ------------------------------------------------------------------
    args.figure_path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.0))

    valid_bins = [b for b in bins if b["count"] > 0]
    centers = np.array([(b["lower"] + b["upper"]) / 2 for b in valid_bins])
    accs = np.array([b["accuracy"] for b in valid_bins])
    mean_confs = np.array([b["mean_confidence"] for b in valid_bins])
    counts = np.array([b["count"] for b in valid_bins], dtype=float)
    widths = 1.0 / args.bins * 0.85

    ax1.bar(centers, accs, width=widths, color="#2563eb", alpha=0.8, label="Accuracy per bin")
    ax1.plot([0, 1], [0, 1], linestyle="--", color="#6b7280", label="Perfect calibration")
    ax1.scatter(mean_confs, accs, color="#dc2626", zorder=3, s=26, label="Bin mean confidence vs accuracy")
    for center, acc, count in zip(centers, accs, counts):
        if count / counts.sum() >= 0.02:
            ax1.annotate(f"n={int(count)}", (center, acc), fontsize=7, ha="center", va="bottom",
                         xytext=(0, 3), textcoords="offset points", color="#111827")
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1.02)
    ax1.set_xlabel("Predicted confidence (softmax)")
    ax1.set_ylabel("Accuracy")
    ax1.set_title(f"Reliability diagram - IT Ticket Triage test (ECE = {ece:.3f})")
    ax1.grid(alpha=0.3)
    ax1.legend(frameon=False, fontsize=8, loc="upper left")

    curve = sorted(in_domain_thresholds, key=lambda row: row["coverage"])
    xs = [row["coverage"] for row in curve]
    ys = [row["selective_accuracy"] for row in curve]
    finite_ys = [value for value in ys if np.isfinite(value)]
    ax2.plot(xs, ys, marker="o", color="#2563eb", label="Selective accuracy")
    ax2.axhline(accuracy, linestyle="--", color="#6b7280", label=f"All-ticket accuracy ({accuracy:.3f})")
    for row in curve:
        if row["threshold"] in (0.5, 0.7, 0.9, 0.95) and np.isfinite(row["selective_accuracy"]):
            ax2.annotate(f"t={row['threshold']:.2f}", (row["coverage"], row["selective_accuracy"]),
                         fontsize=7, xytext=(4, 4), textcoords="offset points")
    ax2.set_xlim(0, 1.02)
    y_low = min(finite_ys) if finite_ys else 0.0
    ax2.set_ylim(max(0.0, y_low - 0.02), 1.0)
    ax2.set_xlabel("Coverage (share of tickets accepted)")
    ax2.set_ylabel("Accuracy on accepted tickets")
    ax2.set_title("Abstention curve - IT Ticket Triage test")
    ax2.grid(alpha=0.3)
    ax2.legend(frameon=False, fontsize=8, loc="lower left")

    fig.tight_layout()
    fig.savefig(args.figure_path, dpi=160)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Markdown report
    # ------------------------------------------------------------------
    lines: list[str] = []
    lines.append("# Calibration and abstention analysis")
    lines.append("")
    lines.append(f"- Checkpoint: `{display_path(args.checkpoint)}`")
    lines.append(f"- In-domain test split: {len(test_labels):,} IT Ticket Triage tickets ({split_source})")
    lines.append(f"- External set: Zenodo test split, {len(zen)} of {len(zen)} tickets mapped directly to model classes")
    lines.append(f"- Device: `{device}`")
    lines.append("")
    lines.append("## In-domain calibration (IT Ticket Triage test)")
    lines.append("")
    lines.append(f"- Accuracy: **{accuracy:.3f}**")
    lines.append(f"- Mean top-1 confidence: **{float(confidences.mean()):.3f}**")
    lines.append(
        f"- Mean-confidence gap (mean confidence - accuracy): **{float(confidences.mean()) - accuracy:+.3f}**"
    )
    lines.append(f"- Expected Calibration Error ({args.bins} equal-width bins): **{ece:.3f}**")
    lines.append("")
    lines.append("| Confidence bin | Count | Mean confidence | Accuracy | Gap (acc - conf) |")
    lines.append("|---|---:|---:|---:|---:|")
    for b in bins:
        if b["count"] == 0:
            lines.append(f"| [{b['lower']:.2f}, {b['upper']:.2f}) | 0 | n/a | n/a | n/a |")
        else:
            lines.append(
                f"| [{b['lower']:.2f}, {b['upper']:.2f}) | {b['count']:,} | "
                f"{b['mean_confidence']:.3f} | {b['accuracy']:.3f} | {b['gap']:+.3f} |"
            )
    lines.append("")
    lines.append("## Abstention thresholds (IT Ticket Triage test)")
    lines.append("")
    lines.append("| Threshold | Accepted | Coverage | Selective accuracy | Selective macro F1 | Mean confidence | Errors accepted | Share of errors rejected |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|")
    for row in in_domain_thresholds:
        lines.append(
            f"| {row['threshold']:.2f} | {row['accepted']:,} | {row['coverage']:.2%} | "
            f"{fmt_score(row['selective_accuracy'])} | {fmt_score(row['selective_macro_f1'])} | "
            f"{fmt_score(row['mean_confidence'])} | {row['accepted_errors']:,} | "
            f"{fmt_pct(row['error_capture_rate'])} |"
        )
    lines.append("")
    lines.append("![Reliability and abstention curves](figures/abstention.png)")
    lines.append("")
    lines.append("## Calibration under distribution shift (Zenodo real tickets)")
    lines.append("")
    lines.append(
        f"- Raw {len(classes)}-class accuracy on the {len(zen)} mapped tickets: **{mapped_accuracy:.3f}**"
    )
    lines.append(f"- Mean top-1 confidence: **{zen_mean_conf:.3f}**")
    lines.append(f"- Mean-confidence gap: **{zen_overconfidence:+.3f}**")
    lines.append(f"- Expected Calibration Error on raw predictions ({args.bins} bins): **{zen_ece:.3f}**")
    lines.append(
        f"- Predictions are direct argmax over the {len(classes)} IT Ticket Triage classes; "
        "no bucketing or probability renormalisation is applied."
    )
    lines.append(
        f"- Token coverage of the Zenodo test text by the training vocabulary: {vocab_stats['token_coverage']:.1%} "
        f"(OOV {1 - vocab_stats['token_coverage']:.1%})."
    )
    lines.append("")
    lines.append("### Zenodo reliability bins")
    lines.append("")
    lines.append("| Confidence bin | Count | Mean confidence | Accuracy | Gap (acc - conf) |")
    lines.append("|---|---:|---:|---:|---:|")
    for b in zen_bins:
        if b["count"] == 0:
            lines.append(f"| [{b['lower']:.2f}, {b['upper']:.2f}) | 0 | n/a | n/a | n/a |")
        else:
            lines.append(
                f"| [{b['lower']:.2f}, {b['upper']:.2f}) | {b['count']:,} | "
                f"{b['mean_confidence']:.3f} | {b['accuracy']:.3f} | {b['gap']:+.3f} |"
            )
    lines.append("")
    lines.append("### Zenodo abstention thresholds")
    lines.append("")
    lines.append("| Threshold | Accepted | Coverage | Accuracy on accepted | Mean confidence | Errors accepted | Share of errors rejected |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|")
    for row in zen_thresholds:
        lines.append(
            f"| {row['threshold']:.2f} | {row['accepted']:,} | {row['coverage']:.2%} | "
            f"{fmt_score(row['selective_accuracy'])} | {fmt_score(row['mean_confidence'])} | "
            f"{row['accepted_errors']:,} | {fmt_pct(row['error_capture_rate'])} |"
        )
    lines.append("")

    t70 = next(row for row in in_domain_thresholds if row["threshold"] == 0.70)
    t90 = next(row for row in in_domain_thresholds if row["threshold"] == 0.90)
    z70 = next(row for row in zen_thresholds if row["threshold"] == 0.70)
    z90 = next(row for row in zen_thresholds if row["threshold"] == 0.90)
    lines.append("## Key findings")
    lines.append("")
    in_domain_gap = float(confidences.mean()) - accuracy
    gap_phrase = "overconfidence" if in_domain_gap > 0 else "underconfidence"
    lines.append(
        f"- On the IT Ticket Triage test split the model is reasonably well calibrated overall (ECE {ece:.3f}), "
        f"with a small {gap_phrase} gap of {in_domain_gap:+.3f}. "
        "The low-confidence bins are small, so the ECE is driven by the high-confidence bins "
        "where most predictions live."
    )
    lines.append(
        f"- Rejecting predictions below 0.70 keeps {t70['coverage']:.1%} of tickets at "
        f"{t70['selective_accuracy']:.1%} accuracy and rejects {fmt_pct(t70['error_capture_rate'])} of all errors; "
        f"a 0.90 threshold keeps {t90['coverage']:.1%} of tickets at {t90['selective_accuracy']:.1%} accuracy."
    )
    lines.append(
        f"- On real Zenodo tickets the raw {len(classes)}-class predictions are much more overconfident "
        f"({zen_overconfidence:+.3f} gap, ECE {zen_ece:.3f}). At a 0.70 threshold, coverage is "
        f"{z70['coverage']:.1%} but accuracy on accepted tickets is only {z70['selective_accuracy']:.1%}; "
        f"at 0.90 it is {z90['coverage']:.1%} coverage and {z90['selective_accuracy']:.1%} accuracy. "
        "A threshold tuned in-domain would therefore not be safe in production."
    )
    lines.append(
        "- Practical takeaway: use abstention on in-domain data, but recalibrate thresholds on labelled "
        "target-domain tickets (or use temperature scaling / a held-out real validation set) before routing."
    )
    lines.append("")
    lines.append("## Reproduction")
    lines.append("")
    lines.append("```powershell")
    lines.append(".venv\\Scripts\\python.exe scripts\\abstention.py")
    lines.append("```")
    lines.append("")

    args.report_path.parent.mkdir(parents=True, exist_ok=True)
    args.report_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")

    print(f"In-domain ECE: {ece:.3f} | mean confidence {float(confidences.mean()):.3f} | accuracy {accuracy:.3f}")
    print(f"Zenodo ECE: {zen_ece:.3f} | mean confidence {zen_mean_conf:.3f} | accuracy {mapped_accuracy:.3f}")
    print(f"\nReport saved to: {args.report_path}")
    print(f"Thresholds CSV saved to: {args.thresholds_csv}")
    print(f"Figure saved to: {args.figure_path}")


if __name__ == "__main__":
    main()
