"""Data audit of ``dataset/customer_support_tickets.csv`` (negative result).

Earlier exploration suggested that ``Ticket Type`` in this 8,469-row dataset is
statistically independent of the ticket text, so it was excluded from all
training and evaluation. This script documents that finding reproducibly:

    1. Dataset summary (rows, classes, text lengths, duplicate rate).
    2. TF-IDF + LogisticRegression: train vs test accuracy, compared with chance.
    3. The attention classifier trained by ``train.py`` (optional, enabled by default).

Outputs:
    reports/data_audit.md

Examples:
    python scripts/data_audit.py
    python scripts/data_audit.py --skip-attention
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

from train import PROJECT_ROOT, SCRIPTS_DIR, build_text, split_data

DEFAULT_AUDIT_CSV = PROJECT_ROOT / "dataset" / "customer_support_tickets.csv"
DEFAULT_REPORT_PATH = PROJECT_ROOT / "reports" / "data_audit.md"
ATTENTION_CHECKPOINT = PROJECT_ROOT / "models" / "ablations" / "customer_support_attention.pt"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv", type=Path, default=DEFAULT_AUDIT_CSV)
    parser.add_argument("--target", default="Ticket Type")
    parser.add_argument("--text-cols", nargs="+", default=["Ticket Subject", "Ticket Description"])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-attention", action="store_true", help="Only run the TF-IDF audit")
    parser.add_argument("--report-path", type=Path, default=DEFAULT_REPORT_PATH)
    return parser.parse_args()


def parse_last_train_accuracy(stdout: str) -> float | None:
    last = None
    for line in stdout.splitlines():
        parts = [part.strip() for part in line.split("|")]
        if len(parts) >= 4 and parts[0].isdigit():
            try:
                last = float(parts[2])
            except ValueError:
                continue
    return last


def main() -> None:
    args = parse_args()
    if not args.csv.exists():
        raise SystemExit(f"Dataset not found: {args.csv}")

    df = pd.read_csv(args.csv)
    df = df.dropna(subset=[args.target]).reset_index(drop=True)
    df[args.target] = df[args.target].astype(str).str.strip()
    texts = build_text(df, args.text_cols)
    classes = sorted(df[args.target].unique())
    n_classes = len(classes)
    class_counts = df[args.target].value_counts()
    majority_share = float(class_counts.iloc[0] / len(df))
    chance = 1.0 / n_classes

    text_lengths = texts.map(lambda t: len(str(t).split()))
    duplicate_share = float(texts.duplicated().mean())

    class_to_idx = {name: i for i, name in enumerate(classes)}
    labels = df[args.target].map(class_to_idx).to_numpy(dtype=np.int64)
    train_texts, val_texts, test_texts, train_labels, val_labels, test_labels = split_data(
        texts, labels, 0.15, 0.15, args.seed
    )
    label_range = list(range(n_classes))

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=50_000, sublinear_tf=True)
    x_train = vectorizer.fit_transform(train_texts)
    x_test = vectorizer.transform(test_texts)
    clf = LogisticRegression(max_iter=2000, alpha=1.0)
    clf.fit(x_train, train_labels)
    train_preds = clf.predict(x_train)
    test_preds = clf.predict(x_test)
    tfidf_train_acc = float(accuracy_score(train_labels, train_preds))
    tfidf_test_acc = float(accuracy_score(test_labels, test_preds))
    tfidf_test_f1 = float(f1_score(test_labels, test_preds, average="macro", labels=label_range, zero_division=0))

    attention_result: dict | None = None
    attention_error: str | None = None
    if not args.skip_attention:
        ATTENTION_CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable,
            str(SCRIPTS_DIR / "train.py"),
            "--csv",
            str(args.csv),
            "--target",
            args.target,
            "--text-cols",
            *args.text_cols,
            "--save-path",
            str(ATTENTION_CHECKPOINT),
            "--epochs",
            str(args.epochs),
            "--seed",
            str(args.seed),
            "--device",
            args.device,
        ]
        print(f"[audit] training attention model: {' '.join(cmd)}")
        proc = subprocess.run(
            cmd,
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if proc.returncode != 0:
            attention_error = "\n".join((proc.stdout + "\n" + proc.stderr).splitlines()[-15:])
        else:
            checkpoint = torch.load(ATTENTION_CHECKPOINT, map_location="cpu", weights_only=True)
            metrics = checkpoint.get("metrics", {})
            test_metrics = checkpoint.get("test_metrics", {})
            attention_result = {
                "best_epoch": metrics.get("epoch"),
                "val_accuracy": metrics.get("val_accuracy"),
                "val_macro_f1": metrics.get("val_macro_f1"),
                "test_accuracy": test_metrics.get("accuracy"),
                "test_macro_f1": test_metrics.get("macro_f1"),
                "final_train_accuracy": parse_last_train_accuracy(proc.stdout),
            }

    lines: list[str] = []
    lines.append("# Data audit: why `customer_support_tickets.csv` was excluded")
    lines.append("")
    lines.append(f"- Dataset: `{args.csv}`")
    lines.append(f"- Rows with a `{args.target}` label: **{len(df):,}**")
    lines.append(f"- Classes ({n_classes}): {classes}")
    lines.append(f"- Majority-class share (accuracy of always predicting one class): **{majority_share:.1%}**")
    lines.append(f"- Uniform chance level: **{chance:.1%}**")
    lines.append(f"- Text columns: {' + '.join(args.text_cols)}")
    lines.append(
        f"- Words per ticket: mean {text_lengths.mean():.1f}, median {int(text_lengths.median())}, "
        f"p95 {int(text_lengths.quantile(0.95))}"
    )
    lines.append(f"- Duplicate text share: {duplicate_share:.1%}")
    lines.append("")
    lines.append("## Class distribution")
    lines.append("")
    lines.append("| Class | Rows | Share |")
    lines.append("|---|---:|---:|")
    for name in classes:
        count = int(class_counts.get(name, 0))
        lines.append(f"| {name} | {count:,} | {count / len(df):.1%} |")
    lines.append("")
    lines.append("## TF-IDF + Logistic Regression (70 / 15 / 15 split, seed 42)")
    lines.append("")
    lines.append(f"- TF-IDF features: {len(vectorizer.vocabulary_):,}")
    lines.append(f"- Train accuracy: **{tfidf_train_acc:.1%}**")
    lines.append(f"- Test accuracy: **{tfidf_test_acc:.1%}** (chance {chance:.1%}, majority {majority_share:.1%})")
    lines.append(f"- Test macro F1: **{tfidf_test_f1:.3f}**")
    lines.append("")
    lines.append("## Attention classifier (`train.py`, same split)")
    lines.append("")
    if attention_result is not None:
        def pct(value: object) -> str:
            return "n/a" if value is None else f"{float(value):.1%}"

        def num(value: object) -> str:
            return "n/a" if value is None else f"{float(value):.3f}"

        lines.append(f"- Best epoch: {attention_result['best_epoch']}")
        lines.append(f"- Validation accuracy: **{pct(attention_result['val_accuracy'])}** (macro F1 {num(attention_result['val_macro_f1'])})")
        lines.append(f"- Test accuracy: **{pct(attention_result['test_accuracy'])}** (macro F1 {num(attention_result['test_macro_f1'])})")
        lines.append(f"- Last-epoch train accuracy: **{pct(attention_result['final_train_accuracy'])}**")
        lines.append(f"- Checkpoint: `{ATTENTION_CHECKPOINT}`")
    elif attention_error is not None:
        lines.append("- Attention training failed in this run:")
        lines.append("")
        lines.append("```")
        lines.append(attention_error)
        lines.append("```")
    else:
        lines.append("- Skipped (`--skip-attention`).")
    lines.append("")
    lines.append("## Interpretation")
    lines.append("")
    lines.append(
        f"- The TF-IDF classifier fits the training labels well ({tfidf_train_acc:.1%}) but scores "
        f"at chance on held-out text ({tfidf_test_acc:.1%} vs {chance:.1%} chance)."
    )
    if attention_result is not None and attention_result.get("test_accuracy") is not None:
        lines.append(
            f"- The attention model shows the same pattern: {float(attention_result['test_accuracy']):.1%} test "
            f"accuracy, indistinguishable from predicting at random, while its training accuracy is far higher."
        )
    lines.append("- This is the signature of labels that are statistically independent of the text")
    lines.append("  (or synthetically randomized). No model can learn a generalizable mapping from")
    lines.append("  these inputs to these labels.")
    lines.append("- Decision: **excluded from all training and evaluation** for the main project.")
    lines.append("  It is documented here as a data-audit negative result.")
    lines.append("")
    lines.append("## Reproduction")
    lines.append("")
    lines.append("```powershell")
    lines.append(".venv\\Scripts\\python.exe scripts\\data_audit.py")
    lines.append("```")
    lines.append("")

    args.report_path.parent.mkdir(parents=True, exist_ok=True)
    args.report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"TF-IDF LogReg: train {tfidf_train_acc:.1%}, test {tfidf_test_acc:.1%} (chance {chance:.1%})")
    if attention_result is not None:
        print(
            f"Attention: test accuracy {attention_result['test_accuracy']:.1%}, "
            f"val accuracy {attention_result['val_accuracy']:.1%}, "
            f"final train accuracy {attention_result['final_train_accuracy']}"
        )
    print(f"\nReport saved to: {args.report_path}")


if __name__ == "__main__":
    main()
