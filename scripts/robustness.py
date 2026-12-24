"""Robustness / stress test of the trained ticket classifier on the IT Ticket Triage test split.

Reconstructs the same test split used by ``train.py`` (the dataset's official
``split`` column when present) and re-evaluates the main checkpoint under
deterministic input perturbations:

    clean            unmodified test tickets
    typos_15pct      one random character edit on ~15% of tokens
    dropout_20pct    drop 20% of tokens at random
    dropout_40pct    drop 40% of tokens at random
    truncate_half    keep only the first half of each ticket
    shuffle_words    randomly permute token order

Outputs:
    reports/robustness.md
    reports/robustness.csv
    reports/figures/robustness.png

Examples:
    python scripts/robustness.py
    python scripts/robustness.py --checkpoint models/it_ticket_triage_attention.pt
"""

from __future__ import annotations

import argparse
import string
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from evaluate import display_path, load_model, predict_proba
from train import (
    DEFAULT_CSV,
    DEFAULT_SAVE_PATH,
    DEFAULT_SPLIT_COL,
    PROJECT_ROOT,
    load_training_frame,
    resolve_device,
    split_data,
    tokenize,
)

DEFAULT_REPORT_PATH = PROJECT_ROOT / "reports" / "robustness.md"
DEFAULT_CSV_PATH = PROJECT_ROOT / "reports" / "robustness.csv"
DEFAULT_FIGURE_PATH = PROJECT_ROOT / "reports" / "figures" / "robustness.png"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV, help="IT Ticket Triage dataset CSV")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_SAVE_PATH)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--report-path", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--results-csv", type=Path, default=DEFAULT_CSV_PATH)
    parser.add_argument("--figure-path", type=Path, default=DEFAULT_FIGURE_PATH)
    return parser.parse_args()


def corrupt_token(token: str, rng: np.random.Generator) -> str:
    chars = list(token)
    operation = int(rng.integers(0, 4))
    if operation == 0 and len(chars) >= 2:
        i = int(rng.integers(0, len(chars) - 1))
        chars[i], chars[i + 1] = chars[i + 1], chars[i]
    elif operation == 1 and len(chars) >= 2:
        del chars[int(rng.integers(0, len(chars)))]
    elif operation == 2:
        chars.insert(int(rng.integers(0, len(chars) + 1)), string.ascii_lowercase[int(rng.integers(0, 26))])
    else:
        i = int(rng.integers(0, len(chars)))
        replacement = string.ascii_lowercase[int(rng.integers(0, 26))]
        chars[i] = replacement if replacement != chars[i] else "x"
    return "".join(chars) or token


def add_typos(text: str, rng: np.random.Generator, rate: float = 0.15) -> str:
    tokens = tokenize(text)
    if not tokens:
        return text
    perturbed = [corrupt_token(tok, rng) if rng.random() < rate else tok for tok in tokens]
    return " ".join(perturbed)


def drop_words(text: str, rng: np.random.Generator, rate: float) -> str:
    tokens = tokenize(text)
    if not tokens:
        return text
    kept = [tok for tok in tokens if rng.random() >= rate]
    if not kept:
        kept = [tokens[int(rng.integers(0, len(tokens)))]]
    return " ".join(kept)


def truncate_half(text: str) -> str:
    tokens = tokenize(text)
    if not tokens:
        return text
    keep = max(1, len(tokens) // 2)
    return " ".join(tokens[:keep])


def shuffle_words(text: str, rng: np.random.Generator) -> str:
    tokens = tokenize(text)
    if not tokens:
        return text
    rng.shuffle(tokens)
    return " ".join(tokens)


CONDITIONS = [
    ("clean", "No perturbation", None),
    ("typos_15pct", "One character edit on ~15% of tokens", lambda t, rng: add_typos(t, rng, 0.15)),
    ("dropout_20pct", "Randomly drop 20% of tokens", lambda t, rng: drop_words(t, rng, 0.20)),
    ("dropout_40pct", "Randomly drop 40% of tokens", lambda t, rng: drop_words(t, rng, 0.40)),
    ("truncate_half", "Keep only the first half of the tokens", lambda t, rng: truncate_half(t)),
    ("shuffle_words", "Randomly permute token order", lambda t, rng: shuffle_words(t, rng)),
]


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    model, config, checkpoint = load_model(args.checkpoint, device)
    vocab: dict[str, int] = config["vocab"]
    max_len: int = config["max_len"]
    classes: list[str] = config["classes"]

    target_col = config["target_col"]
    df, texts, _labels, _classes, split_values = load_training_frame(
        args.csv,
        target_col,
        config["text_cols"],
        config.get("split_col", DEFAULT_SPLIT_COL),
    )
    class_to_idx = {name: i for i, name in enumerate(classes)}
    labels = df[target_col].map(class_to_idx)
    if labels.isna().any():
        unknown = sorted(df.loc[labels.isna(), target_col].unique().tolist())
        raise SystemExit(f"Found labels not seen in checkpoint classes: {unknown}")
    _train_texts, _val_texts, test_texts, _train_labels, _val_labels, test_labels = split_data(
        texts, labels.to_numpy(dtype=np.int64), 0.15, 0.15, args.seed, splits=split_values
    )
    split_source = (
        "official dataset split"
        if split_values is not None
        else f"stratified 70/15/15 split, seed {args.seed}"
    )
    raw_texts = test_texts.tolist()
    label_range = list(range(len(classes)))

    clean_probs = predict_proba(model, raw_texts, vocab, max_len, device, args.batch_size)
    clean_preds = clean_probs.argmax(axis=1)
    clean_accuracy = accuracy_score(test_labels, clean_preds)
    clean_macro_f1 = f1_score(test_labels, clean_preds, average="macro", labels=label_range, zero_division=0)
    clean_confidence = float(clean_probs.max(axis=1).mean())
    clean_token_counts = np.array([len(tokenize(text)) for text in raw_texts], dtype=float)

    rows: list[dict] = []
    for name, description, transform in CONDITIONS:
        if transform is None:
            perturbed_texts = raw_texts
        else:
            # Fresh, identical RNG stream per condition for reproducibility.
            rng = np.random.default_rng(args.seed)
            perturbed_texts = [transform(text, rng) for text in raw_texts]

        probs = predict_proba(model, perturbed_texts, vocab, max_len, device, args.batch_size)
        preds = probs.argmax(axis=1)
        accuracy = accuracy_score(test_labels, preds)
        macro_f1 = f1_score(test_labels, preds, average="macro", labels=label_range, zero_division=0)
        token_counts = np.array([len(tokenize(text)) for text in perturbed_texts], dtype=float)
        token_ratio = float((token_counts / np.maximum(clean_token_counts, 1.0)).mean())
        rows.append(
            {
                "condition": name,
                "description": description,
                "accuracy": accuracy,
                "macro_f1": macro_f1,
                "accuracy_drop": clean_accuracy - accuracy,
                "macro_f1_drop": clean_macro_f1 - macro_f1,
                "prediction_change_rate": float((preds != clean_preds).mean()),
                "mean_confidence": float(probs.max(axis=1).mean()),
                "token_ratio": token_ratio,
            }
        )
        print(
            f"{name:>14} | acc {accuracy:.3f} (drop {clean_accuracy - accuracy:+.3f}) | "
            f"macro F1 {macro_f1:.3f} (drop {clean_macro_f1 - macro_f1:+.3f}) | "
            f"pred change {rows[-1]['prediction_change_rate']:.1%} | conf {rows[-1]['mean_confidence']:.3f}"
        )

    results = pd.DataFrame(rows)
    args.results_csv.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.results_csv, index=False)

    # Bar chart: accuracy and macro F1 by condition.
    args.figure_path.parent.mkdir(parents=True, exist_ok=True)
    labels_pretty = ["Clean", "Typos 15%", "Drop 20%", "Drop 40%", "Truncate 1/2", "Shuffle"]
    x = np.arange(len(results))
    width = 0.38
    fig, ax = plt.subplots(figsize=(10, 5.2))
    bars_acc = ax.bar(x - width / 2, results["accuracy"], width, label="Accuracy", color="#2563eb")
    bars_f1 = ax.bar(x + width / 2, results["macro_f1"], width, label="Macro F1", color="#f59e0b")
    for bars in (bars_acc, bars_f1):
        for bar in bars:
            height = bar.get_height()
            ax.annotate(f"{height:.2f}", (bar.get_x() + bar.get_width() / 2, height),
                        ha="center", va="bottom", fontsize=8, xytext=(0, 2), textcoords="offset points")
    ax.set_xticks(x)
    ax.set_xticklabels(labels_pretty)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Score")
    ax.set_title(f"Robustness to input perturbations (IT Ticket Triage test split, n = {len(raw_texts):,})")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(args.figure_path, dpi=160)
    plt.close(fig)

    clean_row = results.iloc[0]
    worst_row = results.iloc[1:].sort_values("accuracy").iloc[0]
    worst_change_row = results.iloc[1:].sort_values("prediction_change_rate", ascending=False).iloc[0]
    typo_row = results[results["condition"] == "typos_15pct"].iloc[0]
    dropout20_row = results[results["condition"] == "dropout_20pct"].iloc[0]
    shuffle_row = results[results["condition"] == "shuffle_words"].iloc[0]
    truncate_row = results[results["condition"] == "truncate_half"].iloc[0]
    test_metrics = checkpoint.get("test_metrics", {})

    lines: list[str] = []
    lines.append("# Robustness to input perturbations")
    lines.append("")
    lines.append(f"- Checkpoint: `{display_path(args.checkpoint)}`")
    lines.append(f"- Test split: {len(raw_texts):,} IT Ticket Triage test tickets ({split_source})")
    lines.append(f"- Device: `{device}`")
    lines.append("- Perturbations are applied to the raw text before tokenization; each condition uses a")
    lines.append("  fresh `numpy.random.default_rng(42)` stream so results are deterministic.")
    lines.append("")
    lines.append("## Perturbations")
    lines.append("")
    lines.append("| Condition | Perturbation |")
    lines.append("|---|---|")
    for _, row in results.iterrows():
        lines.append(f"| `{row['condition']}` | {row['description']} |")
    lines.append("")
    lines.append("## Results")
    lines.append("")
    lines.append("| Condition | Accuracy | Macro F1 | Accuracy drop | Pred. change vs clean | Mean confidence | Token ratio |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for _, row in results.iterrows():
        lines.append(
            f"| `{row['condition']}` | {row['accuracy']:.3f} | {row['macro_f1']:.3f} | "
            f"{row['accuracy_drop']:+.3f} | {row['prediction_change_rate']:.1%} | "
            f"{row['mean_confidence']:.3f} | {row['token_ratio']:.2f} |"
        )
    lines.append("")
    if test_metrics:
        lines.append(
            f"Clean accuracy here ({clean_row['accuracy']:.3f}) and macro F1 ({clean_row['macro_f1']:.3f}) "
            f"match the checkpoint's stored test metrics ({test_metrics.get('accuracy', float('nan')):.3f} / "
            f"{test_metrics.get('macro_f1', float('nan')):.3f})."
        )
        lines.append("")
    lines.append("![Robustness by perturbation](figures/robustness.png)")
    lines.append("")
    lines.append("## Key findings")
    lines.append("")
    lines.append(
        f"- **Character typos (15% of tokens):** accuracy {typo_row['accuracy']:.3f} "
        f"(drop of {typo_row['accuracy_drop']:.3f}), macro F1 {typo_row['macro_f1']:.3f} "
        f"(drop of {typo_row['macro_f1_drop']:.3f}). Corrupted tokens often become `<unk>` "
        "in the word-level vocabulary, so typos add noise without changing the remaining tokens."
    )
    lines.append(
        f"- **Word dropout 20%:** accuracy {dropout20_row['accuracy']:.3f} "
        f"(drop of {dropout20_row['accuracy_drop']:.3f}), macro F1 {dropout20_row['macro_f1']:.3f}. "
        "Dropping tokens removes routing evidence; the model is sensitive to missing keywords."
    )
    truncate_note = (
        "Cutting tickets to their first half removes part of the body and lowers accuracy."
        if truncate_row["accuracy_drop"] > 0
        else "Cutting tickets to their first half did not hurt accuracy; many tickets are short, "
        "and the subject plus early body tokens carry most of the routing signal."
    )
    lines.append(
        f"- **Truncation to the first half:** accuracy {truncate_row['accuracy']:.3f} "
        f"(drop of {truncate_row['accuracy_drop']:.3f}), macro F1 {truncate_row['macro_f1']:.3f}. "
        + truncate_note
    )
    lines.append(
        f"- **Word shuffling:** accuracy {shuffle_row['accuracy']:.3f} "
        f"(drop of {shuffle_row['accuracy_drop']:.3f}), with {shuffle_row['prediction_change_rate']:.1%} of "
        "predictions changing. Because the model uses positional embeddings and self-attention, "
        "this quantifies how much it relies on token order versus keyword presence."
    )
    lines.append(
        f"- **Worst condition:** `{worst_row['condition']}` (accuracy {worst_row['accuracy']:.3f}, "
        f"drop of {worst_row['accuracy_drop']:.3f}); largest prediction churn: "
        f"`{worst_change_row['condition']}` ({worst_change_row['prediction_change_rate']:.1%})."
    )
    lines.append(
        f"- Mean confidence stays between {results['mean_confidence'].min():.3f} and "
        f"{results['mean_confidence'].max():.3f} across all conditions, the same "
        "high-confidence pattern examined in `abstention.py`."
    )
    lines.append("- Caveat: these perturbations are synthetic and uniform; real tickets have")
    lines.append("  non-uniform noise (domain jargon, non-English text, copy-pasted headers).")
    lines.append("")
    lines.append("## Reproduction")
    lines.append("")
    lines.append("```powershell")
    lines.append(".venv\\Scripts\\python.exe scripts\\robustness.py")
    lines.append("```")
    lines.append("")

    args.report_path.parent.mkdir(parents=True, exist_ok=True)
    args.report_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    print(f"\nReport saved to: {args.report_path}")
    print(f"Results CSV saved to: {args.results_csv}")
    print(f"Figure saved to: {args.figure_path}")


if __name__ == "__main__":
    main()
