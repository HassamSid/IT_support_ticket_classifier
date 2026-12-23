"""External evaluation of a trained ticket classifier on real helpdesk tickets.

Loads a checkpoint produced by ``train.py`` (by default the Kaggle-trained
attention model) and evaluates it on the Zenodo "Classification of IT Support
Tickets" test split: 657 genuine, manually labelled tickets from a different
company. Nothing is trained here.

Because the two datasets use different taxonomies, results are reported on a
coarse four-bucket scheme shared by both. The mapping is printed and saved with
the report; categories without a defensible counterpart are excluded from
scoring and listed explicitly.

Outputs:
    reports/zenodo_transfer.md          markdown report
    reports/zenodo_predictions.csv      per-ticket predictions

Examples:
    python scripts/evaluate.py
    python scripts/evaluate.py --checkpoint models/kaggle_topic_attention.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from train import PROJECT_ROOT, TicketAttentionClassifier, encode, resolve_device, tokenize

DEFAULT_CHECKPOINT = PROJECT_ROOT / "models" / "kaggle_topic_attention.pt"
DEFAULT_DATA_DIR = PROJECT_ROOT / "dataset"
DEFAULT_REPORT_PATH = PROJECT_ROOT / "reports" / "zenodo_transfer.md"
DEFAULT_PREDICTIONS_PATH = PROJECT_ROOT / "reports" / "zenodo_predictions.csv"

# Coarse label scheme shared by the Kaggle and Zenodo taxonomies. Only categories
# with a defensible counterpart are mapped; the rest are excluded from scoring.
BUCKETS = ["Accounts & Access", "Hardware & Devices", "Files & Storage", "General / Other"]

KAGGLE_TO_BUCKET = {
    "Access": "Accounts & Access",
    "Administrative rights": "Accounts & Access",
    "Hardware": "Hardware & Devices",
    "Storage": "Files & Storage",
    "Miscellaneous": "General / Other",
}
ZENODO_TO_BUCKET = {
    "Active Directory": "Accounts & Access",
    "Computer-Services": "Hardware & Devices",
    "Fileservice": "Files & Storage",
    "Support general": "General / Other",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="Folder with X_test.csv / y_test.csv")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", default="auto", help="'auto', 'cpu', 'cuda' or 'cuda:0'")
    parser.add_argument("--examples", type=int, default=12, help="Number of qualitative examples to show")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--report-path", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--predictions-path", type=Path, default=DEFAULT_PREDICTIONS_PATH)
    return parser.parse_args()


def load_model(
    checkpoint_path: Path, device: torch.device
) -> tuple[TicketAttentionClassifier, dict, dict]:
    if not checkpoint_path.exists():
        raise SystemExit(f"Checkpoint not found: {checkpoint_path}\nRun `python scripts/train_full_attention.py` or `python scripts/train.py` first.")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    config = checkpoint["config"]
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
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, config, checkpoint


@torch.no_grad()
def predict_proba(
    model: TicketAttentionClassifier,
    texts: list[str],
    vocab: dict[str, int],
    max_len: int,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    all_probs: list[np.ndarray] = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        sequences = [torch.tensor(encode(text, vocab, max_len), dtype=torch.long) for text in batch]
        lengths = torch.tensor([len(seq) for seq in sequences], dtype=torch.long)
        input_ids = nn.utils.rnn.pad_sequence(sequences, batch_first=True, padding_value=0)
        positions = torch.arange(input_ids.size(1)).unsqueeze(0)
        attention_mask = positions < lengths.unsqueeze(1)
        logits, _ = model(input_ids.to(device), attention_mask.to(device))
        all_probs.append(torch.softmax(logits, dim=-1).cpu().numpy())
    return np.concatenate(all_probs, axis=0)


def coarse_bucket_probs(probs: np.ndarray, classes: list[str]) -> np.ndarray:
    """Sum class probabilities into the four buckets, then renormalise.

    Classes without a bucket counterpart (HR Support, Purchase, Internal Project)
    are dropped and the remaining probability mass is renormalised. This is the
    "constrained" transfer prediction.
    """
    indices: list[list[int]] = []
    for bucket in BUCKETS:
        idx = [i for i, name in enumerate(classes) if KAGGLE_TO_BUCKET.get(name) == bucket]
        if not idx:
            raise SystemExit(f"Checkpoint classes do not map to bucket {bucket!r}: {classes}")
        indices.append(idx)
    bucket_probs = np.stack([probs[:, idx].sum(axis=1) for idx in indices], axis=1)
    return bucket_probs / bucket_probs.sum(axis=1, keepdims=True)


def coverage_stats(texts: list[str], vocab: dict[str, int]) -> dict[str, float]:
    tokens = [token for text in texts for token in tokenize(text)]
    content_tokens = [t for t in tokens if len(t) > 2 and t not in ENGLISH_STOP_WORDS]
    covered = sum(token in vocab for token in tokens)
    content_covered = sum(token in vocab for token in content_tokens)

    per_ticket = []
    for text in texts:
        ticket_tokens = tokenize(text)
        if ticket_tokens:
            per_ticket.append(sum(t not in vocab for t in ticket_tokens) / len(ticket_tokens))
    per_ticket_array = np.array(per_ticket)

    return {
        "tokens": float(len(tokens)),
        "token_coverage": covered / max(len(tokens), 1),
        "content_coverage": content_covered / max(len(content_tokens), 1),
        "median_ticket_oov": float(np.median(per_ticket_array)) if len(per_ticket_array) else 0.0,
        "p90_ticket_oov": float(np.quantile(per_ticket_array, 0.9)) if len(per_ticket_array) else 0.0,
        "share_gt_30pct_oov": float((per_ticket_array > 0.30).mean()) if len(per_ticket_array) else 0.0,
    }


def format_confusion(matrix: np.ndarray, labels: list[str]) -> str:
    width = 24
    header = " " * width + "".join(f"{label[:16]:>18}" for label in labels)
    rows = [header]
    for label, row in zip(labels, matrix):
        rows.append(f"{label:<{width}}" + "".join(f"{count:>18d}" for count in row))
    return "\n".join(rows)


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)

    model, config, checkpoint = load_model(args.checkpoint, device)
    metrics = checkpoint.get("metrics", {})
    test_metrics = checkpoint.get("test_metrics", {})
    classes: list[str] = config["classes"]
    vocab: dict[str, int] = config["vocab"]
    max_len: int = config["max_len"]

    x_test = pd.read_csv(args.data_dir / "X_test.csv")
    y_test = pd.read_csv(args.data_dir / "y_test.csv")
    df = x_test.merge(y_test, on="id", how="inner")
    df["text"] = df["text"].fillna("").astype(str)
    df["category_truth"] = df["category_truth"].astype(str).str.strip()

    probs = predict_proba(model, df["text"].tolist(), vocab, max_len, device, args.batch_size)
    pred_indices = probs.argmax(axis=1)
    bucket_probs = coarse_bucket_probs(probs, classes)
    bucket_indices = bucket_probs.argmax(axis=1)

    df["pred_label"] = [classes[i] for i in pred_indices]
    df["confidence"] = probs.max(axis=1)
    df["true_bucket"] = df["category_truth"].map(ZENODO_TO_BUCKET)
    df["pred_bucket"] = [BUCKETS[i] for i in bucket_indices]
    df["coarse_confidence"] = bucket_probs.max(axis=1)
    df["pred_label_bucket"] = df["pred_label"].map(KAGGLE_TO_BUCKET)

    mapped = df[df["true_bucket"].notna()].copy()
    excluded = df[df["true_bucket"].isna()].copy()
    if mapped.empty:
        raise SystemExit("No Zenodo test rows map to the coarse buckets. Check the label mapping.")

    stats = coverage_stats(df["text"].tolist(), vocab)

    y_true = mapped["true_bucket"].tolist()
    y_pred = mapped["pred_bucket"].tolist()
    accuracy = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, labels=BUCKETS, average="macro", zero_division=0)
    unconstrained_accuracy = float((mapped["pred_label_bucket"] == mapped["true_bucket"]).mean())
    unmapped_share = float(df["pred_label_bucket"].isna().mean())
    report_text = classification_report(
        y_true, y_pred, labels=BUCKETS, target_names=BUCKETS, digits=3, zero_division=0
    )
    matrix = confusion_matrix(y_true, y_pred, labels=BUCKETS)
    bucket_f1 = f1_score(y_true, y_pred, labels=BUCKETS, average=None, zero_division=0)
    ranked_buckets = sorted(zip(BUCKETS, bucket_f1), key=lambda item: item[1])
    weakest_bucket, weakest_f1 = ranked_buckets[0]
    strongest_bucket, strongest_f1 = ranked_buckets[-1]

    lines: list[str] = []

    def log(message: str = "") -> None:
        print(message)
        lines.append(message)

    log("# External evaluation: Kaggle-trained model on real Zenodo tickets")
    log()
    log(f"- Checkpoint: `{args.checkpoint}`")
    log(f"- Zenodo test split: `{args.data_dir / 'X_test.csv'}` / `y_test.csv`")
    log(f"- Device: `{device}`")
    if metrics:
        log(
            f"- Checkpoint training metrics: epoch {metrics.get('epoch')}, "
            f"val accuracy {metrics.get('val_accuracy', float('nan')):.3f}, "
            f"val macro F1 {metrics.get('val_macro_f1', float('nan')):.3f}"
        )
    if test_metrics:
        log(
            f"- In-domain Kaggle test: accuracy {test_metrics.get('accuracy', float('nan')):.3f}, "
            f"macro F1 {test_metrics.get('macro_f1', float('nan')):.3f}"
        )
    log(f"- Checkpoint classes: {classes}")
    log()
    log("## Dataset coverage")
    log()
    log(f"- Zenodo test rows: **{len(df)}**")
    log(f"- Scored (mapped to the coarse scheme): **{len(mapped)}**")
    log(f"- Excluded from scoring: **{len(excluded)}** -> {excluded['category_truth'].value_counts().to_dict()}")
    log()
    log("## Label mapping")
    log()
    log("| Kaggle class | Coarse bucket |")
    log("|---|---|")
    for kaggle_class in classes:
        log(f"| {kaggle_class} | {KAGGLE_TO_BUCKET.get(kaggle_class, '(excluded)')} |")
    log()
    log("| Zenodo queue | Coarse bucket |")
    log("|---|---|")
    for zenodo_class in sorted(df["category_truth"].unique()):
        log(f"| {zenodo_class} | {ZENODO_TO_BUCKET.get(zenodo_class, '(excluded)')} |")
    log()
    log("This is a coarse, manually defined mapping, not a 1:1 taxonomy; it is published")
    log("so the transfer numbers can be interpreted. Coarse predictions are constrained to")
    log("the four mapped buckets: probabilities of unmapped Kaggle classes are dropped and")
    log("the remaining mass is renormalised.")
    log()
    log("## Vocabulary shift")
    log()
    log(f"- Tokens in Zenodo test set: {int(stats['tokens']):,}")
    log(f"- Token coverage by checkpoint vocabulary: **{stats['token_coverage']:.1%}** (OOV {1 - stats['token_coverage']:.1%})")
    log(f"- Content-word coverage: **{stats['content_coverage']:.1%}** (OOV {1 - stats['content_coverage']:.1%})")
    log(f"- Per-ticket OOV: median {stats['median_ticket_oov']:.1%}, p90 {stats['p90_ticket_oov']:.1%}")
    log(f"- Tickets with >30% OOV: **{stats['share_gt_30pct_oov']:.1%}**")
    log()
    log("## Transfer results (scored subset)")
    log()
    log(f"- **Accuracy: {accuracy:.3f}**")
    log(f"- **Macro F1: {macro_f1:.3f}**")
    log(f"- Unconstrained agreement (raw argmax, unmapped predictions count as wrong): {unconstrained_accuracy:.3f}")
    log(f"- Share of predictions that fall outside the coarse scheme: {unmapped_share:.1%}")
    log()
    log("### Per-bucket report")
    log()
    log("```")
    log(report_text.rstrip())
    log("```")
    log()
    log("### Confusion matrix (rows = true, columns = predicted)")
    log()
    log("```")
    log(format_confusion(matrix, BUCKETS))
    log("```")
    log()
    log("## Key findings")
    log()
    if test_metrics:
        log(f"- In-domain Kaggle test macro F1: **{test_metrics.get('macro_f1', float('nan')):.3f}**")
    log(
        f"- Transfer to real tickets: accuracy **{accuracy:.1%}**, macro F1 **{macro_f1:.3f}** "
        f"on {len(mapped)} mapped tickets."
    )
    log(f"- Strongest bucket: **{strongest_bucket}** (F1 {strongest_f1:.3f}); weakest: **{weakest_bucket}** (F1 {weakest_f1:.3f}).")
    log(f"- {stats['share_gt_30pct_oov']:.1%} of real tickets have more than 30% unseen content words.")
    log(
        f"- {len(excluded)} tickets ({len(excluded) / len(df):.1%}) belong to queues with no counterpart "
        "in the Kaggle taxonomy and are excluded from scoring."
    )
    log("- This is a cross-company distribution-shift estimate, not a production accuracy claim.")
    log()
    log(f"## Qualitative examples ({min(args.examples, len(mapped))} sampled)")
    log()
    log("| True queue | True bucket | Predicted (Kaggle) | Coarse prediction | Confidence | Text |")
    log("|---|---|---|---|---|---|")
    per_bucket = max(1, args.examples // len(BUCKETS))
    sampled = pd.concat(
        [
            group.sample(n=min(len(group), per_bucket), random_state=args.seed)
            for _, group in mapped.groupby("true_bucket", sort=False)
        ]
    ).head(args.examples)
    for _, row in sampled.iterrows():
        text = " ".join(row["text"].split())[:160].replace("|", "/")
        log(
            f"| {row['category_truth']} | {row['true_bucket']} | {row['pred_label']} | "
            f"{row['pred_bucket']} | {row['coarse_confidence']:.2f} | {text} |"
        )
    log()

    args.report_path.parent.mkdir(parents=True, exist_ok=True)
    args.report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    args.predictions_path.parent.mkdir(parents=True, exist_ok=True)
    df[
        [
            "id",
            "category_truth",
            "true_bucket",
            "pred_label",
            "pred_bucket",
            "confidence",
            "coarse_confidence",
            "text",
        ]
    ].to_csv(args.predictions_path, index=False)

    print(f"\nReport saved to: {args.report_path}")
    print(f"Predictions saved to: {args.predictions_path}")


if __name__ == "__main__":
    main()
