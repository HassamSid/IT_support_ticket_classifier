"""External evaluation of a trained ticket classifier on real helpdesk tickets.

Loads a checkpoint produced by ``train.py`` (by default the IT Ticket Triage
attention model) and evaluates it on the Zenodo "Classification of IT Support
Tickets" test split: 657 genuine, manually labelled tickets from a different
company. Nothing is trained here.

Each Zenodo queue is mapped directly to one of the model's 8 classes. The
classifier's raw argmax prediction is then compared with the mapped label on
all 657 tickets; there is no bucketing, renormalisation, or exclusion.

Outputs:
    reports/zenodo_transfer.md          markdown report
    reports/zenodo_predictions.csv      per-ticket predictions

Examples:
    python scripts/evaluate.py
    python scripts/evaluate.py --checkpoint models/it_ticket_triage_attention.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.metrics import accuracy_score, classification_report, f1_score

from train import PROJECT_ROOT, TicketAttentionClassifier, encode, resolve_device, tokenize

DEFAULT_CHECKPOINT = PROJECT_ROOT / "models" / "it_ticket_triage_attention.pt"
DEFAULT_DATA_DIR = PROJECT_ROOT / "dataset"
DEFAULT_REPORT_PATH = PROJECT_ROOT / "reports" / "zenodo_transfer.md"
DEFAULT_PREDICTIONS_PATH = PROJECT_ROOT / "reports" / "zenodo_predictions.csv"

# Manual mapping from each Zenodo queue to the closest class predicted by the
# IT Ticket Triage-trained model. Every Zenodo queue maps to exactly one model class.
ZENODO_TO_MODEL = {
    "Active Directory": "Access/Accounts",
    "Computer-Services": "Hardware",
    "EOL": "Hardware",
    "Fileservice": "Access/Accounts",
    "O365": "Email",
    "Software": "Software",
    "Support general": "Other",
}


def display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path)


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


def format_confusion(matrix: np.ndarray, row_labels: list[str], col_labels: list[str]) -> str:
    width = 24
    cell_width = 13
    header = " " * width + "".join(f"{label[:12]:>{cell_width}}" for label in col_labels)
    rows = [header]
    for label, row in zip(row_labels, matrix):
        rows.append(f"{label:<{width}}" + "".join(f"{count:>{cell_width}d}" for count in row))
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
    df["true_label"] = df["category_truth"].map(ZENODO_TO_MODEL)

    unmapped = df[df["true_label"].isna()]
    if not unmapped.empty:
        raise SystemExit(
            "Zenodo queues missing from ZENODO_TO_MODEL: "
            f"{sorted(unmapped['category_truth'].unique().tolist())}"
        )

    probs = predict_proba(model, df["text"].tolist(), vocab, max_len, device, args.batch_size)
    pred_indices = probs.argmax(axis=1)
    df["pred_label"] = [classes[i] for i in pred_indices]
    df["confidence"] = probs.max(axis=1)

    target_labels = [name for name in classes if name in set(ZENODO_TO_MODEL.values())]
    y_true = df["true_label"].tolist()
    y_pred = df["pred_label"].tolist()

    stats = coverage_stats(df["text"].tolist(), vocab)
    accuracy = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, labels=target_labels, average="macro", zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, labels=target_labels, average="weighted", zero_division=0)
    outside_share = float((~df["pred_label"].isin(target_labels)).mean())
    report_text = classification_report(
        y_true, y_pred, labels=target_labels, target_names=target_labels, digits=3, zero_division=0
    )
    class_f1 = f1_score(y_true, y_pred, labels=target_labels, average=None, zero_division=0)
    ranked_classes = sorted(zip(target_labels, class_f1), key=lambda item: item[1])
    weakest_label, weakest_f1 = ranked_classes[0]
    strongest_label, strongest_f1 = ranked_classes[-1]

    matrix = np.array(
        [
            [
                sum(1 for true_label, pred_label in zip(y_true, y_pred) if true_label == row and pred_label == col)
                for col in classes
            ]
            for row in target_labels
        ],
        dtype=int,
    )

    queue_rows: list[dict] = []
    for queue, group in df.groupby("category_truth", sort=False):
        queue_rows.append(
            {
                "queue": queue,
                "mapped": ZENODO_TO_MODEL[queue],
                "tickets": len(group),
                "accuracy": float((group["true_label"] == group["pred_label"]).mean()),
            }
        )
    queue_rows.sort(key=lambda row: (-row["tickets"], row["queue"]))
    best_queue = max(queue_rows, key=lambda row: row["accuracy"])
    worst_queue = min(queue_rows, key=lambda row: row["accuracy"])

    lines: list[str] = []

    def log(message: str = "") -> None:
        print(message)
        lines.append(message)

    log("# External evaluation: IT Ticket Triage model on real Zenodo tickets")
    log()
    log(f"- Checkpoint: `{display_path(args.checkpoint)}`")
    log(f"- Zenodo test split: `{display_path(args.data_dir / 'X_test.csv')}` / `y_test.csv`")
    log(f"- Device: `{device}`")
    if metrics:
        log(
            f"- Checkpoint training metrics: epoch {metrics.get('epoch')}, "
            f"val accuracy {metrics.get('val_accuracy', float('nan')):.3f}, "
            f"val macro F1 {metrics.get('val_macro_f1', float('nan')):.3f}"
        )
    if test_metrics:
        log(
            f"- In-domain IT Ticket Triage test: accuracy {test_metrics.get('accuracy', float('nan')):.3f}, "
            f"macro F1 {test_metrics.get('macro_f1', float('nan')):.3f}"
        )
    log(f"- Checkpoint classes: {classes}")
    log()
    log("## Dataset coverage")
    log()
    log(f"- Zenodo test rows: **{len(df)}**")
    log(f"- Mapped to one of the model's {len(classes)} classes: **{len(df)}** (100.0%)")
    log("- Excluded from scoring: **0**")
    log()
    log("## Label mapping")
    log()
    log("| Zenodo queue | Tickets | Mapped model class |")
    log("|---|---:|---|")
    for row in queue_rows:
        log(f"| {row['queue']} | {row['tickets']} | {row['mapped']} |")
    log()
    log("This is a manual queue-to-class mapping, not an exact 1:1 taxonomy. The classifier")
    log(f"predicts directly over its {len(classes)} IT Ticket Triage classes; predictions are the raw argmax, with no")
    log("bucketing, probability renormalisation, or excluded tickets.")
    log()
    log("## Vocabulary shift")
    log()
    log(f"- Tokens in Zenodo test set: {int(stats['tokens']):,}")
    log(f"- Token coverage by checkpoint vocabulary: **{stats['token_coverage']:.1%}** (OOV {1 - stats['token_coverage']:.1%})")
    log(f"- Content-word coverage: **{stats['content_coverage']:.1%}** (OOV {1 - stats['content_coverage']:.1%})")
    log(f"- Per-ticket OOV: median {stats['median_ticket_oov']:.1%}, p90 {stats['p90_ticket_oov']:.1%}")
    log(f"- Tickets with >30% OOV: **{stats['share_gt_30pct_oov']:.1%}**")
    log()
    log("## Transfer results (all 657 tickets)")
    log()
    log(f"- **Accuracy: {accuracy:.3f}**")
    log(f"- **Macro F1 ({len(target_labels)} mapped classes): {macro_f1:.3f}**")
    log(f"- Weighted F1: {weighted_f1:.3f}")
    log(f"- Predictions in model classes outside the mapped targets: {outside_share:.1%}")
    log()
    log("### Per-class report")
    log()
    log("```")
    log(report_text.rstrip())
    log("```")
    log()
    log("### Accuracy by Zenodo queue")
    log()
    log("| Zenodo queue | Mapped class | Tickets | Accuracy |")
    log("|---|---|---:|---:|")
    for row in queue_rows:
        log(f"| {row['queue']} | {row['mapped']} | {row['tickets']} | {row['accuracy']:.3f} |")
    log()
    log("### Confusion matrix (rows = mapped true class, columns = predicted model class)")
    log()
    log("```")
    log(format_confusion(matrix, target_labels, classes))
    log("```")
    log()
    log("## Key findings")
    log()
    if test_metrics:
        log(f"- In-domain IT Ticket Triage test macro F1: **{test_metrics.get('macro_f1', float('nan')):.3f}**")
    log(
        f"- Transfer to real tickets: accuracy **{accuracy:.1%}**, macro F1 **{macro_f1:.3f}** "
        f"on all {len(df)} mapped tickets."
    )
    log(f"- Strongest mapped class: **{strongest_label}** (F1 {strongest_f1:.3f}); weakest: **{weakest_label}** (F1 {weakest_f1:.3f}).")
    log(
        f"- Best queue: **{best_queue['queue']}** ({best_queue['accuracy']:.1%}, n={best_queue['tickets']}); "
        f"weakest: **{worst_queue['queue']}** ({worst_queue['accuracy']:.1%}, n={worst_queue['tickets']})."
    )
    log(f"- {outside_share:.1%} of predictions fall in model classes not used by the mapping.")
    log(f"- {stats['share_gt_30pct_oov']:.1%} of real tickets have more than 30% unseen content words.")
    log("- This is a cross-company distribution-shift estimate, not a production accuracy claim.")
    per_label = max(1, args.examples // len(target_labels))
    sampled_groups = []
    for label in target_labels:
        group = df[df["true_label"] == label]
        if not group.empty:
            sampled_groups.append(group.sample(n=min(len(group), per_label), random_state=args.seed))
    sampled = pd.concat(sampled_groups).head(args.examples)
    log()
    log(f"## Qualitative examples ({len(sampled)} sampled)")
    log()
    log("| True queue | Mapped class | Predicted | Confidence | Text |")
    log("|---|---|---|---:|---|")
    for _, row in sampled.iterrows():
        text = " ".join(row["text"].split())[:160].replace("|", "/")
        log(
            f"| {row['category_truth']} | {row['true_label']} | {row['pred_label']} | "
            f"{row['confidence']:.2f} | {text} |"
        )
    log()

    args.report_path.parent.mkdir(parents=True, exist_ok=True)
    args.report_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")

    args.predictions_path.parent.mkdir(parents=True, exist_ok=True)
    df[
        [
            "id",
            "category_truth",
            "true_label",
            "pred_label",
            "confidence",
            "text",
        ]
    ].to_csv(args.predictions_path, index=False)

    print(f"\nReport saved to: {args.report_path}")
    print(f"Predictions saved to: {args.predictions_path}")


if __name__ == "__main__":
    main()
