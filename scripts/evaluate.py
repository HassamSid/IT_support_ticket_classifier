"""Synthetic test evaluation of the trained ticket classifiers.

Evaluates trained models on ``dataset/synthetic.csv``: an independent, balanced
test set of 600 AI-generated synthetic IT support tickets (8 classes, 75 per
class). The synthetic data was generated using AI and was never used for
training, validation, or model selection. Each row has a ``description``
column and a ``category`` label matching the IT Ticket Triage classes.

All six models (``full``, ``no_blocks``, ``one_layer``, ``mean_pooling``,
``tfidf_logreg``, ``tfidf_linearsvc``) are scored by default, or select a
subset with ``--models``. Nothing is trained here. Predictions are the raw
argmax over each model's classes and no tickets are excluded.

Outputs:
    reports/synthetic_evaluation.md       markdown report
    reports/synthetic_predictions.csv     per-ticket predictions

Examples:
    python scripts/evaluate.py
    python scripts/evaluate.py --models full tfidf_linearsvc
    python scripts/evaluate.py --csv dataset/synthetic.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from train import PROJECT_ROOT, TicketAttentionClassifier, encode, resolve_device, tokenize

DEFAULT_CHECKPOINT = PROJECT_ROOT / "models" / "it_ticket_triage_attention.pt"
DEFAULT_CSV = PROJECT_ROOT / "dataset" / "synthetic.csv"
DEFAULT_REPORT_PATH = PROJECT_ROOT / "reports" / "synthetic_evaluation.md"
DEFAULT_PREDICTIONS_PATH = PROJECT_ROOT / "reports" / "synthetic_predictions.csv"
SYNTHETIC_DISCLOSURE = (
    "`dataset/synthetic.csv` contains AI-generated synthetic tickets: the synthetic "
    "test data was generated using AI and was not used for training, validation, or "
    "model selection. It is not real helpdesk traffic."
)


def display_path(path: Path) -> str:
    try:
        return Path(path).resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path)


def parse_args() -> argparse.Namespace:
    from model_utils import MODEL_ORDER

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV, help="Synthetic test CSV (columns: description, category)")
    parser.add_argument(
        "--models",
        nargs="+",
        choices=MODEL_ORDER,
        default=list(MODEL_ORDER),
        help="Model key(s) to evaluate (default: all six models)",
    )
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
        raise SystemExit(
            f"Checkpoint not found: {checkpoint_path}\n"
            "Run `python scripts/train_full_attention.py` or `python scripts/train.py` first."
        )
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


def load_tfidf_bundle(artifact_path: Path) -> dict:
    if not artifact_path.exists():
        raise SystemExit(
            f"Model artifact not found: {artifact_path}\n"
            "Run the matching training script first (for example `python scripts/train_tfidf_linearsvc.py`)."
        )
    return joblib.load(artifact_path)


def predict_tfidf_proba(bundle: dict, texts: list[str]) -> np.ndarray:
    vectorizer = bundle["vectorizer"]
    classifier = bundle["classifier"]
    features = vectorizer.transform(texts)
    if hasattr(classifier, "predict_proba"):
        return np.asarray(classifier.predict_proba(features), dtype=float)
    scores = np.asarray(classifier.decision_function(features), dtype=float)
    if scores.ndim == 1:
        scores = np.column_stack([-scores, scores])
    scores = scores - scores.max(axis=1, keepdims=True)
    exp_scores = np.exp(scores)
    return exp_scores / exp_scores.sum(axis=1, keepdims=True)


def coverage_stats(texts: list[str], vocab: dict[str, int] | set[str]) -> dict[str, float]:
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


def load_synthetic_frame(csv_path: Path, classes: list[str]) -> pd.DataFrame:
    if not csv_path.exists():
        raise SystemExit(f"Synthetic test CSV not found: {csv_path}")
    df = pd.read_csv(csv_path)
    missing = [column for column in ("description", "category") if column not in df.columns]
    if missing:
        raise SystemExit(
            f"Synthetic test CSV is missing required column(s) {missing}. "
            f"Available columns: {list(df.columns)}"
        )
    df = df.dropna(subset=["description", "category"]).reset_index(drop=True)
    df["description"] = df["description"].astype(str)
    df["category"] = df["category"].astype(str).str.strip()
    unknown = sorted(set(df["category"]) - set(classes))
    if unknown:
        raise SystemExit(f"Labels in synthetic.csv not seen in model classes: {unknown}")
    return df


def load_in_domain_metrics(key: str) -> dict[str, float]:
    path = PROJECT_ROOT / "reports" / "model_results" / f"{key}.json"
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {
        "accuracy": float(data.get("accuracy", float("nan"))),
        "macro_f1": float(data.get("macro_f1", float("nan"))),
    }


def evaluate_model(
    key: str,
    df: pd.DataFrame,
    device: torch.device,
    batch_size: int,
) -> dict:
    from model_utils import MODEL_SPECS

    spec = MODEL_SPECS[key]
    artifact_path = Path(spec["save_path"])
    texts = df["description"].tolist()

    if spec["family"] == "neural":
        model, config, checkpoint = load_model(artifact_path, device)
        classes = list(config["classes"])
        validate_synthetic_frame(df, classes)
        probabilities = predict_proba(
            model, texts, config["vocab"], config["max_len"], device, batch_size
        )
        vocab: dict[str, int] | set[str] = config["vocab"]
        in_domain = checkpoint.get("test_metrics", {})
        training_metrics = checkpoint.get("metrics", {})
    else:
        bundle = load_tfidf_bundle(artifact_path)
        classes = list(bundle["classes"])
        validate_synthetic_frame(df, classes)
        probabilities = predict_tfidf_proba(bundle, texts)
        vocab = set(bundle["vectorizer"].vocabulary_)
        in_domain = load_in_domain_metrics(key)
        training_metrics = {}

    pred_indices = probabilities.argmax(axis=1)
    pred_labels = [classes[i] for i in pred_indices]
    confidences = probabilities.max(axis=1)
    true_labels = df["category"].tolist()

    precision, recall, f1, support = precision_recall_fscore_support(
        true_labels,
        pred_labels,
        labels=classes,
        average=None,
        zero_division=0,
    )
    return {
        "key": key,
        "display_name": spec["display_name"],
        "family": spec["family"],
        "path": artifact_path,
        "classes": classes,
        "vocab": vocab,
        "in_domain": in_domain,
        "training_metrics": training_metrics,
        "pred_labels": pred_labels,
        "confidences": confidences,
        "accuracy": float(accuracy_score(true_labels, pred_labels)),
        "macro_precision": float(np.mean(precision)),
        "macro_recall": float(np.mean(recall)),
        "macro_f1": float(
            f1_score(true_labels, pred_labels, labels=classes, average="macro", zero_division=0)
        ),
        "weighted_f1": float(
            f1_score(true_labels, pred_labels, labels=classes, average="weighted", zero_division=0)
        ),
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
    }


def validate_synthetic_frame(df: pd.DataFrame, classes: list[str]) -> None:
    unknown = sorted(set(df["category"]) - set(classes))
    if unknown:
        raise SystemExit(f"Labels in synthetic.csv not seen in model classes: {unknown}")


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)

    from model_utils import MODEL_ORDER

    selected_keys = list(dict.fromkeys(args.models))
    if not selected_keys:
        selected_keys = list(MODEL_ORDER)

    # Use the full attention model's class list for the initial dataset check.
    if DEFAULT_CHECKPOINT.exists():
        _, full_config, _ = load_model(DEFAULT_CHECKPOINT, device)
        dataset_classes = list(full_config["classes"])
    else:
        dataset_classes = [
            "Access/Accounts",
            "Email",
            "Hardware",
            "Network",
            "Other",
            "Printer",
            "Security",
            "Software",
        ]
    df = load_synthetic_frame(args.csv, dataset_classes)

    results = [evaluate_model(key, df, device, args.batch_size) for key in selected_keys]
    results_by_key = {result["key"]: result for result in results}
    full_result = results_by_key.get("full")
    if full_result is None:
        full_result = next(
            (result for result in results if result["family"] == "neural"),
            results[0],
        )
    classes: list[str] = full_result["classes"]
    y_true = df["category"].tolist()

    stats = coverage_stats(df["description"].tolist(), full_result["vocab"])
    full_report_text = classification_report(
        y_true,
        full_result["pred_labels"],
        labels=classes,
        target_names=classes,
        digits=3,
        zero_division=0,
    )
    matrix = confusion_matrix(y_true, full_result["pred_labels"], labels=classes)
    ranked_classes = sorted(
        [(entry["class"], entry["f1"]) for entry in full_result["per_class"]],
        key=lambda item: item[1],
    )
    weakest_label, weakest_f1 = ranked_classes[0]
    strongest_label, strongest_f1 = ranked_classes[-1]

    best_result = max(results, key=lambda result: result["macro_f1"])
    worst_result = min(results, key=lambda result: result["macro_f1"])

    lines: list[str] = []

    def log(message: str = "") -> None:
        print(message)
        lines.append(message)

    log("# Synthetic test evaluation: IT Ticket Triage models on AI-generated tickets")
    log()
    log(f"- Test data: `{display_path(args.csv)}`")
    log(f"- **Data disclosure:** {SYNTHETIC_DISCLOSURE}")
    log(f"- Models evaluated: {', '.join(f'`{key}`' for key in selected_keys)}")
    log(f"- Device: `{device}`")
    if full_result["training_metrics"]:
        metrics = full_result["training_metrics"]
        log(
            f"- Full model checkpoint training metrics: epoch {metrics.get('epoch')}, "
            f"val accuracy {metrics.get('val_accuracy', float('nan')):.3f}, "
            f"val macro F1 {metrics.get('val_macro_f1', float('nan')):.3f}"
        )
    if full_result["in_domain"]:
        test_metrics = full_result["in_domain"]
        log(
            f"- In-domain IT Ticket Triage test: accuracy {test_metrics.get('accuracy', float('nan')):.3f}, "
            f"macro F1 {test_metrics.get('macro_f1', float('nan')):.3f}"
        )
    log()
    log("## Dataset coverage")
    log()
    log(f"- Synthetic test rows: **{len(df)}**")
    log(f"- Classes: **{len(classes)}** (all labels map directly to the model taxonomy)")
    log(f"- Rows per class: {', '.join(f'{name} {df['category'].eq(name).sum()}' for name in classes)}")
    log("- Excluded from scoring: **0**")
    log()
    log("## Vocabulary coverage (full attention checkpoint)")
    log()
    log(f"- Tokens in synthetic test set: {int(stats['tokens']):,}")
    log(f"- Token coverage by checkpoint vocabulary: **{stats['token_coverage']:.1%}** (OOV {1 - stats['token_coverage']:.1%})")
    log(f"- Content-word coverage: **{stats['content_coverage']:.1%}** (OOV {1 - stats['content_coverage']:.1%})")
    log(f"- Per-ticket OOV: median {stats['median_ticket_oov']:.1%}, p90 {stats['p90_ticket_oov']:.1%}")
    log(f"- Tickets with >30% OOV: **{stats['share_gt_30pct_oov']:.1%}**")
    log()
    log("## Model results on the AI-generated synthetic test set")
    log()
    log("| Model | Accuracy | Macro precision | Macro recall | Macro F1 | Weighted F1 | Mean confidence | In-domain test macro F1 |")
    log("|---|---:|---:|---:|---:|---:|---:|---:|")
    for result in results:
        in_domain_f1 = result["in_domain"].get("macro_f1")
        in_domain_text = f"{in_domain_f1:.3f}" if in_domain_f1 is not None and np.isfinite(in_domain_f1) else "n/a"
        log(
            f"| {result['display_name']} | {result['accuracy']:.3f} | {result['macro_precision']:.3f} | "
            f"{result['macro_recall']:.3f} | {result['macro_f1']:.3f} | {result['weighted_f1']:.3f} | "
            f"{float(result['confidences'].mean()):.3f} | {in_domain_text} |"
        )
    log()
    if any(result["key"] in {"tfidf_logreg", "tfidf_linearsvc"} for result in results):
        log(
            "For `tfidf_linearsvc`, confidence is a softmax over decision-function margins and is "
            "not a calibrated probability; for `tfidf_logreg` it is `predict_proba`."
        )
        log()
    log(f"### Detailed per-class results ({full_result['display_name']})")
    log()
    log("```")
    log(full_report_text.rstrip())
    log("```")
    log()
    log(f"### Confusion matrix ({full_result['display_name']}; rows = true class, columns = predicted class)")
    log()
    log("```")
    log(format_confusion(matrix, classes, classes))
    log("```")
    log()
    log("## Key findings")
    log()
    if full_result["in_domain"]:
        in_domain_f1 = full_result["in_domain"].get("macro_f1", float("nan"))
        log(
            f"- Full attention model on the synthetic test set: accuracy **{full_result['accuracy']:.1%}**, "
            f"macro F1 **{full_result['macro_f1']:.3f}** "
            f"(in-domain IT Ticket Triage test macro F1: {in_domain_f1:.3f})."
        )
    else:
        log(
            f"- Full attention model on the synthetic test set: accuracy **{full_result['accuracy']:.1%}**, "
            f"macro F1 **{full_result['macro_f1']:.3f}**."
        )
    if len(results) > 1:
        log(
            f"- Best model on the synthetic test set: **{best_result['display_name']}** "
            f"(accuracy {best_result['accuracy']:.1%}, macro F1 {best_result['macro_f1']:.3f}); "
            f"weakest: **{worst_result['display_name']}** "
            f"(accuracy {worst_result['accuracy']:.1%}, macro F1 {worst_result['macro_f1']:.3f})."
        )
    else:
        log(
            f"- Evaluated model: **{best_result['display_name']}** "
            f"(accuracy {best_result['accuracy']:.1%}, macro F1 {best_result['macro_f1']:.3f})."
        )
    log(
        f"- Full attention strongest class: **{strongest_label}** (F1 {strongest_f1:.3f}); "
        f"weakest: **{weakest_label}** (F1 {weakest_f1:.3f})."
    )
    log(
        f"- Token coverage by the full model vocabulary: **{stats['token_coverage']:.1%}** "
        f"(OOV {1 - stats['token_coverage']:.1%}); {stats['share_gt_30pct_oov']:.1%} of synthetic tickets have >30% OOV."
    )
    log(
        "- This synthetic test set was generated using AI and is balanced across the 8 classes; "
        "it measures generalization to AI-generated wording, not accuracy on real helpdesk tickets."
    )

    sample_result = full_result
    per_label = max(1, args.examples // len(classes))
    df_sampled = df.copy()
    df_sampled["pred_label"] = sample_result["pred_labels"]
    df_sampled["confidence"] = sample_result["confidences"]
    sampled_groups = []
    for label in classes:
        group = df_sampled[df_sampled["category"] == label]
        if not group.empty:
            sampled_groups.append(group.sample(n=min(len(group), per_label), random_state=args.seed))
    sampled = pd.concat(sampled_groups).head(args.examples)
    log()
    log(f"## Qualitative examples ({sample_result['display_name']}; {len(sampled)} sampled)")
    log()
    log("| True class | Predicted | Confidence | Text |")
    log("|---|---|---:|---|")
    for _, row in sampled.iterrows():
        text = " ".join(row["description"].split())[:160].replace("|", "/")
        log(
            f"| {row['category']} | {row['pred_label']} | "
            f"{row['confidence']:.2f} | {text} |"
        )
    log()

    args.report_path.parent.mkdir(parents=True, exist_ok=True)
    args.report_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")

    prediction_rows: list[dict] = []
    for result in results:
        for row_index, (true_label, pred_label, confidence, text) in enumerate(
            zip(
                y_true,
                result["pred_labels"],
                result["confidences"],
                df["description"].tolist(),
            )
        ):
            prediction_rows.append(
                {
                    "row": row_index,
                    "model": result["key"],
                    "true_label": true_label,
                    "pred_label": pred_label,
                    "confidence": float(confidence),
                    "description": text,
                }
            )
    args.predictions_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(prediction_rows).to_csv(args.predictions_path, index=False)

    print(f"\nReport saved to: {args.report_path}")
    print(f"Predictions saved to: {args.predictions_path}")


if __name__ == "__main__":
    main()
