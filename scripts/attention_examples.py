"""Extract attention-weight examples from the main checkpoint for the README.

Selects a few deterministic test tickets from the IT Ticket Triage dataset (two
correct predictions and one confident error) and reports the tokens with the
largest attention-pooling weights. These are the same weights the Gradio demo
visualises.

Output:
    reports/attention_examples.md

Example:
    python scripts/attention_examples.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from evaluate import display_path, load_model, predict_proba
from train import (
    DEFAULT_CSV,
    DEFAULT_SAVE_PATH,
    DEFAULT_SPLIT_COL,
    PROJECT_ROOT,
    encode,
    load_training_frame,
    resolve_device,
    split_data,
    tokenize,
)

DEFAULT_REPORT_PATH = PROJECT_ROOT / "reports" / "attention_examples.md"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_SAVE_PATH)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--report-path", type=Path, default=DEFAULT_REPORT_PATH)
    return parser.parse_args()


@torch.no_grad()
def attention_for_text(model, config, text: str, device: torch.device) -> tuple[list[str], np.ndarray, np.ndarray]:
    vocab = config["vocab"]
    max_len = config["max_len"]
    classes = config["classes"]
    tokens = tokenize(text)[:max_len]
    ids = torch.tensor([encode(text, vocab, max_len)], dtype=torch.long, device=device)
    mask = torch.ones_like(ids, dtype=torch.bool)
    logits, weights = model(ids, mask)
    probs = torch.softmax(logits, dim=-1)[0].cpu().numpy()
    return tokens, weights[0, : len(tokens)].cpu().numpy(), probs


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    model, config, checkpoint = load_model(args.checkpoint, device)
    classes: list[str] = config["classes"]
    max_len: int = config["max_len"]
    vocab: dict[str, int] = config["vocab"]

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
    probs_all = predict_proba(model, raw_texts, vocab, max_len, device, args.batch_size)
    preds_all = probs_all.argmax(axis=1)
    conf_all = probs_all.max(axis=1)
    truth = np.array([classes[i] for i in test_labels])
    predicted = np.array([classes[i] for i in preds_all])

    def highest_confidence(indices: list[int]) -> int | None:
        return max(indices, key=lambda i: conf_all[i]) if indices else None

    selections: list[tuple[str, int]] = []
    display_classes = ["Hardware", "Printer"]
    for label in display_classes:
        candidates = [
            i for i in range(len(truth)) if truth[i] == label and predicted[i] == label
        ]
        idx = highest_confidence(candidates)
        if idx is not None:
            title = f"Correct: {label}"
            if all(selected_idx != idx for _, selected_idx in selections):
                selections.append((title, idx))

    error_candidates = [i for i in range(len(truth)) if truth[i] != predicted[i]]
    idx_err = highest_confidence(error_candidates)
    if idx_err is not None:
        selections.append(
            (f"Confident error (true {truth[idx_err]}, predicted {predicted[idx_err]})", idx_err)
        )

    lines: list[str] = []
    lines.append("# Attention-weight examples")
    lines.append("")
    lines.append("Token weights are the output of additive attention pooling over the final token states")
    lines.append("(they sum to 1 over the tokens, padded positions excluded). High weight means the pooled")
    lines.append("representation puts more emphasis on that token; it is a diagnostic view, not a causal")
    lines.append("explanation.")
    lines.append("")
    lines.append(f"- Checkpoint: `{display_path(args.checkpoint)}`")
    lines.append(f"- Test split: {len(raw_texts):,} IT Ticket Triage test tickets ({split_source})")
    lines.append("")
    for title, idx in selections:
        tokens, weights, probs = attention_for_text(model, config, raw_texts[idx], device)
        pred_name = classes[int(probs.argmax())]
        confidence = float(probs.max())
        snippet = " ".join(raw_texts[idx].split())[:260].replace("|", "/")
        top_indices = np.argsort(-weights)[:10]
        top_tokens = ", ".join(f"`{tokens[int(j)]}` ({weights[int(j)]:.3f})" for j in top_indices)
        lines.append(f"## {title}")
        lines.append("")
        lines.append(f"- True class: **{truth[idx]}** | Predicted: **{pred_name}** | Confidence: {confidence:.3f}")
        lines.append(f"- Text: {snippet}")
        lines.append(f"- Top attended tokens: {top_tokens}")
        lines.append("")

    args.report_path.parent.mkdir(parents=True, exist_ok=True)
    args.report_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    print(f"Wrote {len(selections)} examples to {args.report_path}")


if __name__ == "__main__":
    main()
