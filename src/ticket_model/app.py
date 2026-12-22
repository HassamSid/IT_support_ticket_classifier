"""Small Gradio demo for the attention ticket classifier.

Paste a ticket and the app shows:
    - predicted category and confidence
    - top-3 class probabilities
    - an abstention banner when confidence is below the threshold
    - token-level attention weights over the ticket text

Run:
    python app.py
    python app.py --checkpoint models/kaggle_topic_attention.pt --device cpu

Research demo only: the model was trained on preprocessed Kaggle tickets with
eight categories. On real tickets from a different helpdesk the accuracy is
much lower; see reports/zenodo_transfer.md and reports/abstention.md.
"""

from __future__ import annotations

import argparse
import os
from functools import lru_cache
from pathlib import Path

import gradio as gr
import numpy as np
import torch

from ticket_model.evaluate import load_model
from ticket_model.train import DEFAULT_SAVE_PATH, PROJECT_ROOT, encode, resolve_device, tokenize

DEFAULT_CHECKPOINT = DEFAULT_SAVE_PATH
DEFAULT_THRESHOLD = 0.70
TOP_K = 3

EXAMPLES = [
    ["outlook won t open error 0x8004010f after update, I need a password reset and access to the shared mailbox"],
    ["printer on the third floor is jammed and the toner is empty, please send a replacement"],
    ["my shared drive storage folder is full and I cannot save files, need more space on the network drive"],
    ["new hire onboarding paperwork and payroll question, please contact HR support"],
    ["purchase request for a new monitor and keyboard, need the invoice and approval"],
]

TOKEN_LABELS = ["low", "medium", "high"]
TOKEN_COLORS = {"low": "#f3f4f6", "medium": "#bfdbfe", "high": "#60a5fa"}


class Predictor:
    """Loads a checkpoint once and serves class probabilities + attention weights."""

    def __init__(self, checkpoint_path: Path = DEFAULT_CHECKPOINT, device_name: str = "auto") -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.device = resolve_device(device_name)
        self.model, self.config, self.checkpoint = load_model(self.checkpoint_path, self.device)
        self.vocab: dict[str, int] = self.config["vocab"]
        self.classes: list[str] = self.config["classes"]
        self.max_len: int = self.config["max_len"]

    @torch.no_grad()
    def predict(self, text: str, threshold: float = DEFAULT_THRESHOLD, top_k: int = TOP_K):
        cleaned = (text or "").strip()
        if not cleaned:
            empty_status = "### Waiting for a ticket\nPaste some ticket text and press **Classify**."
            return {}, [], empty_status, "_No input._"

        all_tokens = tokenize(cleaned)
        tokens = all_tokens[: self.max_len]
        if not tokens:
            no_tokens_status = "### Cannot classify\nNo word tokens were found in the input."
            return {}, [], no_tokens_status, "_The text contains no alphanumeric tokens._"

        input_ids = torch.tensor(
            [encode(cleaned, self.vocab, self.max_len)], dtype=torch.long, device=self.device
        )
        attention_mask = torch.ones_like(input_ids, dtype=torch.bool)
        logits, attention_weights = self.model(input_ids, attention_mask)

        probs = torch.softmax(logits, dim=-1)[0].cpu().numpy()
        order = np.argsort(-probs)
        predicted_index = int(order[0])
        predicted_class = self.classes[predicted_index]
        confidence = float(probs[predicted_index])
        top_probabilities = {self.classes[int(i)]: float(probs[int(i)]) for i in order[:top_k]}

        weights = attention_weights[0, : len(tokens)].cpu().numpy()
        uniform = 1.0 / max(len(tokens), 1)
        highlighted: list[tuple[str, str]] = []
        for token, weight in zip(tokens, weights):
            if weight >= 3.0 * uniform:
                label = "high"
            elif weight >= 1.3 * uniform:
                label = "medium"
            else:
                label = "low"
            highlighted.append((token, label))

        if confidence >= threshold:
            status = (
                f"### Auto-route: **{predicted_class}**\n"
                f"Confidence **{confidence:.1%}** is at or above the {threshold:.0%} threshold."
            )
        else:
            status = (
                f"### Needs human triage (abstained)\n"
                f"Suggested category: **{predicted_class}** at **{confidence:.1%}** confidence, "
                f"below the {threshold:.0%} threshold. Route this ticket to a person instead of auto-routing."
            )

        top_indices = np.argsort(-weights)[:8]
        top_text = ", ".join(f"`{tokens[int(i)]}` ({weights[int(i)]:.3f})" for i in top_indices)
        unseen = sum(1 for token in all_tokens if token not in self.vocab)
        oov_share = unseen / max(len(all_tokens), 1)
        details = [
            f"**Top attended tokens:** {top_text}",
            f"**Unseen tokens (OOV):** {oov_share:.1%} ({unseen}/{len(all_tokens)}). "
            "High OOV means many words have no learned embedding (likely outside the training distribution).",
        ]
        if len(all_tokens) > self.max_len:
            details.append(f"**Truncated:** input had {len(all_tokens)} tokens; only the first {self.max_len} were used.")
        details.append(
            "**Token shading:** high = weight >= 3x uniform, medium = weight >= 1.3x uniform. "
            "Attention weights sum to 1 over the tokens."
        )
        return top_probabilities, highlighted, status, "\n\n".join(details)


@lru_cache(maxsize=1)
def get_predictor() -> Predictor:
    checkpoint = Path(os.environ.get("TICKET_MODEL_CHECKPOINT", str(DEFAULT_CHECKPOINT)))
    device = os.environ.get("TICKET_MODEL_DEVICE", "auto")
    return Predictor(checkpoint, device)


def predict(text: str, threshold: float = DEFAULT_THRESHOLD):
    """Module-level entry point used by the UI and importable for tests."""
    return get_predictor().predict(text, threshold)


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="IT Ticket Router - Attention Classifier") as demo:
        gr.Markdown(
            "# IT Ticket Router: Attention Classifier\n"
            "Paste a support ticket to see the predicted queue, confidence, top-3 alternatives, "
            "and the tokens the attention pooling layer focused on. Predictions below the confidence "
            "threshold are flagged for human triage instead of auto-routing.\n\n"
            "*Research demo: the model is trained on preprocessed Kaggle IT tickets (8 categories). "
            "On real tickets from another helpdesk, accuracy drops substantially and confidence is "
            "overconfident; see `reports/zenodo_transfer.md` and `reports/abstention.md`.*"
        )
        with gr.Row():
            with gr.Column(scale=3):
                textbox = gr.Textbox(
                    label="Ticket text",
                    placeholder="Describe the issue (subject + description)...",
                    lines=5,
                )
                threshold = gr.Slider(
                    minimum=0.0,
                    maximum=1.0,
                    value=DEFAULT_THRESHOLD,
                    step=0.01,
                    label="Abstention threshold (auto-route only above this confidence)",
                )
                with gr.Row():
                    submit = gr.Button("Classify", variant="primary")
                    clear = gr.Button("Clear")
                gr.Examples(examples=EXAMPLES, inputs=[textbox], label="Example tickets")
            with gr.Column(scale=2):
                status = gr.Markdown(value="Paste a ticket and press **Classify**.")
                label = gr.Label(label="Predicted category (top 3)", num_top_classes=TOP_K)
                highlighted = gr.HighlightedText(
                    label="Attention over tokens",
                    color_map=TOKEN_COLORS,
                    show_legend=True,
                    combine_adjacent=True,
                )
                details = gr.Markdown()

        inputs = [textbox, threshold]
        outputs = [label, highlighted, status, details]
        submit.click(predict, inputs=inputs, outputs=outputs)
        textbox.submit(predict, inputs=inputs, outputs=outputs)
        clear.click(
            lambda: ("", DEFAULT_THRESHOLD, {}, [], "Paste a ticket and press **Classify**.", ""),
            outputs=[textbox, threshold, label, highlighted, status, details],
        )
    return demo


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--share", action="store_true", help="Create a public Gradio share link")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    # Load eagerly so missing checkpoints fail with a clear message before the UI opens.
    get_predictor.cache_clear()
    os.environ["TICKET_MODEL_CHECKPOINT"] = str(args.checkpoint)
    os.environ["TICKET_MODEL_DEVICE"] = args.device
    predictor = get_predictor()
    print(f"Loaded checkpoint: {predictor.checkpoint_path} on {predictor.device}")
    demo = build_demo()
    demo.launch(server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
