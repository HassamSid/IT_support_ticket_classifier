"""Small Gradio demo for the ticket classifiers.

Paste a ticket and the app shows:
    - predicted category and confidence
    - top-3 class probabilities
    - an abstention banner when confidence is below the threshold
    - token-level attention weights over the ticket text (neural models)

Use the model dropdown to choose which trained model scores the ticket:
    full, no_blocks, one_layer, mean_pooling, tfidf_logreg, tfidf_linearsvc

Run:
    python scripts/app.py
    python scripts/app.py --model one_layer
    python scripts/app.py --model full --checkpoint models/it_ticket_triage_attention.pt --device cpu

Research demo only: the models were trained on the IT Ticket Triage dataset
(eight categories) and evaluated on an independent AI-generated synthetic test
set (dataset/synthetic.csv). On real tickets from a different helpdesk the
accuracy may be much lower; see reports/synthetic_evaluation.md and
reports/abstention.md.
"""

from __future__ import annotations

import argparse
import os
from functools import lru_cache
from pathlib import Path

import gradio as gr
import joblib
import numpy as np
import torch

from evaluate import load_model
from model_utils import MODEL_ORDER, MODEL_SPECS
from train import encode, resolve_device, tokenize

DEFAULT_MODEL = "full"
DEFAULT_THRESHOLD = 0.70
TOP_K = 3
ATTENTION_LABEL = "Attention over tokens"

MODEL_CHOICES = [
    (MODEL_SPECS[key]["display_name"], key) for key in MODEL_ORDER
]

EXAMPLES = [
    [
        "Subject: Email delivery failure\n\n"
        "Messages sent to the finance distribution list are bouncing back with a "
        "delivery failure notice. Please check the mailbox permissions and mail flow."
    ],
    [
        "Subject: Printer on the third floor is jammed\n\n"
        "The printer on the third floor is jammed again and the toner cartridge is "
        "empty. Please send a replacement cartridge and clear the print queue."
    ],
    [
        "Subject: No network connectivity on our floor\n\n"
        "Our whole floor lost Wi-Fi connectivity this morning. The network switch "
        "shows no link lights, and wired connections are down as well."
    ],
    [
        "Subject: Laptop will not boot\n\n"
        "My laptop is making a clicking noise and will not boot properly. Files "
        "also take a very long time to open."
    ],
    [
        "Subject: SAP shows a blank white page\n\n"
        "After installing the latest update, SAP shows a blank white page whenever "
        "I try to open a purchase order. I need this fixed urgently."
    ],
    [
        "Subject: Account locked for the shared drive\n\n"
        "I cannot log in to the shared drive because my account is locked after too "
        "many failed attempts. Please unlock my account and restore my access."
    ],
]

TOKEN_LABELS = ["low", "medium", "high"]
TOKEN_COLORS = {"low": "#f3f4f6", "medium": "#bfdbfe", "high": "#60a5fa"}

EMPTY_STATUS = "### Waiting for a ticket\nPaste some ticket text and press **Classify**."
EMPTY_DETAILS = "_No input._"
NO_TOKENS_STATUS = "### Cannot classify\nNo word tokens were found in the input."
NO_TOKENS_DETAILS = "_The text contains no alphanumeric tokens._"


def default_model_key() -> str:
    key = os.environ.get("TICKET_MODEL_NAME", DEFAULT_MODEL)
    return key if key in MODEL_SPECS else DEFAULT_MODEL


def model_path(model_key: str) -> Path:
    override = os.environ.get("TICKET_MODEL_CHECKPOINT")
    if override and model_key == default_model_key():
        return Path(override)
    return Path(MODEL_SPECS[model_key]["save_path"])


def token_view_label(model_key: str) -> str:
    spec = MODEL_SPECS[model_key]
    if spec["family"] == "tfidf":
        return "Tokens (no attention for TF-IDF)"
    if spec.get("pooling") == "mean":
        return "Token weights (uniform mean pooling)"
    return ATTENTION_LABEL


def abstention_status(predicted_class: str, confidence: float, threshold: float) -> str:
    if confidence >= threshold:
        return (
            f"### Auto-route: **{predicted_class}**\n"
            f"Confidence **{confidence:.1%}** is at or above the {threshold:.0%} threshold."
        )
    return (
        "### Needs human triage (abstained)\n"
        f"Suggested category: **{predicted_class}** at **{confidence:.1%}** confidence, "
        f"below the {threshold:.0%} threshold. Route this ticket to a person instead of auto-routing."
    )


class NeuralPredictor:
    """Loads a neural checkpoint once and serves class probabilities + attention weights."""

    def __init__(self, model_key: str, checkpoint_path: Path, device_name: str = "auto") -> None:
        self.model_key = model_key
        self.display_name = MODEL_SPECS[model_key]["display_name"]
        self.checkpoint_path = Path(checkpoint_path)
        self.path = self.checkpoint_path
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(
                f"Checkpoint not found: {self.checkpoint_path}. "
                f"Train it with `python scripts/{MODEL_SPECS[model_key]['script']}`."
            )
        self.device = resolve_device(device_name)
        self.model, self.config, self.checkpoint = load_model(self.checkpoint_path, self.device)
        self.vocab: dict[str, int] = self.config["vocab"]
        self.classes: list[str] = self.config["classes"]
        self.max_len: int = self.config["max_len"]
        self.pooling: str = self.config.get("pooling", "attention")

    @torch.no_grad()
    def predict(self, text: str, threshold: float = DEFAULT_THRESHOLD, top_k: int = TOP_K):
        cleaned = (text or "").strip()
        if not cleaned:
            return {}, [], EMPTY_STATUS, EMPTY_DETAILS

        all_tokens = tokenize(cleaned)
        tokens = all_tokens[: self.max_len]
        if not tokens:
            return {}, [], NO_TOKENS_STATUS, NO_TOKENS_DETAILS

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

        status = abstention_status(predicted_class, confidence, threshold)

        seen_share = sum(token in self.vocab for token in all_tokens)
        unseen = len(all_tokens) - seen_share
        oov_share = unseen / max(len(all_tokens), 1)
        details = [
            f"**Model:** {self.display_name} (`{self.model_key}`)",
            f"**Unseen tokens (OOV):** {oov_share:.1%} ({unseen}/{len(all_tokens)}). "
            "High OOV means many words have no learned embedding (likely outside the training distribution).",
        ]
        if self.pooling == "mean":
            details.append(
                "**Token weights:** mean pooling weights every token equally, so no token is highlighted "
                "above the others (all tokens are shown as `low`)."
            )
        else:
            top_indices = np.argsort(-weights)[:8]
            top_text = ", ".join(f"`{tokens[int(i)]}` ({weights[int(i)]:.3f})" for i in top_indices)
            details.append(f"**Top attended tokens:** {top_text}")
            details.append(
                "**Token shading:** high = weight >= 3x uniform, medium = weight >= 1.3x uniform. "
                "Attention weights sum to 1 over the tokens."
            )
        if len(all_tokens) > self.max_len:
            details.append(f"**Truncated:** input had {len(all_tokens)} tokens; only the first {self.max_len} were used.")
        return top_probabilities, highlighted, status, "\n\n".join(details)


class TfidfPredictor:
    """Loads a TF-IDF + linear baseline and serves class probabilities without attention."""

    def __init__(self, model_key: str, artifact_path: Path) -> None:
        self.model_key = model_key
        self.display_name = MODEL_SPECS[model_key]["display_name"]
        self.artifact_path = Path(artifact_path)
        self.path = self.artifact_path
        self.device = None
        if not self.artifact_path.exists():
            raise FileNotFoundError(
                f"Model artifact not found: {self.artifact_path}. "
                f"Train it with `python scripts/{MODEL_SPECS[model_key]['script']}`."
            )
        bundle = joblib.load(self.artifact_path)
        self.vectorizer = bundle["vectorizer"]
        self.classifier = bundle["classifier"]
        self.classes: list[str] = list(bundle["classes"])
        self.vocab: set[str] = set(self.vectorizer.vocabulary_)
        self.uses_proba = hasattr(self.classifier, "predict_proba")

    def scores_to_probabilities(self, features) -> np.ndarray:
        if self.uses_proba:
            probs = np.asarray(self.classifier.predict_proba(features)[0], dtype=float)
            return probs
        scores = np.asarray(self.classifier.decision_function(features), dtype=float)
        if scores.ndim == 2:
            scores = scores[0]
        scores = scores - scores.max()
        exp_scores = np.exp(scores)
        return exp_scores / exp_scores.sum()

    def predict(self, text: str, threshold: float = DEFAULT_THRESHOLD, top_k: int = TOP_K):
        cleaned = (text or "").strip()
        if not cleaned:
            return {}, [], EMPTY_STATUS, EMPTY_DETAILS

        all_tokens = tokenize(cleaned)
        if not all_tokens:
            return {}, [], NO_TOKENS_STATUS, NO_TOKENS_DETAILS
        highlighted = [(token, "low") for token in all_tokens]

        features = self.vectorizer.transform([cleaned])
        probs = self.scores_to_probabilities(features)
        order = np.argsort(-probs)
        predicted_index = int(order[0])
        predicted_class = self.classes[predicted_index]
        confidence = float(probs[predicted_index])
        top_probabilities = {self.classes[int(i)]: float(probs[int(i)]) for i in order[:top_k]}

        status = abstention_status(predicted_class, confidence, threshold)

        unseen = sum(1 for token in all_tokens if token not in self.vocab)
        oov_share = unseen / max(len(all_tokens), 1)
        if self.uses_proba:
            probability_note = (
                f"**Probability source:** `LogisticRegression.predict_proba` over the {len(self.classes)} classes "
                "(trained on the IT Ticket Triage training split)."
            )
        else:
            probability_note = (
                "**Probability source:** `LinearSVC.decision_function` margins converted with a softmax. "
                "These are uncalibrated scores, not calibrated probabilities; treat the confidence and "
                "abstention banner as rough guidance."
            )
        details = [
            f"**Model:** {self.display_name} (`{self.model_key}`)",
            probability_note,
            f"**Unseen tokens (OOV):** {oov_share:.1%} ({unseen}/{len(all_tokens)}) of tokens are absent "
            "from the learned TF-IDF vocabulary.",
            "**Token attention:** not available for TF-IDF baselines; tokens are shown unweighted.",
        ]
        return top_probabilities, highlighted, status, "\n\n".join(details)


@lru_cache(maxsize=None)
def get_predictor(model_key: str | None = None):
    key = model_key or default_model_key()
    if key not in MODEL_SPECS:
        raise ValueError(f"Unknown model: {key!r}. Choose one of: {', '.join(MODEL_ORDER)}")
    path = model_path(key)
    spec = MODEL_SPECS[key]
    if not path.exists():
        raise FileNotFoundError(
            f"No saved model for '{key}' at {path}. "
            f"Train it with `python scripts/{spec['script']}`."
        )
    if spec["family"] == "tfidf":
        return TfidfPredictor(key, path)
    device = os.environ.get("TICKET_MODEL_DEVICE", "auto")
    return NeuralPredictor(key, path, device)


def predict(text: str, threshold: float = DEFAULT_THRESHOLD, model_key: str | None = None):
    """Module-level entry point used by the UI and importable for tests."""
    key = model_key or default_model_key()
    try:
        predictor = get_predictor(key)
    except (FileNotFoundError, ValueError) as exc:
        return {}, [], f"### Model not available\n{exc}", f"_Model `{key}` could not be loaded._"
    return predictor.predict(text, threshold)


def predict_for_ui(text: str, threshold: float, model_key: str):
    key = model_key or default_model_key()
    top_probabilities, highlighted, status, details = predict(text, threshold, key)
    label = token_view_label(key) if key in MODEL_SPECS else ATTENTION_LABEL
    return top_probabilities, gr.update(value=highlighted, label=label), status, details


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="IT Ticket Router") as demo:
        gr.Markdown(
            "# IT Ticket Router: Ticket Classifiers\n"
            "Paste a support ticket to see the predicted category, confidence, top-3 alternatives, "
            "and the tokens the attention pooling layer focused on. Pick any of the six trained "
            "models from the dropdown; the TF-IDF baselines show probabilities only. Predictions "
            "below the confidence threshold are flagged for human triage instead of auto-routing.\n\n"
            "*Research demo: the models are trained on the IT Ticket Triage dataset (8 categories) "
            "and evaluated on an independent AI-generated synthetic test set (`dataset/synthetic.csv`). "
            "On real tickets from another helpdesk, accuracy can drop and confidence can be "
            "overconfident; see `reports/synthetic_evaluation.md` and `reports/abstention.md`.*"
        )
        with gr.Row():
            with gr.Column(scale=3):
                model = gr.Dropdown(
                    choices=MODEL_CHOICES,
                    value=default_model_key(),
                    label="Model",
                    info="Choose which trained model scores the ticket.",
                )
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
                    label=token_view_label(default_model_key()),
                    color_map=TOKEN_COLORS,
                    show_legend=True,
                    combine_adjacent=True,
                )
                details = gr.Markdown()

        inputs = [textbox, threshold, model]
        outputs = [label, highlighted, status, details]
        submit.click(predict_for_ui, inputs=inputs, outputs=outputs)
        textbox.submit(predict_for_ui, inputs=inputs, outputs=outputs)
        model.change(predict_for_ui, inputs=inputs, outputs=outputs)
        clear.click(
            lambda: (
                "",
                DEFAULT_THRESHOLD,
                {},
                gr.update(value=[], label=token_view_label(default_model_key())),
                "Paste a ticket and press **Classify**.",
                "",
            ),
            outputs=[textbox, threshold, label, highlighted, status, details],
        )
    return demo


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--model",
        choices=MODEL_ORDER,
        default=DEFAULT_MODEL,
        help="Model selected initially in the dropdown (default: full).",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Override the checkpoint/artifact path for the initial model.",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--share", action="store_true", help="Create a public Gradio share link")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    # Load the initial model eagerly so a missing artifact fails clearly before the UI opens.
    os.environ["TICKET_MODEL_NAME"] = args.model
    if args.checkpoint is not None:
        os.environ["TICKET_MODEL_CHECKPOINT"] = str(args.checkpoint)
    else:
        os.environ.pop("TICKET_MODEL_CHECKPOINT", None)
    os.environ["TICKET_MODEL_DEVICE"] = args.device
    get_predictor.cache_clear()
    try:
        predictor = get_predictor(args.model)
    except FileNotFoundError as exc:
        raise SystemExit(str(exc)) from exc
    location = f" on {predictor.device}" if predictor.device else ""
    print(f"Loaded model '{args.model}' ({predictor.display_name}) from {predictor.path}{location}")
    demo = build_demo()
    demo.launch(server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
