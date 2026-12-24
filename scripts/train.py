"""Train a PyTorch attention-based ticket classifier.

Default task: predict ``category`` from ``subject`` + ``body`` in the IT Ticket
Triage dataset (``dataset/it_ticket_triage.csv``). The dataset ships official
template-disjoint train / validation / test splits in the ``split`` column.

The script is dataset-agnostic; point ``--csv``, ``--target``, ``--text-cols``
and optionally ``--split-col`` at any CSV with a label column, one or more text
columns, and optionally a split column. Without a split column it falls back to
a stratified 70 / 15 / 15 split.

Examples (run from the repository root):
    python scripts/train.py
    python scripts/train.py --epochs 30 --batch-size 128
    python scripts/train.py --csv dataset/it_ticket_triage.csv \\
        --target category --text-cols subject body \\
        --save-path models/it_ticket_triage_attention.pt

Model overview:
    token + positional embeddings
    -> N x AttentionBlock (multi-head self-attention + feed-forward, pre-norm, residuals)
    -> AttentionPooling (learned token-level attention, padding-aware)
    -> linear classification head
"""

from __future__ import annotations

import argparse
import math
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

SCRIPTS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPTS_DIR.parent
DEFAULT_CSV = PROJECT_ROOT / "dataset" / "it_ticket_triage.csv"
DEFAULT_SAVE_PATH = PROJECT_ROOT / "models" / "it_ticket_triage_attention.pt"
DEFAULT_TARGET = "category"
DEFAULT_TEXT_COLS = ["subject", "body"]
DEFAULT_SPLIT_COL = "split"
SPLIT_ALIASES = {
    "train": "train",
    "training": "train",
    "validation": "validation",
    "valid": "validation",
    "val": "validation",
    "dev": "validation",
    "test": "test",
    "testing": "test",
}

PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"
PAD_IDX = 0
UNK_IDX = 1
TOKEN_RE = re.compile(r"[a-z0-9_]+")


# ---------------------------------------------------------------------------
# Text processing
# ---------------------------------------------------------------------------


def tokenize(text: str) -> list[str]:
    """Lowercase and split into word tokens.

    ``{product_purchased}`` becomes the single token ``product_purchased``.
    """
    return TOKEN_RE.findall(str(text).lower())


def build_text(df: pd.DataFrame, text_cols: list[str]) -> pd.Series:
    """Concatenate the chosen text columns (subject, description, ...) into one string."""
    missing = [c for c in text_cols if c not in df.columns]
    if missing:
        raise SystemExit(
            f"Text column(s) {missing} not found. Available columns: {list(df.columns)}"
        )
    parts = [df[c].fillna("").astype(str) for c in text_cols]
    text = parts[0]
    for part in parts[1:]:
        text = text.str.cat(part, sep=" \n ")
    return text


def build_vocab(texts: pd.Series, min_freq: int, max_size: int | None) -> dict[str, int]:
    """Create token -> index mapping from the training texts only."""
    counts = Counter(token for text in texts for token in tokenize(text))
    vocab = {PAD_TOKEN: PAD_IDX, UNK_TOKEN: UNK_IDX}
    for token, count in counts.most_common():
        if count < min_freq:
            break
        if max_size is not None and len(vocab) >= max_size:
            break
        vocab[token] = len(vocab)
    return vocab


def encode(text: str, vocab: dict[str, int], max_len: int) -> list[int]:
    ids = [vocab.get(token, UNK_IDX) for token in tokenize(text)][:max_len]
    return ids or [UNK_IDX]


class TicketDataset(Dataset):
    def __init__(
        self,
        texts: pd.Series,
        labels: np.ndarray,
        vocab: dict[str, int],
        max_len: int,
    ) -> None:
        self.texts = texts.tolist()
        self.labels = labels
        self.vocab = vocab
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        ids = torch.tensor(encode(self.texts[idx], self.vocab, self.max_len), dtype=torch.long)
        return ids, torch.tensor(self.labels[idx], dtype=torch.long)


def collate_fn(
    batch: list[tuple[torch.Tensor, torch.Tensor]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pad a batch to its longest sequence and build a validity mask."""
    sequences, labels = zip(*batch)
    lengths = torch.tensor([len(seq) for seq in sequences], dtype=torch.long)
    input_ids = nn.utils.rnn.pad_sequence(sequences, batch_first=True, padding_value=PAD_IDX)
    positions = torch.arange(input_ids.size(1)).unsqueeze(0)
    attention_mask = positions < lengths.unsqueeze(1)  # True = real token
    return input_ids, attention_mask, torch.stack(labels)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


class AttentionBlock(nn.Module):
    """Pre-norm transformer-style block: multi-head self-attention + feed-forward.

    Both sub-layers use a residual connection. Padded positions are excluded as
    attention keys via ``key_padding_mask`` so real tokens never attend to them.
    """

    def __init__(self, dim: int, num_heads: int, ff_dim: int, dropout: float) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.dropout1 = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(dim)
        self.feed_forward = nn.Sequential(
            nn.Linear(dim, ff_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor) -> torch.Tensor:
        # key_padding_mask: (batch, seq_len) with True at padded positions.
        h = self.norm1(x)
        attended, _ = self.attn(h, h, h, key_padding_mask=key_padding_mask)
        x = x + self.dropout1(attended)
        x = x + self.feed_forward(self.norm2(x))
        return x


class AttentionPooling(nn.Module):
    """Additive (Bahdanau-style) attention over token states.

    score_t = v^T tanh(W h_t), padded tokens get -inf before the softmax, and the
    pooled vector is the weighted sum of token states. Weights are returned so the
    model stays inspectable.
    """

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, dim)
        self.score = nn.Linear(dim, 1, bias=False)

    def forward(
        self, x: torch.Tensor, attention_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        scores = self.score(torch.tanh(self.proj(x))).squeeze(-1)  # (batch, seq_len)
        scores = scores.masked_fill(~attention_mask, float("-inf"))
        weights = torch.softmax(scores, dim=1)
        pooled = torch.sum(weights.unsqueeze(-1) * x, dim=1)
        return pooled, weights


class MeanPooling(nn.Module):
    """Masked mean over token states, used as the ablation baseline for AttentionPooling."""

    def forward(
        self, x: torch.Tensor, attention_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mask = attention_mask.unsqueeze(-1).to(x.dtype)
        pooled = (x * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        weights = (mask / mask.sum(dim=1, keepdim=True).clamp(min=1.0)).squeeze(-1)
        return pooled, weights


class TicketAttentionClassifier(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        emb_dim: int = 128,
        num_heads: int = 4,
        ff_dim: int = 256,
        num_layers: int = 2,
        dropout: float = 0.2,
        max_len: int = 256,
        pooling: str = "attention",
    ) -> None:
        super().__init__()
        if pooling not in {"attention", "mean"}:
            raise ValueError(f"Unknown pooling: {pooling!r}")
        self.emb_dim = emb_dim
        self.max_len = max_len
        self.pooling_type = pooling

        self.token_embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD_IDX)
        self.position_embedding = nn.Embedding(max_len, emb_dim)
        self.embedding_dropout = nn.Dropout(dropout)

        self.blocks = nn.ModuleList(
            [AttentionBlock(emb_dim, num_heads, ff_dim, dropout) for _ in range(num_layers)]
        )
        self.final_norm = nn.LayerNorm(emb_dim)
        self.pooling: nn.Module = (
            AttentionPooling(emb_dim) if pooling == "attention" else MeanPooling()
        )
        self.head_dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(emb_dim, num_classes)

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, seq_len = input_ids.shape
        positions = (
            torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(batch_size, seq_len)
        )

        x = self.token_embedding(input_ids) * math.sqrt(self.emb_dim)
        x = x + self.position_embedding(positions)
        x = self.embedding_dropout(x)
        x = x * attention_mask.unsqueeze(-1)

        key_padding_mask = ~attention_mask
        for block in self.blocks:
            x = block(x, key_padding_mask)
            x = x * attention_mask.unsqueeze(-1)

        x = self.final_norm(x)
        pooled, attn_weights = self.pooling(x, attention_mask)
        logits = self.classifier(self.head_dropout(pooled))
        return logits, attn_weights


# ---------------------------------------------------------------------------
# Training / evaluation
# ---------------------------------------------------------------------------


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    num_classes: int,
) -> dict[str, float | np.ndarray]:
    model.eval()
    total_loss = 0.0
    total = 0
    all_preds: list[torch.Tensor] = []
    all_targets: list[torch.Tensor] = []

    for input_ids, attention_mask, labels in loader:
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)
        labels = labels.to(device)

        logits, _ = model(input_ids, attention_mask)
        loss = F.cross_entropy(logits, labels, reduction="sum")
        total_loss += loss.item()
        total += labels.size(0)
        all_preds.append(logits.argmax(dim=-1).cpu())
        all_targets.append(labels.cpu())

    preds = torch.cat(all_preds).numpy()
    targets = torch.cat(all_targets).numpy()
    return {
        "loss": total_loss / max(total, 1),
        "accuracy": accuracy_score(targets, preds),
        "macro_f1": f1_score(targets, preds, average="macro", labels=list(range(num_classes)), zero_division=0),
        "preds": preds,
        "targets": targets,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV, help="Path to the CSV dataset")
    parser.add_argument("--target", default=DEFAULT_TARGET, help="Name of the label column")
    parser.add_argument(
        "--text-cols",
        nargs="+",
        default=DEFAULT_TEXT_COLS,
        help="Column(s) concatenated to form the model input text",
    )
    parser.add_argument(
        "--split-col",
        default=DEFAULT_SPLIT_COL,
        help="Optional split column with train/validation/test values; falls back to stratified split when absent",
    )
    parser.add_argument("--save-path", type=Path, default=DEFAULT_SAVE_PATH, help="Where to save the best checkpoint")

    # Data / model
    parser.add_argument("--max-len", type=int, default=256, help="Maximum tokens per ticket")
    parser.add_argument("--min-freq", type=int, default=2, help="Minimum token frequency for the vocabulary")
    parser.add_argument("--max-vocab", type=int, default=30000, help="Maximum vocabulary size")
    parser.add_argument("--emb-dim", type=int, default=128)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--ff-dim", type=int, default=256)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument(
        "--pooling",
        choices=["attention", "mean"],
        default="attention",
        help="Token pooling: learned attention (default) or masked mean (ablation)",
    )

    # Optimization
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--patience", type=int, default=5, help="Early stopping patience (epochs)")

    # Split / runtime
    parser.add_argument("--val-size", type=float, default=0.15)
    parser.add_argument("--test-size", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", help="'auto', 'cpu', 'cuda' or 'cuda:0'")
    parser.add_argument("--show-attention", action="store_true", help="Print top attended tokens for one test ticket")
    return parser.parse_args(argv)


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def normalize_splits(values: pd.Series) -> pd.Series:
    """Map common split names to train / validation / test."""
    normalized = values.astype(str).str.strip().str.lower().map(SPLIT_ALIASES)
    if normalized.isna().any():
        unknown = sorted(values[normalized.isna()].astype(str).unique().tolist())
        raise SystemExit(f"Unknown split value(s): {unknown}")
    missing = sorted({"train", "validation", "test"} - set(normalized.unique()))
    if missing:
        raise SystemExit(f"Split column is missing required split(s): {missing}")
    return normalized


def split_data(
    texts: pd.Series,
    labels: np.ndarray,
    val_size: float = 0.15,
    test_size: float = 0.15,
    seed: int = 42,
    splits: pd.Series | None = None,
) -> tuple[pd.Series, pd.Series, pd.Series, np.ndarray, np.ndarray, np.ndarray]:
    """Use the dataset's split column when supplied, else stratified 70 / 15 / 15."""
    labels = np.asarray(labels)
    if splits is not None:
        texts_reset = texts.reset_index(drop=True)
        split_values = normalize_splits(pd.Series(splits).reset_index(drop=True))
        if len(split_values) != len(texts_reset):
            raise SystemExit("Split column length does not match dataset rows")
        split_array = split_values.to_numpy()
        train_mask = split_array == "train"
        val_mask = split_array == "validation"
        test_mask = split_array == "test"
        return (
            texts_reset[train_mask],
            texts_reset[val_mask],
            texts_reset[test_mask],
            labels[train_mask],
            labels[val_mask],
            labels[test_mask],
        )

    train_texts, rest_texts, train_labels, rest_labels = train_test_split(
        texts, labels, test_size=val_size + test_size, random_state=seed, stratify=labels
    )
    val_fraction = test_size / (val_size + test_size)
    val_texts, test_texts, val_labels, test_labels = train_test_split(
        rest_texts, rest_labels, test_size=val_fraction, random_state=seed, stratify=rest_labels
    )
    return train_texts, val_texts, test_texts, train_labels, val_labels, test_labels


def load_training_frame(
    csv_path: Path,
    target: str = DEFAULT_TARGET,
    text_cols: list[str] | None = None,
    split_col: str | None = DEFAULT_SPLIT_COL,
) -> tuple[pd.DataFrame, pd.Series, np.ndarray, list[str], pd.Series | None]:
    """Load a CSV, build model text, encode labels, and return the optional splits."""
    text_cols = list(DEFAULT_TEXT_COLS if text_cols is None else text_cols)
    if not Path(csv_path).exists():
        raise SystemExit(f"Dataset not found: {csv_path}")
    df = pd.read_csv(csv_path)
    if target not in df.columns:
        raise SystemExit(
            f"Target column '{target}' not found. Available columns: {list(df.columns)}"
        )
    missing_text = [column for column in text_cols if column not in df.columns]
    if missing_text:
        raise SystemExit(
            f"Text column(s) {missing_text} not found. Available columns: {list(df.columns)}"
        )
    df = df.dropna(subset=[target]).reset_index(drop=True)
    df[target] = df[target].astype(str)
    texts = build_text(df, text_cols)
    classes = sorted(df[target].unique())
    class_to_idx = {name: i for i, name in enumerate(classes)}
    labels = df[target].map(class_to_idx).to_numpy(dtype=np.int64)
    split_values = df[split_col] if split_col and split_col in df.columns else None
    return df, texts, labels, classes, split_values


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    set_seed(args.seed)
    device = resolve_device(args.device)

    if not args.csv.exists():
        raise SystemExit(f"Dataset not found: {args.csv}")
    if not 0 < args.val_size < 1 or not 0 < args.test_size < 1 or args.val_size + args.test_size >= 1:
        raise SystemExit("--val-size and --test-size must be in (0, 1) and sum to less than 1")

    df, texts, labels, classes, split_values = load_training_frame(
        args.csv, args.target, args.text_cols, args.split_col
    )
    if split_values is not None:
        split_source = f"dataset split column '{args.split_col}'"
    else:
        split_source = (
            f"stratified {int((1 - args.val_size - args.test_size) * 100)} / "
            f"{int(args.val_size * 100)} / {int(args.test_size * 100)} "
            f"split (seed {args.seed})"
        )

    train_texts, val_texts, test_texts, train_labels, val_labels, test_labels = split_data(
        texts, labels, args.val_size, args.test_size, args.seed, splits=split_values
    )

    vocab = build_vocab(train_texts, args.min_freq, args.max_vocab)
    collate = collate_fn
    train_loader = DataLoader(
        TicketDataset(train_texts, train_labels, vocab, args.max_len),
        batch_size=args.batch_size, shuffle=True, collate_fn=collate,
    )
    val_loader = DataLoader(
        TicketDataset(val_texts, val_labels, vocab, args.max_len),
        batch_size=args.batch_size * 2, shuffle=False, collate_fn=collate,
    )
    test_loader = DataLoader(
        TicketDataset(test_texts, test_labels, vocab, args.max_len),
        batch_size=args.batch_size * 2, shuffle=False, collate_fn=collate,
    )

    token_counts = texts.map(lambda t: len(tokenize(t)))
    print(f"Dataset      : {args.csv}")
    print(f"Split source : {split_source}")
    print(f"Rows         : {len(df)}  (train {len(train_texts)} / val {len(val_texts)} / test {len(test_texts)})")
    print(f"Input text   : {' + '.join(args.text_cols)}")
    print(f"Target       : {args.target} -> {len(classes)} classes: {classes}")
    print(f"Class counts : {df[args.target].value_counts().to_dict()}")
    print(f"Tokens/ticket: mean {token_counts.mean():.1f}, median {int(token_counts.median())}, max {token_counts.max()}")
    print(f"Vocabulary   : {len(vocab)} tokens (truncated/padded to {args.max_len})")
    print(f"Device       : {device}" + (f" ({torch.cuda.get_device_name(device)})" if device.type == "cuda" else ""))

    model = TicketAttentionClassifier(
        vocab_size=len(vocab),
        num_classes=len(classes),
        emb_dim=args.emb_dim,
        num_heads=args.num_heads,
        ff_dim=args.ff_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
        max_len=args.max_len,
        pooling=args.pooling,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"Model        : TicketAttentionClassifier ({n_params:,} parameters, "
        f"{args.num_layers} attention blocks, {args.pooling} pooling)\n"
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.01)

    args.save_path.parent.mkdir(parents=True, exist_ok=True)
    best_f1 = -1.0
    best_epoch = 0
    epochs_without_improvement = 0

    print(f"{'Epoch':>5} | {'train_loss':>10} | {'train_acc':>9} | {'val_loss':>8} | {'val_acc':>7} | {'val_macroF1':>11} | {'lr':>9}")
    print("-" * 78)

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        running_correct = 0
        running_total = 0

        for input_ids, attention_mask, labels_batch in train_loader:
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            labels_batch = labels_batch.to(device)

            optimizer.zero_grad(set_to_none=True)
            logits, _ = model(input_ids, attention_mask)
            loss = F.cross_entropy(logits, labels_batch, label_smoothing=args.label_smoothing)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            running_loss += loss.item() * labels_batch.size(0)
            running_correct += (logits.argmax(dim=-1) == labels_batch).sum().item()
            running_total += labels_batch.size(0)

        scheduler.step()
        train_loss = running_loss / running_total
        train_acc = running_correct / running_total
        val = evaluate(model, val_loader, device, len(classes))
        current_lr = optimizer.param_groups[0]["lr"]

        marker = ""
        if val["macro_f1"] > best_f1 + 1e-4:
            best_f1 = float(val["macro_f1"])
            best_epoch = epoch
            epochs_without_improvement = 0
            marker = " *"
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": {
                        "vocab": vocab,
                        "classes": classes,
                        "text_cols": list(args.text_cols),
                        "target_col": args.target,
                        "split_col": args.split_col,
                        "max_len": args.max_len,
                        "emb_dim": args.emb_dim,
                        "num_heads": args.num_heads,
                        "ff_dim": args.ff_dim,
                        "num_layers": args.num_layers,
                        "dropout": args.dropout,
                        "pooling": args.pooling,
                    },
                    "metrics": {
                        "epoch": epoch,
                        "n_params": int(n_params),
                        "val_loss": float(val["loss"]),
                        "val_accuracy": float(val["accuracy"]),
                        "val_macro_f1": float(val["macro_f1"]),
                    },
                },
                args.save_path,
            )
        else:
            epochs_without_improvement += 1

        print(
            f"{epoch:>5} | {train_loss:>10.4f} | {train_acc:>9.3f} | {val['loss']:>8.4f} | "
            f"{val['accuracy']:>7.3f} | {val['macro_f1']:>11.3f} | {current_lr:>9.2e}{marker}"
        )

        if epochs_without_improvement >= args.patience:
            print(f"\nEarly stopping: no validation improvement for {args.patience} epochs.")
            break

    # Restore the best checkpoint and evaluate once on the held-out test set.
    checkpoint = torch.load(args.save_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    test = evaluate(model, test_loader, device, len(classes))
    checkpoint["test_metrics"] = {
        "loss": float(test["loss"]),
        "accuracy": float(test["accuracy"]),
        "macro_f1": float(test["macro_f1"]),
    }
    torch.save(checkpoint, args.save_path)

    print(f"\nBest epoch   : {best_epoch} (val macro F1 {best_f1:.3f})")
    print(f"Checkpoint   : {args.save_path}")
    print(f"Test loss    : {test['loss']:.4f}")
    print(f"Test accuracy: {test['accuracy']:.3f}")
    print(f"Test macro F1: {test['macro_f1']:.3f}")
    print(f"\nClassification report ({args.target}):")
    print(
        classification_report(
            test["targets"],
            test["preds"],
            labels=list(range(len(classes))),
            target_names=classes,
            digits=3,
            zero_division=0,
        )
    )
    print("Confusion matrix (rows = true, cols = predicted):")
    matrix = confusion_matrix(test["targets"], test["preds"], labels=list(range(len(classes))))
    header = " " * 22 + "".join(f"{name[:12]:>14}" for name in classes)
    print(header)
    for name, row in zip(classes, matrix):
        print(f"{name[:20]:<22}" + "".join(f"{count:>14d}" for count in row))

    if args.show_attention:
        model.eval()
        sample_text = test_texts.iloc[0]
        sample_ids = torch.tensor([encode(sample_text, vocab, args.max_len)], dtype=torch.long, device=device)
        sample_mask = torch.ones_like(sample_ids, dtype=torch.bool)
        with torch.no_grad():
            logits, attn_weights = model(sample_ids, sample_mask)
        weights = attn_weights[0].cpu().numpy()
        tokens = tokenize(sample_text)[: args.max_len]
        top = np.argsort(-weights)[:10]
        print(f"\nAttention example (true: {classes[test_labels[0]]}, predicted: {classes[int(logits.argmax())]})")
        print("Top attended tokens:", ", ".join(f"{tokens[i]} ({weights[i]:.2f})" for i in top))


if __name__ == "__main__":
    main()
