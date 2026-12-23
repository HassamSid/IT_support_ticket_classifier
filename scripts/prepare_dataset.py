"""Download the IT Ticket Triage dataset from Hugging Face and save one CSV.

Source: https://huggingface.co/datasets/shreyabatra6/it-ticket-triage (Apache-2.0).
The dataset has official train / validation / test splits whose template IDs are
disjoint across splits. This script reads the Hugging Face datasets-server rows
API (no extra dependencies) and writes a single CSV with a ``split`` column:

    id,subject,body,category,priority,source,template_id,split

Examples (run from the repository root):
    python scripts/prepare_dataset.py
    python scripts/prepare_dataset.py --output dataset/it_ticket_triage.csv
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET = "shreyabatra6/it-ticket-triage"
DEFAULT_OUTPUT = PROJECT_ROOT / "dataset" / "it_ticket_triage.csv"
DEFAULT_SPLITS = ["train", "validation", "test"]
ROWS_API = "https://datasets-server.huggingface.co/rows"
EXPECTED_COLUMNS = [
    "id",
    "subject",
    "body",
    "category",
    "priority",
    "source",
    "template_id",
]


def fetch_rows(dataset: str, split: str, page_size: int, retries: int = 4) -> list[dict]:
    rows: list[dict] = []
    offset = 0
    while True:
        params = urllib.parse.urlencode(
            {
                "dataset": dataset,
                "config": "default",
                "split": split,
                "offset": offset,
                "length": page_size,
            }
        )
        url = f"{ROWS_API}?{params}"
        last_error: Exception | None = None
        for attempt in range(retries):
            try:
                with urllib.request.urlopen(url, timeout=60) as response:
                    payload = json.loads(response.read().decode("utf-8"))
                break
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
                last_error = exc
                if attempt + 1 == retries:
                    raise SystemExit(f"Failed to fetch {dataset}/{split}: {last_error}")
                time.sleep(1.5 * (attempt + 1))
        else:  # pragma: no cover - loop either breaks or raises above
            raise SystemExit(f"Failed to fetch {dataset}/{split}: {last_error}")

        batch = payload.get("rows", [])
        if not batch:
            break
        rows.extend(item["row"] for item in batch)
        offset += len(batch)
        total = payload.get("num_rows_total")
        print(f"  {split}: {len(rows):,}" + (f" / {total:,}" if total is not None else ""))
        if total is not None and len(rows) >= int(total):
            break
        if len(batch) < page_size:
            break
    return rows


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--dataset", default=DEFAULT_DATASET, help="Hugging Face dataset id")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Output CSV path")
    parser.add_argument(
        "--splits", nargs="+", default=DEFAULT_SPLITS, help="Dataset splits to combine"
    )
    parser.add_argument("--page-size", type=int, default=100)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    frames: list[pd.DataFrame] = []
    for split in args.splits:
        print(f"Fetching {args.dataset} [{split}] ...")
        rows = fetch_rows(args.dataset, split, args.page_size)
        frame = pd.DataFrame(rows)
        frames.append(frame)
    df = pd.concat(frames, ignore_index=True)
    missing = [column for column in EXPECTED_COLUMNS if column not in df.columns]
    if missing:
        raise SystemExit(f"Downloaded data is missing expected columns: {missing}")

    df = df[EXPECTED_COLUMNS].copy()
    # Keep the split name explicitly so training reproduces the official splits.
    df["split"] = pd.concat(
        [pd.Series([split] * len(frame)) for split, frame in zip(args.splits, frames)],
        ignore_index=True,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)
    print(f"\nSaved {len(df):,} tickets to {args.output}")
    print(f"Categories : {df['category'].value_counts().to_dict()}")
    print(f"Splits     : {df['split'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
