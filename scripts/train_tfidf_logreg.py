"""Train the TF-IDF + LogisticRegression baseline.

Uses word 1-2 gram TF-IDF features (min_df=2, up to 100,000 features) and a
linear LogisticRegression classifier on the same split as train.py (the
dataset split column when present, otherwise a stratified split).

Examples (run from the repository root):
    python scripts/train_tfidf_logreg.py
    python scripts/train_tfidf_logreg.py --skip-existing
"""

from __future__ import annotations

import time
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from model_utils import (
    load_supervised_split,
    parse_baseline_args,
    relative_to_root,
    save_artifact,
)

MODEL_KEY = "tfidf_logreg"


def main(argv: list[str] | None = None) -> None:
    args = parse_baseline_args(MODEL_KEY, argv)
    save_path = Path(args.save_path)
    train_texts, test_texts, train_labels, test_labels, classes = load_supervised_split(
        args.csv, args.target, args.text_cols, args.seed, args.split_col
    )

    seconds: float | None = None
    note = "trained this run"
    if args.skip_existing and save_path.exists():
        print(f"[skip] {MODEL_KEY}: reusing fitted baseline {save_path}")
        bundle = joblib.load(save_path)
        vectorizer = bundle["vectorizer"]
        classifier = bundle["classifier"]
        note = "reused existing model"
    else:
        start = time.perf_counter()
        vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=2,
            max_features=100_000,
            sublinear_tf=True,
            strip_accents="unicode",
        )
        x_train = vectorizer.fit_transform(train_texts)
        classifier = LogisticRegression(max_iter=2000, alpha=1.0)
        classifier.fit(x_train, train_labels)
        seconds = round(time.perf_counter() - start, 3)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {"vectorizer": vectorizer, "classifier": classifier, "classes": classes},
            save_path,
        )

    x_test = vectorizer.transform(test_texts)
    preds = classifier.predict(x_test)
    n_features = len(vectorizer.vocabulary_)
    metadata = {
        "n_params": n_features,
        "seconds": seconds,
        "note": f"{note}; word 1-2 grams, min_df=2, {n_features:,} features",
        "model_path": relative_to_root(save_path),
    }
    save_artifact(
        MODEL_KEY,
        classes,
        test_labels,
        preds,
        metadata=metadata,
        results_dir=args.results_dir,
        figures_dir=args.figures_dir,
    )


if __name__ == "__main__":
    main()
