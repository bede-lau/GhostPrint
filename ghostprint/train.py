"""Fit the development baseline using all local seeds in eligible groups."""
import argparse
from pathlib import Path
import pickle

import polars as pl
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from .scoring import FEATURES, WEIGHTS, features, read_files, read_tape

TRAIN_SYMBOLS = ("700", "939", "LLOY")


def train(root: Path, output: Path) -> None:
    files = read_files(root)
    labels = pl.scan_parquet(root / "labels.parquet")
    days, ids = [], []
    for symbol in TRAIN_SYMBOLS:
        group = files.filter(pl.col("symbol") == symbol)
        before = len(ids)
        for row in group.iter_rows(named=True):
            key = row["file_id"]
            if not (root / "features" / f"{key}.parquet").is_file():
                continue
            orders = features(read_tape(root, row), row)
            truth = (labels.filter(pl.col("file_id") == key)
                     .select("order_id", "label").collect())
            day = orders.join(truth, on="order_id", validate="1:1", maintain_order="left")
            if (day.height != orders.height or day.height != truth.height or
                    day["label"].null_count() or not day["label"].is_in([0, 1]).all()):
                raise ValueError(f"{key}: invalid labels or mismatched placed keys")
            days.append(day.select(*FEATURES, "label"))
            ids.append(key)
        if before == len(ids):
            raise ValueError(f"No local training day for {symbol}")
        print(f"{symbol}: {len(ids)-before}/{group.height} files")
    dataset = pl.concat(days)
    if dataset["label"].n_unique() != 2:
        raise ValueError("Training requires both classes")
    estimator = HistGradientBoostingClassifier(
        max_iter=65, max_leaf_nodes=12, learning_rate=0.09, l2_regularization=1.0,
        min_samples_leaf=30, early_stopping=False, random_state=42,
    )
    with threadpool_limits(limits=4):
        estimator.fit(dataset.select(FEATURES).to_numpy(), dataset["label"].to_numpy())
    output.write_bytes(pickle.dumps((FEATURES, tuple(ids), estimator), protocol=5))
    print(f"{dataset.height} orders, {dataset['label'].sum()} positives -> {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=WEIGHTS)
    args = parser.parse_args()
    train(args.input, args.output)
