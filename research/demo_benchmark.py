"""Reproduce the demo's review yield on the 16 GSK simulations."""
from pathlib import Path
from statistics import mean

import polars as pl
from sklearn.metrics import average_precision_score

from ghostprint.scoring import load_model, read_files, read_tape, score_day


def main():
    root = Path("data/train")
    model = load_model()
    files = read_files(root).filter(pl.col("symbol") == "GSK")
    if files.height != 16 or set(files["file_id"]).intersection(model.training_files):
        raise ValueError("Expected 16 GSK simulations excluded from model fitting")
    labels = pl.scan_parquet(root / "labels.parquet")
    budget = 20
    results = {"rule": [], "score": []}
    total = positives = genuine_cancelled = 0
    print(model.version)
    print("file_id orders spoofs genuine_cancelled rule_hits model_hits")
    for row in files.iter_rows(named=True):
        key = row["file_id"]
        ranked = score_day(read_tape(root, row), row, model)
        truth = labels.filter(pl.col("file_id") == key).select("order_id", "label").collect()
        day = ranked.join(truth, on="order_id", validate="1:1", maintain_order="left")
        if (day.height != ranked.height or day.height != truth.height or day.height < budget
                or day["label"].null_count() or not day["label"].is_in([0, 1]).all()):
            raise ValueError(f"{key}: incomplete or invalid benchmark data")
        spoofs = day["label"].sum()
        cancelled = day.filter(pl.col("cancel") & (pl.col("label") == 0)).height
        total += day.height
        positives += spoofs
        genuine_cancelled += cancelled
        for column, sessions in results.items():
            queue = day if column == "score" else day.sort(
                [column, "start"], descending=[True, False]
            )
            hits = queue["label"].head(budget).sum()
            sessions.append((hits, average_precision_score(day["label"], day[column])))
        print(key, day.height, spoofs, cancelled, *(s[-1][0] for s in results.values()))

    print(f"{total:,} orders, {positives:,} spoofs, {genuine_cancelled:,} genuine cancellations")
    reviews = budget * files.height
    for column, sessions in results.items():
        counts, aps = zip(*sessions)
        hits = sum(counts)
        print(f"{column}: {hits}/{reviews} hits ({min(counts)}–{max(counts)} per session), "
              f"{reviews - hits} false alerts, precision {hits/reviews:.2%}, "
              f"pooled recall {hits/positives:.2%}, mean AP {mean(aps):.6f}")


if __name__ == "__main__":
    main()
