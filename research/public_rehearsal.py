"""Rehearse the frozen method on unlabelled files without changing the shipped scorer."""
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
from threadpoolctl import threadpool_limits

from ghostprint.scoring import load_model, read_files, read_tape, score_day, write_csv
from sequence_study import VARIANTS, load, score_fold, sequence

PUBLIC = Path("data/public_test")


def rehearse():
    sessions = load(16)
    sessions["public"] = []
    baseline = load_model()
    previous = {}
    for row in read_files(PUBLIC).iter_rows(named=True):
        key = row["file_id"]
        tape = read_tape(PUBLIC, row)
        day = sequence(tape, row)
        expected = tape.filter(pl.col("msg_type") == "PLACE")["order_id"].unique(maintain_order=True)
        if not day["order_id"].equals(expected) or not len(day):
            raise ValueError(f"Placement mismatch for {key}")
        sessions["public"].append((key, day))
        previous[key] = set(score_day(tape, row, baseline)["order_id"].head(20))

    sums = {key: np.zeros(day.height) for key, day in sessions["public"]}
    for first in range(0, 15, 3):
        block = slice(first, first + 3)
        for key, _, scores in score_fold(sessions, "public", block, VARIANTS["both"], True):
            sums[key] += pl.Series(scores).rank(method="average").to_numpy()

    overlaps = []
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "ranked.csv"
        with path.open("w", encoding="utf-8", newline="") as out:
            for i, (key, day) in enumerate(sessions["public"]):
                ranked = day.select("order_id").with_columns(
                    pl.lit(key).alias("file_id"), pl.Series("score", sums[key] / 5)
                ).sort("score", descending=True, maintain_order=True)
                write_csv(ranked, out, header=i == 0)
                overlaps.append(len(previous[key].intersection(ranked["order_id"].head(20))))
        result = pl.read_csv(path, schema={"file_id": pl.String, "order_id": pl.String, "score": pl.Float64})
        if result.height != sum(len(v) for v in sums.values()) or not result["score"].is_finite().all():
            raise ValueError("Incomplete or nonfinite results")
        parts = result.partition_by("file_id", maintain_order=True)
        for (key, day), part in zip(sessions["public"], parts, strict=True):
            idx = np.argsort(-sums[key], kind="stable")
            if (part["file_id"][0] != key or not part["order_id"].equals(day["order_id"].gather(idx))
                    or not np.array_equal(part["score"].to_numpy(), sums[key][idx] / 5)):
                raise ValueError(f"CSV mismatch for {key}")
        print("files, rows, SHA256", len(parts), result.height, hashlib.sha256(path.read_bytes()).hexdigest())
        print("top-20 overlap with", baseline.version, sum(overlaps), "range", min(overlaps), max(overlaps))


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        rehearse()
