"""Frozen HKEX 388 comparison. No tuning or model writes."""
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from ghostprint.scoring import FEATURES, read_files, read_tape
from sequence_study import ROOT, SYMBOLS, VARIANTS, load, score_fold, sequence

RESERVE = Path("data/reserve")
HELD = "388"
C = pl.col


def assess(day, scores):
    positives = day["label"].to_numpy()
    selected = day[np.argsort(-scores, kind="stable")[:20]]
    hits = selected.filter(C("label") == 1)
    return {
        "ap": average_precision_score(positives, scores),
        "hits": hits.height,
        "fp": selected.height - hits.height,
        "episodes": hits["episode_id"].drop_nulls().n_unique(),
        "recall": hits.height / positives.sum(),
    }


def main():
    if not (RESERVE / "READY").is_file():
        raise SystemExit("Reserve download incomplete")
    rows = read_files(ROOT).filter(C("symbol") == HELD)
    if rows.height != 16 or rows.select("exchange", "date").unique().height != 1:
        raise ValueError("Expected the 16 HKEX 388 sessions")
    if not all((RESERVE / "features" / f"{key}.parquet").is_file() for key in rows["file_id"]):
        raise ValueError("Missing reserved files")
    sessions = load(16)
    if set(sessions) != set(SYMBOLS) or HELD in sessions:
        raise ValueError("Expected all four development groups only")
    sessions[HELD] = []
    for row in rows.iter_rows(named=True):
        frame = sequence(read_tape(RESERVE, row), row)
        sessions[HELD].append((row["file_id"], frame))

    # score_fold excludes the entire held symbol from every fit.
    with threadpool_limits(limits=4):
        base = {key: scores for key, _, scores in score_fold(sessions, HELD, slice(1), FEATURES, False)}
        ranks = {key: np.zeros(day.height) for key, day in sessions[HELD]}
        for first in range(0, 15, 3):
            block = slice(first, first + 3)
            for key, _, scores in score_fold(sessions, HELD, block, VARIANTS["both"], True):
                ranks[key] += pl.Series(scores).rank(method="average").to_numpy()

    # The held labels enter only after both predictions have been fixed for all sessions.
    truth = pl.scan_parquet(ROOT / "labels.parquet")
    results = []
    for key, features in sessions[HELD]:
        labels = truth.filter(C("file_id") == key).select("order_id", "label", "episode_id").collect()
        day = features.select("order_id").join(labels, on="order_id", validate="1:1", maintain_order="left")
        if (day.height != labels.height or day.height != features.height or day["label"].null_count()
                or not day["label"].is_in([0, 1]).all() or not day["label"].sum()):
            raise ValueError(f"Incomplete truth for {key}")
        available = day.filter(C("label") == 1)["episode_id"].drop_nulls().n_unique()
        ref = assess(day, base[key])
        ens = assess(day, ranks[key] / 5)
        results.append((ref, ens))
        print(f"| {key} | {day.height} | {day['label'].sum()} | {available} | "
              f"{ref['ap']:.6f} | {ens['ap']:.6f} | {ref['hits']} / {ens['hits']} | "
              f"{ref['fp']} / {ens['fp']} | {ref['episodes']} / {ens['episodes']} |")

    for metric in ("ap", "hits", "fp", "episodes", "recall"):
        values = np.array([[r[metric], e[metric]] for r, e in results])
        delta = values[:, 1] - values[:, 0]
        print(metric, "mean", values.mean(axis=0), "sum", values.sum(axis=0),
              "higher/tie/lower", (delta > 0).sum(), (delta == 0).sum(), (delta < 0).sum())


if __name__ == "__main__":
    main()
