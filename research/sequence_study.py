"""Offline grouped ablation of order-pair timing. No model or prediction writes."""
import argparse
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from ghostprint.scoring import FEATURES, features, read_files, read_tape

ROOT = Path("data/train")
SYMBOLS = ("700", "939", "GSK", "LLOY")
C = pl.col


def sequence(tape, row):
    orders = features(tape, row)
    start, end = (orders[c].to_numpy() for c in ("start", "end"))
    side, price, cancel = (orders[c].to_numpy() for c in ("side", "price", "cancel"))
    ts = tape["timestamp"].cast(pl.Datetime("ns")).cast(pl.Int64).to_numpy()
    a, b = ts[start], ts[end]
    n = len(orders)
    gap = {name: np.full(n, np.inf) for name in
           ("entry", "exit", "joint", "twin_size", "mirror", "duration")}
    lots = orders["lots"].to_numpy()
    count = np.zeros(n, dtype=np.int16)
    # Symmetric comparisons in first placement order. Each unordered pair appears once.
    for k in range(1, 9):
        i, j = slice(None, -k), slice(k, None)
        da = a[j] - a[i]
        db = np.abs(b[j] - b[i])
        dx = np.rint(np.abs(price[j] - price[i]) / row["tick_size"])
        layer = (side[i] == side[j]) & (dx >= 1) & (dx <= 4)
        removed = layer & cancel[i] & cancel[j]
        joint = np.maximum(da, db)
        near = removed & (joint <= 100_000_000)
        count[i] += near
        count[j] += near
        for name, mask, value in (
            ("entry", layer, da), ("exit", removed, db), ("joint", removed, joint),
            ("twin_size", layer & (lots[i] == lots[j]), da),
            ("mirror", side[i] != side[j], joint),
            ("duration", removed & (da <= 10_000_000_000), np.abs((b[j] - b[i]) - da)),
        ):
            for idx in (i, j):
                np.minimum(gap[name][idx], value, out=gap[name][idx], where=mask)
    extra = {name: np.where(np.isfinite(v), v / 1e6, np.nan) for name, v in gap.items()}
    extra["joint_count"] = count
    # Quantities and shifts on the final placement separate repricing from size changes.
    last = tape.filter(C("msg_type") == "PLACE").group_by("order_id", maintain_order=True).agg(
        C("price").last(), C("size").last(), C("seq").last())
    if not last["order_id"].equals(orders["order_id"]):
        raise ValueError("Misaligned replacement spells")
    extra["price_shift"] = np.rint((last["price"].to_numpy() - price) * side / row["tick_size"])
    extra["size_ratio"] = last["size"].to_numpy() / row["lot_size"] / lots
    extra["last_span"] = b - ts[last["seq"].to_numpy()]
    extra["lot_rank"] = orders["lots"].rank().to_numpy() / n
    extra["distance_rank"] = orders["distance"].rank().to_numpy() / n
    return orders.select("order_id", *FEATURES).with_columns(**extra)


PAIRS = ["entry", "exit", "joint", "twin_size", "mirror", "duration", "joint_count"]
SHAPE = ["price_shift", "size_ratio", "last_span", "lot_rank", "distance_rank"]
VARIANTS = {"base": FEATURES, "pairs": FEATURES + PAIRS, "both": FEATURES + PAIRS + SHAPE}


def load(days):
    files = read_files(ROOT)
    labels = pl.scan_parquet(ROOT / "labels.parquet")
    sessions = {}
    for sym in SYMBOLS:
        sessions[sym] = []
        group = files.filter(C("symbol") == sym)
        if group.select("exchange", "date").unique().height != 1 or len(group) < days:
            raise ValueError("Expected one full calibration group per symbol")
        for row in group.head(days).iter_rows(named=True):
            key = row["file_id"]
            x = sequence(read_tape(ROOT, row), row)
            y = labels.filter(C("file_id") == key).select("order_id", "label", "episode_id").collect()
            frame = x.join(y, on="order_id", validate="1:1", maintain_order="left")
            if frame.height != y.height or frame.height != x.height or frame["label"].null_count():
                raise ValueError(f"Bad label alignment in {key}")
            sessions[sym].append((key, frame.drop("order_id").with_columns(C("episode_id").is_not_null())))
        print("loaded", sym, days, flush=True)
    return sessions


def score_fold(sessions, sym, selection, cols, equal_days):
    parts = [day for name, group in sessions.items() if name != sym
             for _, day in group[selection]]
    train = pl.concat(parts)
    weights = None
    if equal_days:
        weights = np.concatenate([np.full(len(day), len(train) / (len(parts) * len(day)))
                                  for day in parts])
    model = HistGradientBoostingClassifier(
        max_iter=65, max_leaf_nodes=12, learning_rate=.09, l2_regularization=1,
        min_samples_leaf=30, early_stopping=False, random_state=42)
    model.fit(train.select(cols).to_numpy(), train["label"].to_numpy(), sample_weight=weights)
    for key, day in sessions[sym]:
        scores = model.predict_proba(day.select(cols).to_numpy())[:, 1]
        if not np.isfinite(scores).all():
            raise ValueError("Nonfinite scores")
        yield key, day, scores


def metrics(sym, key, day, version, scores):
    truth = day["label"].to_numpy()
    chosen = np.argsort(-scores, kind="stable")[:20]
    errors = chosen[truth[chosen] == 0]
    return dict(symbol=sym, file=key, version=version,
                ap=average_precision_score(truth, scores),
                hits=int(truth[chosen].sum()),
                replaced_fp=int((day["placements"].to_numpy()[errors] > 1).sum()),
                leg_fp=int(day["episode_id"].to_numpy()[errors].sum()))


def evaluate(sessions, fit_days, equal_days):
    variants = {"equal_days": VARIANTS["both"]} if equal_days else VARIANTS
    for sym in SYMBOLS:
        for version, cols in variants.items():
            for key, day, scores in score_fold(sessions, sym, slice(fit_days), cols, equal_days):
                yield metrics(sym, key, day, version, scores)


def seed_study(sessions):
    for sym in SYMBOLS:
        for key, day, scores in score_fold(sessions, sym, slice(1), FEATURES, False):
            yield metrics(sym, key, day, "base", scores)
        sums = {key: np.zeros(day.height) for key, day in sessions[sym]}
        for first in range(0, 15, 3):
            block = slice(first, first + 3)
            for key, day, scores in score_fold(sessions, sym, block, VARIANTS["both"], True):
                # Equal scores receive their midrank. Larger mean rank is more suspicious.
                sums[key] += pl.Series(scores).rank(method="average").to_numpy()
                yield metrics(sym, key, day, f"seeds_{first}_{first+2}", scores)
        for key, day in sessions[sym]:
            yield metrics(sym, key, day, "mean_rank", sums[key] / 5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--days", type=int, default=1)
    parser.add_argument("--fit-days", type=int)
    parser.add_argument("--equal-days", action="store_true", help="Fit the combined model with equal session mass")
    parser.add_argument("--seed-study", action="store_true", help="Five disjoint triples and rank ensemble")
    args = parser.parse_args()
    if args.seed_study and (args.days != 16 or args.fit_days is not None or args.equal_days):
        parser.error("Use --seed-study with --days 16 and no other options")
    fit = args.fit_days or args.days
    if not 1 <= fit <= args.days <= 16:
        parser.error("require 1 <= fit-days <= days <= 16")
    sessions = load(args.days)
    panel = pl.concat([day.select("label", "joint") for group in sessions.values() for _, day in group])
    for ms in (1, 10, 100):
        print("joint ms", ms, panel.filter(C("joint") <= ms).group_by("label").len().to_dicts(), flush=True)
    results = []
    with threadpool_limits(limits=4):
        stream = seed_study(sessions) if args.seed_study else evaluate(sessions, fit, args.equal_days)
        for result in stream:
            results.append(result)
            if len(results) % args.days == 0:
                rows = results[-args.days:]
                print(result["symbol"], result["version"],
                      round(np.mean([v["ap"] for v in rows]), 6),
                      sum(v["hits"] for v in rows), flush=True)
    frame = pl.DataFrame(results)
    if args.equal_days:
        print(frame.select(C("ap").mean(), C("hits").sum(), C("replaced_fp").sum(), C("leg_fp").sum()))
        return
    if args.seed_study:
        for group in frame.partition_by("version", maintain_order=True):
            daily = group.group_by("symbol").agg(C("ap").mean()).sort("ap")
            print(group["version"][0], "worst", daily["symbol"][0], round(daily["ap"][0], 6),
                  "precision", round(group["hits"].mean() / 20, 6))
    base = frame.filter(C("version") == "base").select("file", C("ap").alias("baseline"))
    print(frame.join(base, on="file").group_by("version").agg(
        C("ap").mean(), (C("ap") > C("baseline")).sum().alias("wins"),
        C("hits").sum(), C("replaced_fp").sum(), C("leg_fp").sum()))


if __name__ == "__main__":
    main()
