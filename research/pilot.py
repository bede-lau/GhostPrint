"""Small, offline research comparison. No upload, fitted artifact or private evaluation."""
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1] / "data/train"
GROUP = ["exchange", "symbol", "date"]
RESERVED = "388"
BASE = ["lots", "distance", "spread", "relative", "elapsed", "steps", "placements",
        "fills", "withdrawn", "last_lots", "cancel"]
C = pl.col


def features(row):
    """Produce one row per placed order, independent of the label table."""
    tape = pl.read_parquet(ROOT / "features" / (row["file_id"] + ".parquet"))
    assert tape.height == row["n_rows"]
    assert np.array_equal(tape["seq"].to_numpy(), np.arange(tape.height))
    assert tape["timestamp"].is_sorted()
    bid = C("side") == 1
    same = pl.when(bid).then(C("bid_price_1").shift()).otherwise(C("ask_price_1").shift())
    depth = pl.when(bid).then(C("bid_size_1").shift()).otherwise(C("ask_size_1").shift())
    place = C("msg_type") == "PLACE"
    trade = C("msg_type") == "TRADE"
    tick, lot = row["tick_size"], row["lot_size"]
    events = tape.with_columns(
        ((same - C("price")) * C("side") / tick).round(5).alias("distance"),
        ((C("ask_price_1") - C("bid_price_1")).shift() / tick).round(5).alias("spread"),
        (C("size") / pl.when(depth > 0).then(depth)).alias("relative"),
    )
    orders = events.group_by("order_id", maintain_order=True).agg(
        C("msg_type").first().alias("first"),
        C("side").first(), C("seq").last().alias("end"),
        (C("size").first() / lot).alias("lots"),
        C("distance").first(), C("spread").first(), C("relative").first(),
        (C("timestamp").last() - C("timestamp").first()).dt.total_nanoseconds().alias("elapsed"),
        (C("seq").last() - C("seq").first()).alias("steps"),
        place.sum().alias("placements"), trade.sum().alias("fills"),
        (C("msg_type").last() == "CANCEL").alias("cancel"),
        (C("size").last() / lot).alias("last_lots"),
        (C("size").last() / C("size").filter(place).last()).alias("last_ratio"),
    ).filter(C("placements") > 0)
    assert orders["first"].eq("PLACE").all()
    orders = orders.with_columns(
        pl.when(C("cancel")).then(C("last_ratio")).otherwise(0).alias("withdrawn"),
        (C("cancel") * C("lots").rank() / orders.height *
         (1 - C("elapsed").rank() / orders.height)).alias("rule"),
    )
    # Prefix sums of terminal withdrawals only. Exclude the center message.
    ends = orders["end"].to_numpy().astype(np.int64)
    sides = orders["side"].to_numpy()
    cancelled = orders["cancel"].to_numpy()
    peer = {}
    for sign in (1, -1):
        mask = cancelled & (sides == sign)
        for kind, values in (("count", np.ones(len(ends))), ("lots", orders["last_lots"].to_numpy())):
            series = np.zeros(tape.height)
            series[ends[mask]] = values[mask]
            prefix = np.r_[0, series.cumsum()]
            for w in (8, 64):
                left = prefix[ends] - prefix[np.maximum(0, ends - w)]
                right = prefix[np.minimum(tape.height, ends + w + 1)] - prefix[ends + 1]
                for direction, arr in (("before", left), ("after", right)):
                    for name, eligible in (("same", sides == sign), ("other", sides != sign)):
                        key = f"peer_{name}_{kind}_{direction}_{w}"
                        dest = peer.setdefault(key, np.full(orders.height, np.nan))
                        chosen = eligible & cancelled
                        dest[chosen] = arr[chosen]
    return orders.with_columns([pl.Series(k, v) for k, v in peer.items()])


def main():
    files = pl.read_parquet(ROOT / "files.parquet")
    labels = pl.read_parquet(ROOT / "labels.parquet")
    assert labels.select(pl.struct("file_id", "order_id").n_unique()).item() == labels.height
    assert labels["label"].is_in([0, 1]).all() and not labels["label"].null_count()
    stats = labels.group_by("file_id").agg(pl.len(), C("label").sum().alias("positive"))
    print(files.join(stats, on="file_id", validate="1:1").group_by(GROUP).agg(
        pl.len().alias("files"), C("n_rows").sum(), C("len").sum().alias("orders"),
        C("positive").sum()).sort(GROUP))
    episodes = labels.drop_nulls("episode_id").group_by("file_id", "episode_id").agg(
        C("label").sum().alias("pos"), (C("label") == 0).sum().alias("neg"))
    print("episodes, singleton, without genuine leg, genuine negatives",
          episodes.height, (episodes["pos"] == 1).sum(), (episodes["neg"] == 0).sum(),
          episodes["neg"].sum())
    print("orders, positives, prevalence, min/max positives per file",
          labels.height, labels["label"].sum(), labels["label"].mean(),
          stats["positive"].min(), stats["positive"].max())
    sample = files.sort("file_id").unique(subset=GROUP, keep="first").sort(GROUP)
    days = {}
    for row in sample.iter_rows(named=True):
        x = features(row)
        truth = labels.filter(C("file_id") == row["file_id"])
        day = x.join(truth, on="order_id", validate="1:1", maintain_order="left")
        assert day.height == truth.height == x.height
        print(row["symbol"], row["file_id"], "keys, placements, extra, positives",
              day.height, day["placements"].sum(), (day["placements"] - 1).sum(), day["label"].sum())
        if row["symbol"] != RESERVED:
            days[row["symbol"]] = day
    assert len(days) == 4
    all_days = pl.concat(list(days.values()))
    print(all_days.group_by("label").agg(pl.len(), C("cancel").sum(),
          (C("placements") > 1).sum().alias("replaced"), (C("fills") > 0).sum().alias("filled"),
          C("elapsed").median().alias("median_ns"), C("distance").fill_nan(None).median()))
    for held, test in days.items():
        train = pl.concat([d for sym, d in days.items() if sym != held])
        y = test["label"].to_numpy()
        scores = {"rule": test["rule"].to_numpy()}
        peers = [c for c in test.columns if c.startswith("peer_")]
        counts = [c for c in peers if "_count_" in c]
        for version, cols in (("A", BASE), ("B", BASE + peers), ("counts", BASE + counts)):
            model = HistGradientBoostingClassifier(max_iter=65, max_leaf_nodes=12, learning_rate=0.09,
                     l2_regularization=1.0, min_samples_leaf=30, early_stopping=False, random_state=42)
            model.fit(train.select(cols).to_numpy(), train["label"].to_numpy())
            scores[version] = model.predict_proba(test.select(cols).to_numpy())[:, 1]
        for version, score in scores.items():
            assert np.isfinite(score).all()
            top = np.argsort(-score, kind="stable")[:20]
            hits = test[top].filter(C("label") == 1)
            genuine = test[top].filter((C("label") == 0) & C("episode_id").is_not_null())
            print(held, version, "AP, hits@20, episodes@20, genuine legs@20",
                  round(average_precision_score(y, score), 6), hits.height,
                  hits["episode_id"].n_unique(), genuine.height, flush=True)


if __name__ == "__main__":
    main()
