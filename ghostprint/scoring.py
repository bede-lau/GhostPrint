"""One completed-session ranker for prediction and interactive review."""
from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import pickle
from typing import TextIO

import numpy as np
import polars as pl
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

FEATURES = ["lots", "distance", "spread", "relative", "elapsed", "steps", "placements",
            "fills", "withdrawn", "last_lots", "cancel"]
COLUMNS = ["seq", "timestamp", "order_id", "msg_type", "side", "price", "size",
           "bid_price_1", "ask_price_1", "bid_size_1", "ask_size_1"]
WEIGHTS = Path(__file__).with_name("lifecycle.pkl")
C = pl.col


@dataclass(frozen=True)
class Model:
    version: str
    training_files: tuple[str, ...]
    estimator: HistGradientBoostingClassifier


def load_model() -> Model:
    # Only deserialize the artifact shipped with the application, never input files.
    raw = WEIGHTS.read_bytes()
    columns, files, estimator = pickle.loads(raw)
    if columns != FEATURES:
        raise ValueError("Weights and lifecycle features disagree")
    return Model("A-" + hashlib.sha256(raw).hexdigest()[:10], files, estimator)


def validate_row(row: dict) -> None:
    key = row["file_id"]
    if not isinstance(key, str) or not key or any(ch in key for ch in "/\\\0"):
        raise ValueError(f"Invalid file_id {key!r}")
    for name in ("tick_size", "lot_size"):
        value = row[name]
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{key}: invalid {name}")


def read_files(root: Path) -> pl.DataFrame:
    files = pl.read_parquet(root / "files.parquet")
    missing = {"file_id", "tick_size", "lot_size"} - set(files.columns)
    if missing or files.is_empty():
        raise ValueError(f"Missing metadata or columns {sorted(missing)}")
    if files["file_id"].n_unique() != files.height:
        raise ValueError("Duplicate file_id in metadata")
    for row in files.iter_rows(named=True):
        validate_row(row)
    return files.sort("file_id")


def read_tape(root: Path, row: dict) -> pl.DataFrame:
    return pl.read_parquet(root / "features" / f"{row['file_id']}.parquet", columns=COLUMNS)


def features(tape: pl.DataFrame, row: dict) -> pl.DataFrame:
    """Aggregate all resting spells, retaining the first pre-event book and final state."""
    validate_row(row)
    tape = tape.select(COLUMNS)
    if tape.height != row.get("n_rows", tape.height):
        raise ValueError("Message count differs from n_rows")
    if not tape["seq"].dtype.is_integer() or not np.array_equal(
        tape["seq"].to_numpy(), np.arange(tape.height)
    ):
        raise ValueError("Expected contiguous zero-based exchange sequence")
    if tape["timestamp"].null_count() or not tape["timestamp"].is_sorted():
        raise ValueError("Missing or out-of-order timestamps")
    ids = tape["order_id"]
    if ids.dtype != pl.String or ids.null_count() or ids.eq("").any():
        raise ValueError("Expected nonempty string order IDs")
    if tape["msg_type"].null_count() or tape["side"].null_count() or not tape["side"].is_in([-1, 1]).all():
        raise ValueError("Missing message type or invalid order side")

    bid = C("side") == 1
    same = pl.when(bid).then(C("bid_price_1").shift()).otherwise(C("ask_price_1").shift())
    depth = pl.when(bid).then(C("bid_size_1").shift()).otherwise(C("ask_size_1").shift())
    place = C("msg_type") == "PLACE"
    tick, lot = row["tick_size"], row["lot_size"]
    def in_lots(size):
        # Vectorised reciprocal multiplication can turn 1700/850 into 1.999… .
        # Recover an integer only if it reconstructs the original share count.
        count = size / lot
        nearest = count.round(0)
        return pl.when(nearest * lot == size).then(nearest).otherwise(count)

    events = tape.with_columns(
        ((same - C("price")) * C("side") / tick).round(5).alias("distance"),
        ((C("ask_price_1") - C("bid_price_1")).shift() / tick).round(5).alias("spread"),
        (C("size") / pl.when(depth > 0).then(depth)).alias("relative"),
    )
    orders = events.group_by("order_id", maintain_order=True).agg(
        C("msg_type").first().alias("first"), C("msg_type").last().alias("last"),
        C("side").first(), C("timestamp").first(), C("price").first(),
        C("seq").first().alias("start"), C("seq").last().alias("end"),
        in_lots(C("size").first()).alias("lots"),
        C("distance").first(), C("spread").first(), C("relative").first(),
        (C("timestamp").last() - C("timestamp").first()).dt.total_nanoseconds().alias("elapsed"),
        (C("seq").last() - C("seq").first()).alias("steps"),
        place.sum().alias("placements"), (C("msg_type") == "TRADE").sum().alias("fills"),
        (C("msg_type").last() == "CANCEL").alias("cancel"),
        in_lots(C("size").last()).alias("last_lots"),
        (C("size").last() / C("size").filter(place).last()).alias("last_ratio"),
    ).filter(C("placements") > 0)
    if not orders["first"].eq("PLACE").all():
        raise ValueError("Order history begins before its first placement")
    return orders.with_columns(
        pl.lit(row["file_id"]).alias("file_id"),
        pl.when(C("cancel")).then(C("last_ratio")).otherwise(0).alias("withdrawn"),
        (C("cancel") * C("lots").rank() / orders.height *
         (1 - C("elapsed").rank() / orders.height)).alias("rule"),
    )


def score_day(tape: pl.DataFrame, row: dict, model: Model) -> pl.DataFrame:
    orders = features(tape, row)
    with threadpool_limits(limits=4):
        scores = (model.estimator.predict_proba(orders.select(FEATURES).to_numpy())[:, 1]
                  if orders.height else np.empty(0))
    expected = tape.filter(C("msg_type") == "PLACE")["order_id"].unique(maintain_order=True)
    if not expected.equals(orders["order_id"]) or not np.isfinite(scores).all():
        raise ValueError("Placed keys or scores failed validation")
    return (orders.with_columns(pl.Series("score", scores))
            .sort(["score", "start"], descending=[True, False]).with_row_index("rank", offset=1))


def write_csv(ranked: pl.DataFrame, stream: TextIO, *, header: bool = True) -> None:
    stream.write(ranked.select("file_id", "order_id", "score").write_csv(include_header=header))
