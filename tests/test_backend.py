"""Properties of the public ranker, submission writer and held-out baseline."""
import csv
import io
import math
from pathlib import Path

from hypothesis import example, given, settings, strategies as st
import numpy as np
import polars as pl
import pytest
from sklearn.metrics import average_precision_score

from ghostprint.predict import predict
from ghostprint.scoring import FEATURES, Model, features, load_model, read_files, read_tape, score_day, write_csv


ROW = {"file_id": "001e2", "tick_size": 0.5, "lot_size": 10}
MODEL = load_model()


class ConstantEstimator:
    def __init__(self, score):
        self.score = score

    def predict_proba(self, matrix):
        assert matrix.shape[1] == len(FEATURES)
        return np.tile([1.0 - self.score, self.score], (len(matrix), 1))


TIED = Model("ties", (), ConstantEstimator(0.25))


def tape(events):
    n = len(events)
    return pl.DataFrame({
        "seq": range(n), "timestamp": pl.Series(range(n), dtype=pl.Datetime("ns")),
        "order_id": [x[0] for x in events], "msg_type": [x[1] for x in events],
        "side": [1] * n, "price": [99.0] * n, "size": [20] * n,
        "bid_price_1": [100.0 + i for i in range(n)], "ask_price_1": [105.0] * n,
        "bid_size_1": [80] * n, "ask_size_1": [200] * n,
        "aggressor_order_id": ["never placed"] * n,
    })


@pytest.mark.parametrize("model", [MODEL, TIED], ids=["packaged", "constant"])
@settings(max_examples=35, deadline=None)
@given(st.lists(st.tuples(st.sampled_from(["00", "1e199", 'a,"b', "A", "a", "012"]),
                          st.sampled_from(["PLACE", "CANCEL", "TRADE"])), min_size=1, max_size=45))
def test_distinct_keys_replacements_and_csv_roundtrip(model, messages):
    events = []
    seen = set()
    for key, kind in messages:
        events.append((key, kind if key in seen else "PLACE"))
        seen.add(key)
    events.append(("never placed", "TRADE"))
    day = tape(events)
    ranked = score_day(day, ROW, model)
    if model is TIED:
        assert ranked["score"].to_list() == [0.25] * len(seen)
        assert ranked["order_id"].to_list() == list(dict.fromkeys(k for k, _ in events[:-1]))
    stream = io.StringIO()
    write_csv(ranked, stream)
    rows = list(csv.reader(io.StringIO(stream.getvalue())))
    assert rows[0] == ["file_id", "order_id", "score"]
    assert rows[1:] == [[ROW["file_id"], k, s] for _, k, s in rows[1:]]
    assert [k for _, k, _ in rows[1:]] == ranked["order_id"].to_list()
    assert [float(s) for _, _, s in rows[1:]] == ranked["score"].to_list()
    assert len(rows) == len(seen) + 1 and set(ranked["order_id"]) == seen
    assert ranked["rank"].to_list() == list(range(1, len(seen) + 1))
    ordering = []
    for item in ranked.iter_rows(named=True):
        key = item["order_id"]
        positions = [i for i, (k, _) in enumerate(events) if k == key]
        assert item["start"] == positions[0] and item["end"] == positions[-1]
        assert item["elapsed"] == positions[-1] - positions[0]
        assert item["fills"] == events.count((key, "TRADE"))
        assert item["placements"] == events.count((key, "PLACE"))
        assert math.isfinite(item["score"])
        ordering.append((-item["score"], item["start"]))
    assert ordering == sorted(ordering)


@pytest.mark.parametrize("score", [math.nan, math.inf, -math.inf])
def test_invalid_estimator_scores_fail_before_export(score):
    invalid = Model("invalid", (), ConstantEstimator(score))
    with pytest.raises(ValueError, match="scores failed"):
        score_day(tape([("A", "PLACE")]), ROW, invalid)


@settings(max_examples=20, deadline=None)
@given(st.integers(1, 100), st.integers(1, 100))
@example(price_scale=1, size_scale=85)
def test_pre_event_book_and_normalized_units(price_scale, size_scale):
    day = tape([("A", "PLACE"), ("B", "PLACE"), ("B", "CANCEL")])
    scaled = day.with_columns(
        pl.col("price", "bid_price_1", "ask_price_1") * price_scale,
        pl.col("size", "bid_size_1", "ask_size_1") * size_scale,
    )
    result = features(scaled, dict(ROW, tick_size=0.5 * price_scale, lot_size=10 * size_scale))
    assert result["distance"].to_list() == [None, 2.0]
    assert result["relative"].to_list() == [None, 0.25]
    assert result["lots"].to_list() == [2, 2]
    assert result["last_lots"].to_list() == [2, 2]
    fractional = features(scaled, dict(ROW, lot_size=8 * size_scale))
    assert fractional["lots"].to_list() == pytest.approx([2.5, 2.5])


def test_atomic_multifile_prediction_without_truth(tmp_path):
    folder = tmp_path / "features"
    folder.mkdir()
    output = tmp_path / "predictions.csv"
    output.write_text("previous")
    meta = pl.DataFrame([ROW, dict(ROW, file_id="0000")])
    meta.write_parquet(tmp_path / "files.parquet")
    day = tape([("0001", "PLACE"), ("00e4", "PLACE"), ("0001", "CANCEL")])
    day.write_parquet(folder / "0000.parquet")
    with pytest.raises(ValueError, match="Missing"):
        predict(tmp_path, output)
    bad = folder / "001e2.parquet"
    day.with_columns(pl.lit(0).alias("seq")).write_parquet(bad)
    with pytest.raises(ValueError, match="sequence"):
        predict(tmp_path, output)
    assert output.read_text() == "previous"
    day.write_parquet(bad)
    predict(tmp_path, output)
    raw = output.read_bytes()
    predict(tmp_path, output)
    assert raw == output.read_bytes()
    rows = list(csv.reader(output.read_text().splitlines()))[1:]
    assert [r[0] for r in rows] == ["0000", "0000", "001e2", "001e2"]
    assert [r[1] for r in rows] == score_day(day, ROW, MODEL)["order_id"].to_list() * 2


@pytest.mark.parametrize("override", [{"file_id": "../x"}, {"file_id": 1}, {"tick_size": 0},
                                      {"lot_size": float("nan")}])
def test_reject_invalid_units_and_keys(override):
    with pytest.raises(ValueError):
        features(tape([("A", "PLACE")]), dict(ROW, **override))


def test_no_placements_and_duplicate_metadata(tmp_path):
    assert score_day(tape([("A", "TRADE")]), ROW, MODEL).height == 0
    pl.DataFrame([ROW, ROW]).write_parquet(tmp_path / "files.parquet")
    with pytest.raises(ValueError, match="Duplicate"):
        read_files(tmp_path)


def test_real_gsk_held_out():
    root = Path("data/train")
    key = "03d77ff58159"
    if not (root / "features" / f"{key}.parquet").exists():
        pytest.skip("Local GSK training fixture unavailable")
    files = read_files(root)
    train = files.filter(pl.col("file_id").is_in(MODEL.training_files))
    assert set(train["symbol"]) == {"700", "939", "LLOY"}
    row = files.filter(pl.col("file_id") == key).row(0, named=True)
    day = read_tape(root, row)
    ranked = score_day(day, row, MODEL)
    assert ranked.equals(score_day(day, row, MODEL))
    truth = pl.scan_parquet(root / "labels.parquet").filter(pl.col("file_id") == key).collect()
    joined = ranked.join(truth, on=["file_id", "order_id"], validate="1:1", maintain_order="left")
    assert joined.height == truth.height == ranked.height == 117461
    if len(MODEL.training_files) == 3:
        assert joined["label"].head(20).sum() == 13
        assert average_precision_score(joined["label"], joined["score"]) == pytest.approx(.24248846)
