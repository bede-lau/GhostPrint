"""Contract tests for label-free, bounded investigations and model probes."""
import json
from pathlib import Path

from hypothesis import given, settings, strategies as st
import numpy as np
import polars as pl
import pytest

from ghostprint.investigation import Investigation, PROBES
from ghostprint.scoring import FEATURES, Model, load_model, read_files, read_tape, score_day


class PlacementProbe:
    """An estimator with exactly one relevant input, independent of the tape."""

    def predict_proba(self, matrix):
        score = 1 - 1 / matrix[:, FEATURES.index("placements")]
        return np.column_stack((1 - score, score))


FIXTURE = Model("placements", (), PlacementProbe())


def investigation(events, lot=1):
    n = len(events)
    tape = pl.DataFrame({
        "seq": range(n), "timestamp": pl.Series(range(n), dtype=pl.Datetime("ms")),
        "order_id": [x[0] for x in events], "msg_type": [x[1] for x in events],
        "side": [x[2] for x in events], "size": [x[3] * lot for x in events],
        "price": [100.0] * n, "bid_price_1": [99.0] * n, "ask_price_1": [101.0] * n,
        "bid_size_1": [100 * lot] * n, "ask_size_1": [200 * lot] * n,
    }).with_columns(pl.col("timestamp").cast(pl.Datetime("ns")))
    meta = dict(file_id="0004", tick_size=1, lot_size=lot)
    ranked = score_day(tape, meta, FIXTURE)
    # Simulate additional fields on another provider's output. None may cross the boundary.
    ranked = ranked.with_columns(pl.lit(1).alias("label"), pl.lit("secret").alias("episode_id"))
    return Investigation(ranked, tape, FIXTURE, lot)


@settings(max_examples=45, deadline=None)
@given(side=st.sampled_from((-1, 1)), size=st.integers(1, 5000), lot=st.integers(1, 100),
       gap=st.integers(0, 75), ratio=st.integers(1, 3), fills=st.integers(1, 40))
def test_adaptive_links_are_bounded_directional_and_lot_invariant(side, size, lot, gap, ratio, fills):
    events = [("A", "PLACE", side, size), ("A", "CANCEL", side, size)]
    events += [(str(i), "PLACE", side, size) for i in range(gap)]
    events += [("B", kind, side, ratio * size) for kind in ("PLACE", "CANCEL", "PLACE")]
    events += [("C", "PLACE", -side, fills), ("B", "CANCEL", side, ratio * size)]
    events += [("C", "TRADE", -side, 1)] * fills
    engine = investigation(events, lot)
    assert [row["order_id"] for row in engine.repeats] == ["B"]
    assert not ({"label", "episode_id"} & engine.repeats[0].keys())
    actual = engine.case("A")
    assert actual["baseline"]["count"] == gap + 2
    assert actual["baseline"]["multi_count"] == 1
    assert actual["baseline"]["cancel_no_fill_count"] == 2
    assert actual["window"] == {"start": 0, "end": min(len(events) - 1, 64)}
    ids = [(link["order_id"], link["role"]) for link in actual["related"]]
    expected = []
    if ratio <= 2 and gap + 2 <= 64:
        expected.append(("B", "repeat"))
        if gap + 5 <= 64:
            expected.append(("C", "opposite"))
    assert ids == expected
    for link in actual["related"]:
        history = link["history"]
        assert history[0][0] == link["start"] and history[-1][0] == link["end"]
        assert len(history) == min(20, link["history_total"])
        assert history[0][-1] == (ratio * size if link["role"] == "repeat" else fills)
    assert engine.case("C")["related"] == []
    assert engine.case("B")["sensitivity"] == [
        {"feature": "placements", "actual": 2, "alternative": 1, "score": 0}]
    assert actual["sensitivity"] == []
    assert engine.case("A") == actual
    raw = json.dumps(actual, allow_nan=False)
    assert "secret" not in raw and "label" not in raw and "episode_id" not in raw


@settings(max_examples=25, deadline=None)
@given(count=st.integers(1, 24), side=st.sampled_from((-1, 1)))
def test_links_prefer_nearest_and_cap_each_role(count, side):
    events = [("focus", "PLACE", side, 2)]
    for n in range(count):
        events += [(f"repeat{n}", kind, side, 1) for kind in ("PLACE", "CANCEL", "PLACE", "CANCEL")]
        events += [(f"opposite{n}", kind, -side, 1) for kind in ("PLACE", "TRADE")]
    events.append(("focus", "CANCEL", side, 2))
    engine = investigation(events)
    case = engine.case("focus")
    assert [r["order_id"] for r in case["related"]] == [
        f"{role}{n}" for role in ("repeat", "opposite") for n in range(min(count, 2))]
    with pytest.raises(KeyError):
        engine.case("unknown")


def test_gsk_probes_reproduce_single_changes_and_leave_ranks_untouched():
    root = Path("data/train")
    key = "03d77ff58159"
    if not (root / "features" / f"{key}.parquet").is_file():
        pytest.skip("Local GSK training fixture unavailable")
    model = load_model()
    meta = read_files(root).filter(pl.col("file_id") == key).row(0, named=True)
    tape = read_tape(root, meta)
    ranked = score_day(tape, meta, model)
    before = ranked.clone()
    engine = Investigation(ranked, tape, model, meta["lot_size"])
    table = engine.sensitivity_scores()
    assert table.shape == (ranked.height, len(PROBES))
    for index in (0, 2, 49, 50, ranked.height - 1):
        row = ranked.row(index, named=True)
        case = engine.case(row["order_id"])
        changes = []
        for probe in case["sensitivity"]:
            feature = probe["feature"]
            scale = 1e6 if feature == "elapsed" else 1
            x = ranked.slice(index, 1).select(FEATURES).to_numpy().copy()
            x[0, FEATURES.index(feature)] = probe["alternative"] * scale
            assert probe["score"] == pytest.approx(model.estimator.predict_proba(x)[0, 1])
            assert probe["score"] == table[index, PROBES.index(feature)]
            changes.append(abs(probe["score"] - row["score"]))
        assert changes == sorted(changes, reverse=True) and len(changes) <= 3
    assert ranked.equals(before)
    if model.version == "A-3d1a7d43da":
        case = engine.case(ranked["order_id"][2])
        assert [r["rank"] for r in case["related"]] == [16, 79346]
        assert case["sensitivity"][0]["feature"] == "placements"
        assert case["sensitivity"][0]["score"] == pytest.approx(0.0447690886)
