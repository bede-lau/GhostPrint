"""Review properties plus end-to-end checks against optional authentic session data."""
import csv
import io
import json
from pathlib import Path

from hypothesis import given, strategies as st
import pytest

from ghostprint.review import peer_counts, match_pair
from ghostprint.server import ReviewApp


@given(st.lists(st.sampled_from([-1, 0, 1]), min_size=1, max_size=100),
       st.integers(0, 99), st.sampled_from([1, -1]))
def test_directional_withdrawals(events, index, side):
    index %= len(events)
    tape = dict(enumerate(events))
    result = peer_counts(side, index, tape)
    for key, expected in result.items():
        candidates = events[max(0, index-8):index] if "before" in key else events[index+1:index+9]
        assert expected == candidates.count(side if "same" in key else -side)
    tape[index] = -side
    assert peer_counts(side, index, tape) == result
    assert all(v is None for v in peer_counts(side, None, tape).values())


@given(st.integers(1, 10000), st.integers(1, 100000), st.booleans())
def test_pair_does_not_sort_by_truth(lots, elapsed, truth):
    row = dict(lots=lots, elapsed=elapsed, distance=1, score=0.5, side=1, cancel=True)
    first = dict(row, label=int(truth), rank=1)
    second = dict(row, label=int(not truth), rank=2)
    assert match_pair([first, second]) == (first, second)
    assert match_pair([first, dict(second, side=-1)]) is None
    assert match_pair([first, dict(second, lots=3*lots)]) is None
    assert match_pair([first, dict(second, distance=None)]) is None
    assert match_pair([first, dict(second, label=first["label"])]) is None


@pytest.mark.parametrize("split,key", [("train", "03d77ff58159"), ("public_test", "044d1b27b3b7")])
def test_review_csv_search_and_truth_boundary(split, key):
    root = Path("data") / split
    if not (root / "features" / (key + ".parquet")).is_file():
        pytest.skip("Local simulation files unavailable")
    app = ReviewApp(root)
    path = "/api/sessions/" + key
    data = app.get(path)
    encoded = json.dumps(data, allow_nan=False)
    assert '"label"' not in encoded and '"episode_id"' not in encoded and '"spoof"' not in encoded
    rows = csv.DictReader(io.StringIO(app.get(path + "/predictions.csv").decode()))
    for order, exported in zip(data["orders"], rows):
        assert exported["order_id"] == order["order_id"]
        assert exported["file_id"] == key and float(exported["score"]) == order["score"]
        for seq, *_ in order["history"]:
            assert len(data["books"][seq]) == 20
            if seq:
                assert seq-1 in data["books"]
    beyond = next(rows)
    found = app.get(path + "/orders/" + beyond["order_id"])
    assert found["order"]["rank"] == 51
    assert found["order"]["score"] == float(beyond["score"])
    with pytest.raises(KeyError):
        app.get(path + "/orders/unavailable")
    if split == "train":
        assert app.get(path + "/reveal")["metrics"]["precision20"] <= 1
        if len(app.catalog.model.training_files) == 3:
            assert data["pair"] == [5, 6]
            assert app.get(path + "/reveal")["spoof"] == "B"
    else:
        assert not data["session"]["validation"] and data["pair"] is None
        with pytest.raises(KeyError):
            app.get(path + "/reveal")
