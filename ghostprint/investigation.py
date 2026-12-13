"""Read-only evidence from a completed ranking. No labels or participant inference."""
from functools import cached_property

import numpy as np
import polars as pl
from threadpoolctl import threadpool_limits

from .scoring import FEATURES


PROBES = ("placements", "elapsed", "lots", "distance")
RELATED_FIELDS = ("order_id", "rank", "side", "lots", "score", "start", "end",
                  "fills", "cancel", "placements")
RADIUS = 64


def _baseline(orders):
    return dict(count=orders.height, median_lots=orders["lots"].median(),
                median_ms=orders["elapsed"].median() / 1e6,
                multi_count=(orders["placements"] > 1).sum(),
                cancel_no_fill_count=(orders["cancel"] & (orders["fills"] == 0)).sum())


def _alternatives(baseline):
    return (1, baseline["median_ms"] * 1e6, baseline["median_lots"], 0)


def _links(focal, candidates):
    """Nearest repeated placements first, then opposite orders overlapping those spans."""
    peers = sorted(candidates, key=lambda p: (abs(p["start"] - focal["start"]), p["start"]))
    repeats = [p for p in peers if p["start"] != focal["start"]
               and p["side"] == focal["side"] and p["cancel"] and not p["fills"]
               and p["placements"] > 1
               and max(p["lots"], focal["lots"]) <= 2 * min(p["lots"], focal["lots"])][:2]
    spans = [focal, *repeats]
    opposite = [p for p in peers if p["side"] != focal["side"] and p["fills"]
                and any(r["start"] <= p["start"] <= r["end"] for r in spans)][:2]
    return [("repeat", p) for p in repeats] + [("opposite", p) for p in opposite]


class Investigation:
    """Session-scoped lookup. The shortlist shares one batch of model probes."""

    def __init__(self, ranked, tape, model, lot):
        self.ranked, self.model, self.lot = ranked, model, lot
        self.events = tape.select("seq", "timestamp", "order_id", "msg_type", "price", "size")
        self.baselines = {side: _baseline(rows) for (side,), rows in
                          ranked.select("side", "lots", "elapsed", "placements", "cancel", "fills")
                          .partition_by("side", as_dict=True).items()}
        self.by_id = {key: i for i, key in enumerate(ranked["order_id"])}
        self.placements = ranked.select(RELATED_FIELDS).sort("start")
        self.starts = self.placements["start"].to_numpy()

    @cached_property
    def repeats(self):
        """Small session index for comparing cancellations outside the local episode."""
        rows = self.ranked.filter((pl.col("placements") > 1) & pl.col("cancel")
                                  & (pl.col("fills") == 0))
        return rows.select("order_id", "rank", "start", "end", "side", "lots",
                           pl.col("timestamp").dt.strftime("%H:%M:%S%.6f").alias("time")).to_dicts()

    def _scores(self, orders):
        """Vary one input at a time. Unknown and unchanged inputs have no probe."""
        out = np.full((orders.height, len(PROBES)), np.nan)
        if orders.is_empty():
            return out
        inputs = orders.select(FEATURES).to_numpy()
        sides = orders["side"].to_numpy()
        edits = np.empty_like(out)
        for side, baseline in self.baselines.items():
            edits[sides == side] = _alternatives(baseline)
        columns = np.array([FEATURES.index(key) for key in PROBES])
        current = inputs[:, columns]
        rows, probes = np.nonzero(np.isfinite(current) & (current != edits))
        if rows.size:
            trials = inputs[rows]
            trials[np.arange(len(rows)), columns[probes]] = edits[rows, probes]
            with threadpool_limits(limits=4):
                values = self.model.estimator.predict_proba(trials)[:, 1]
            if not np.isfinite(values).all():
                raise ValueError("Nonfinite investigation score")
            out[rows, probes] = values
        return out

    def sensitivity_scores(self):
        """Full export in rank order, one column per PROBES item in model units."""
        return self._scores(self.ranked)

    @cached_property
    def _shortlist(self):
        return self._scores(self.ranked.head(50))

    def _sensitivity(self, index, order, baseline):
        scores = (self._shortlist[index] if index < 50
                  else self._scores(self.ranked.slice(index, 1))[0])
        tests = []
        for name, value, score in zip(PROBES, _alternatives(baseline), scores):
            if np.isfinite(score) and score != order["score"]:
                unit = 1e6 if name == "elapsed" else 1
                tests.append(dict(feature=name, actual=order[name] / unit,
                                  alternative=value / unit, score=float(score)))
        return sorted(tests, key=lambda test: -abs(test["score"] - order["score"]))[:3]

    def _detail(self, role, row):
        events = (self.events.slice(row["start"], row["end"] - row["start"] + 1)
                  .filter(pl.col("order_id") == row["order_id"]))
        total = events.height
        if total > 20:
            events = pl.concat([events.head(10), events.tail(10)])
        history = [[seq, time.strftime("%H:%M:%S.%f"), kind, price, size / self.lot]
                   for seq, time, _, kind, price, size in events.iter_rows()]
        return dict(row, role=role, history=history, history_total=total)

    def case(self, order_id):
        index = self.by_id[order_id]
        focal = self.ranked.row(index, named=True)
        baseline = self.baselines[focal["side"]]
        start = max(0, focal["start"] - RADIUS)
        end = min(self.events.height - 1, focal["start"] + RADIUS)
        checks = ["Same-side comparison", "Score sensitivity"]
        related = []
        if focal["cancel"] and not focal["fills"]:
            checks.extend(["Repeat search", "Opposite fills"])
            lo, hi = self.starts.searchsorted([start, end + 1])
            candidates = self.placements.slice(int(lo), int(hi - lo)).iter_rows(named=True)
            related = [self._detail(role, row) for role, row in _links(focal, candidates)]
        return dict(baseline=baseline.copy(), sensitivity=self._sensitivity(index, focal, baseline),
                    related=related, window=dict(start=start, end=end), checks=checks)
