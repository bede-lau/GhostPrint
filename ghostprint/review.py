"""Convert one scored Pulse tape to analyst evidence without exposing training truth."""
from collections import defaultdict
from functools import cached_property
from itertools import combinations
from math import isfinite, log1p
from pathlib import Path
import polars as pl
from sklearn.metrics import average_precision_score

from .investigation import Investigation
from .scoring import read_files, score_day

C = pl.col
LEVELS = [(s, i) for s, depth in (("bid", range(10, 0, -1)), ("ask", range(1, 11)))
          for i in depth]
FIELDS = ("rank", "order_id", "score", "side", "lots", "distance", "placements",
          "fills", "elapsed", "cancel", "start", "end")


def finite(x):
    return None if x is None or not isfinite(x) else x


def peer_counts(side, end, terminals):
    """Each terminal cancellation contributes once. Never count a replacement."""
    out = {}
    for suffix, offsets in (("before", range(-8, 0)), ("after", range(1, 9))):
        for name, sign in (("same", side), ("other", -side)):
            out[f"peer_{name}_count_{suffix}_8"] = (
                sum(terminals.get(end + k) == sign for k in offsets)
                if end is not None else None)
    return out


def match_pair(top):
    """Match opposite labels using visible context, independent of label ordering."""
    def cost(pair):
        a, b = pair
        return (abs(a["distance"] - b["distance"]) +
                abs(log1p(a["lots"]) - log1p(b["lots"])) +
                abs(log1p(a["elapsed"]) - log1p(b["elapsed"])) +
                abs(a["score"] - b["score"]))
    eligible = [r for r in top if finite(r["distance"]) is not None and r["cancel"]]
    return min(((a, b) for a, b in combinations(eligible, 2)
                if a["label"] != b["label"] and a["side"] == b["side"]
                and abs(a["distance"] - b["distance"]) <= 2
                and max(a["lots"], b["lots"]) <= 2 * min(a["lots"], b["lots"])
                and max(a["elapsed"], b["elapsed"]) <= 2 * min(a["elapsed"], b["elapsed"])),
               key=cost, default=None)


class Catalog:
    """Only list downloaded days. Prediction CLI separately requires complete splits."""
    def __init__(self, root: Path, model):
        self.root, self.model = root, model
        self.rows = {row["file_id"]: row for row in read_files(root).iter_rows(named=True)
                     if (root / "features" / (row["file_id"] + ".parquet")).is_file()}
        if not self.rows:
            raise ValueError("No local feature files found")
        self.validation = (root / "labels.parquet").is_file()
        self.default = next((k for k, v in self.rows.items() if v.get("symbol") == "GSK"),
                            next(iter(self.rows)))

    def describe(self, key):
        row = self.rows[key]
        exchange = row.get("exchange", "")
        return dict(file_id=key, symbol=row.get("symbol", key),
                    exchange="HKEX" if exchange == "hkex_securities" else exchange.upper(),
                    date=str(row.get("date", "")), model=self.model.version,
                    validation=self.validation and row.get("symbol") == "GSK"
                    and key not in self.model.training_files)

    def listing(self):
        return dict(sessions=[self.describe(k) for k in self.rows], default_file_id=self.default)


class Session:
    def __init__(self, catalog, key):
        self.meta = catalog.describe(key)
        row = catalog.rows[key]
        self.lot = row["lot_size"]
        self.model = catalog.model
        self.labels = catalog.root / "labels.parquet"
        self.tape = pl.read_parquet(catalog.root / "features" / (key + ".parquet"))
        self.ranked = score_day(self.tape, row, catalog.model)
        self.meta["n_orders"] = self.ranked.height
        self.terminals = dict(self.ranked.filter(C("cancel")).select("end", "side").iter_rows())

    @cached_property
    def investigator(self):
        return Investigation(self.ranked, self.tape, self.model, self.lot)

    @cached_property
    def validation(self):
        if not self.meta["validation"]:
            return None
        truth = (pl.scan_parquet(self.labels).filter(C("file_id") == self.meta["file_id"])
                 .select("order_id", "label", "episode_id").collect())
        joined = self.ranked.join(truth, on="order_id", validate="1:1", maintain_order="left")
        if joined.height != truth.height or joined["label"].null_count():
            raise ValueError("Labels do not match the placed keys")
        pair = match_pair(joined.head(20).to_dicts()) or match_pair(joined.head(50).to_dicts())
        if not pair:
            return None
        top = joined.head(20)
        hits = top.filter(C("label") == 1)
        metrics = dict(ap=float(average_precision_score(joined["label"], joined["score"])),
                       precision20=hits.height / top.height,
                       recall20=hits.height / joined["label"].sum(),
                       false_alerts=top.height - hits.height,
                       episodes20=hits["episode_id"].drop_nulls().n_unique())
        return ([a["rank"] for a in pair],
                dict(spoof="A" if pair[0]["label"] else "B", metrics=metrics))

    def _snapshot(self, seq):
        row = self.tape.row(seq, named=True)
        book = []
        for side, level in LEVELS:
            price = finite(row[f"{side}_price_{level}"])
            size = row[f"{side}_size_{level}"]
            book.append([price, size / self.lot if price is not None and size is not None else None])
        return book

    def evidence(self, selected):
        ids = selected["order_id"].to_list()
        history, aggressors, books = defaultdict(list), defaultdict(list), {}
        tape = self.tape.select("seq", "timestamp", "order_id", "aggressor_order_id",
                                "msg_type", "side", "price", "size")
        related = tape.filter(C("order_id").is_in(ids) | C("aggressor_order_id").is_in(ids))
        wanted = set(ids)
        for seq, ts, oid, agg, kind, sign, price, shares in related.iter_rows():
            time = ts.strftime("%H:%M:%S.%f")
            if oid in wanted:
                history[oid].append([seq, time, kind, price, shares / self.lot])
            if kind == "TRADE" and agg in wanted:
                aggressors[agg].append([seq, time, sign, price, shares / self.lot])
        orders = []
        for row in selected.select(FIELDS).iter_rows(named=True):
            key = row["order_id"]
            events = history[key]
            total = len(events)
            if total > 200:
                events = events[:100] + events[-100:]
            for event in events:
                for seq in (event[0] - 1, event[0]):
                    if seq >= 0 and seq not in books:
                        books[seq] = self._snapshot(seq)
            end = row["end"]
            nearby = [[n, t.strftime("%H:%M:%S.%f"), s, p, size / self.lot]
                      for n, t, oid, agg, kind, s, p, size in tape.slice(max(0, end - 8),
                          end + 9 - max(0, end - 8)).iter_rows()
                      if kind == "TRADE" and key not in (oid, agg)]
            row.update(peer_counts(row["side"], end if row["cancel"] else None, self.terminals))
            row.update(distance=finite(row["distance"]), history=events, history_total=total,
                       truncated=total > 200, nearby=nearby, aggressor_fills=aggressors[key])
            row["investigation"] = self.investigator.case(key)
            orders.append(row)
        return orders, books

    @cached_property
    def overview(self):
        orders, books = self.evidence(self.ranked.head(50))
        pair = self.validation[0] if self.validation else None
        return dict(session={**self.meta, "validation": bool(pair),
                             "repeats": self.investigator.repeats}, orders=orders,
                    books=books, pair=pair)

    def lookup(self, order_id):
        result = self.ranked.filter(C("order_id") == order_id)
        if result.is_empty():
            raise KeyError("No placed order with this ID in the selected session.")
        orders, books = self.evidence(result)
        return dict(order=orders[0], books=books)
