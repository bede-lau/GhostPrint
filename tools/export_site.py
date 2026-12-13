"""Refresh session data in an existing Ghostprint Sites checkout.

The Sites client has its own browser transport. Preserve its code on refresh.
"""
from pathlib import Path
import argparse
import gzip
import json
import struct

import numpy as np
import polars as pl

from ghostprint.investigation import PROBES, RADIUS
from ghostprint.review import Catalog, Session, LEVELS
from ghostprint.scoring import load_model

BASE = Path(__file__).resolve().parents[1]
DEST = BASE / "sites/ghostprint/dist"


def write_json(path, value):
    path.write_text(json.dumps(value, allow_nan=False, separators=(",", ":")))


def pack_scores(session, path):
    # IDs are opaque. The eight-byte encoding is reversible including leading zeros.
    ids = session.ranked["order_id"].str.to_integer(base=16, dtype=pl.UInt64).to_numpy()
    scores = session.ranked["score"].to_numpy().astype("<f8")
    assert np.isfinite(scores).all()
    with gzip.open(path, "wb", compresslevel=4) as sink:
        sink.write(ids.astype(">u8").tobytes())
        sink.write(scores.tobytes())


def pack_lookup(session, tick, path):
    """Columnar tape for exact searches. References are session ranks, never labels."""
    tape = session.tape
    ranks = session.ranked.select("order_id", "rank")
    mapped = (tape.select("order_id", "aggressor_order_id")
              .join(ranks, on="order_id", how="left", maintain_order="left")
              .join(ranks.rename({"order_id":"aggressor_order_id", "rank":"agg"}),
                    on="aggressor_order_id", how="left", maintain_order="left"))
    assert mapped.height == tape.height and mapped["rank"].null_count() == 0
    times = tape["timestamp"].dt.time().cast(pl.Int64).to_numpy() // 1000
    # Use local microseconds. Only the elapsed feature requires nanoseconds.
    assert (tape["timestamp"].cast(pl.Int64).to_numpy() % 1000 == 0).all()
    def price(column):
        raw = tape[column].to_numpy()
        ticks = np.rint(np.nan_to_num(raw) / tick)
        assert np.allclose(ticks * tick, np.nan_to_num(raw), atol=1e-7, rtol=0)
        return ticks.astype("<i4")
    def size(column):
        raw = np.nan_to_num(tape[column].to_numpy())
        assert (raw % session.lot == 0).all()
        return (raw // session.lot).astype("<i4")
    kind = tape["msg_type"].replace_strict({"PLACE":1,"TRADE":2,"CANCEL":3,"AMEND":4},
                                            return_dtype=pl.Int8).to_numpy()
    flags = (kind * tape["side"].to_numpy()).astype("i1")
    flags[session.ranked.filter(pl.col("cancel"))["end"].to_numpy()] *= 2
    with gzip.open(path, "wb", compresslevel=3) as sink:
        sink.write(struct.pack("<IdQ", tape.height, tick, int(times[0])))
        def column(values):
            # Transpose the byte planes to compress stable higher bytes efficiently.
            a = values.astype("<u4")
            sink.write(a.view(np.uint8).reshape(len(a), 4).T.tobytes())
        column(np.diff(times, prepend=times[0]))
        column(mapped["rank"].to_numpy())
        column(mapped["agg"].fill_null(0).to_numpy())
        column(price("price"))
        column(size("size"))
        sink.write(flags.tobytes())
        for side, level in LEVELS:
            p = price(f"{side}_price_{level}")
            q = size(f"{side}_size_{level}")
            changed = np.flatnonzero((np.diff(p, prepend=0) != 0) | (np.diff(q, prepend=0) != 0))
            sink.write(struct.pack("<I", len(changed)))
            column(np.diff(changed, prepend=0))
            column(p[changed])
            column(q[changed])


def pack_investigation(session, path):
    """Exact alternative scores. Compress unchanged scores as missing values."""
    stats = session.investigator
    scores = stats.sensitivity_scores()
    scores[scores == session.ranked["score"].to_numpy()[:, None]] = np.nan
    header = json.dumps(dict(baselines=stats.baselines, probes=PROBES, radius=RADIUS,
                             count=len(scores)), allow_nan=False).encode()
    with gzip.GzipFile(filename=path, mode="wb", compresslevel=4, mtime=0) as sink:
        sink.write(struct.pack("<I", len(header)))
        sink.write(header)
        sink.write(scores.T.astype("<f8").tobytes())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases-only", action="store_true",
                        help="Reuse verified matching session tapes and rankings")
    parser.add_argument("--stage", type=Path, default=DEST)
    args = parser.parse_args()
    if not (DEST / "archive.js").is_file():
        raise SystemExit("Open the Ghostprint Sites checkout before refreshing session data")
    catalog = Catalog(BASE / "data/train", load_model())
    dest = args.stage / "sessions"
    dest.mkdir(parents=True, exist_ok=True)
    if args.cases_only:
        if json.loads((DEST / "sessions.json").read_text()) != catalog.listing():
            raise ValueError("Catalog changed, run full export")
    write_json(args.stage / "sessions.json", catalog.listing())
    for key in [catalog.default] + [k for k in catalog.rows if k != catalog.default]:
        session = Session(catalog, key)
        folder = dest / key
        folder.mkdir(exist_ok=True)
        overview = session.overview
        if args.cases_only:
            existing = DEST / "sessions" / key
            old = json.loads((existing / "overview.json").read_text())
            stripped = [{k: v for k, v in row.items() if k != "investigation"}
                        for row in overview["orders"]]
            for order in old["orders"]:
                order.pop("investigation", None)
            previous = dict(overview, orders=stripped, session=overview["session"].copy())
            for item in (previous, old):
                item["session"].pop("repeats", None)
            if json.loads(json.dumps(previous)) != old:
                raise ValueError(f"{key} overview changed, run full export")
            if session.validation and json.loads((existing / "reveal.json").read_text()) != session.validation[1]:
                raise ValueError(f"{key} pair changed, run full export")
        write_json(folder / "overview.json", overview)
        pack_investigation(session, folder / "investigation.bin")
        if args.cases_only:
            print(key, session.ranked.height, flush=True)
            continue
        if session.validation:
            write_json(folder / "reveal.json", session.validation[1])
        pack_scores(session, folder / "scores.bin")
        pack_lookup(session, catalog.rows[key]["tick_size"], folder / "lookup.bin")
        print(key, session.ranked.height, flush=True)


if __name__ == "__main__":
    main()
