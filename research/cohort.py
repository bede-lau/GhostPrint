"""Offline multiscale order-neighbour experiment. Run from the repository root."""
from pathlib import Path
import sys

import numpy as np
import polars as pl
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from ghostprint.scoring import FEATURES, features, read_files, read_tape

ROOT = Path("data/train")
OUT = Path("data/cohort")
C = pl.col


def cohort(tape, meta):
    """Estimate mass of neighbouring orders under alternative shared-clock kernels."""
    f = features(tape, meta)
    i, j, side, p, m, lot = (f[c].to_numpy() for c in
                             ("start", "end", "side", "price", "placements", "lots"))
    i, j = i.astype(np.int64), j.astype(np.int64)
    t = tape["timestamp"].cast(pl.Datetime("us")).cast(pl.Int64).to_numpy() / 1000
    a, b = t[i], t[j]
    dur = b - a
    price = np.rint(p / meta["tick_size"])
    stats = np.zeros((10, len(f)))
    for k in range(1, min(17, len(f))):
        u, v = slice(None, -k), slice(k, None)
        entry = a[v] - a[u]
        exit_gap = abs(b[v] - b[u])
        dx = abs(price[v] - price[u])
        # Count distinct events, not two messages sharing the same timestamp.
        mask = (side[u] == side[v]) & (entry > 0) & (dx > 0) & (dx <= 9)
        left, = np.nonzero(mask)
        right = left + k
        dt, de, d = entry[left], exit_gap[left], dx[left]
        r = abs(dur[left]-dur[right]) / (1 + np.maximum(dur[left], dur[right]))
        stacked = (m[left] > 1) & (m[right] > 1)
        joint = (de > 0) / ((1 + dt/20) * (1 + de/20))
        w = np.array([1/(1+dt/20), joint, joint*(d<=3), joint*(lot[left]==lot[right]),
                      1/((1+dt/50)*(1+de/2000)), stacked/(1+dt/3000),
                      (m[left]==m[right])/(1+dt/30), (de>0)/(1+de/30),
                      (de>0)/((1+dt/100)*(1+10*r)), (dt<500)*(de<500)*(de>0)])
        stats[:,left] += w
        stats[:,right] += w
    x = f.select(*FEATURES).with_columns(
        *[pl.Series(f"mass{k}", v) for k,v in enumerate(stats)],
        size_rank=f['lots'].rank()/len(f), size_frequency=pl.len().over("lots")/len(f),
        near_open=t[np.minimum(i+1,len(t)-1)]-a, near_close=b-t[np.maximum(j-1,0)],
        after_close=t[np.minimum(j+1,len(t)-1)]-b, before_open=a-t[np.maximum(i-1,0)])
    return f.select("file_id","order_id"), x.to_numpy().astype("f")


def run(predict):
    OUT.mkdir(exist_ok=True)
    rng = np.random.default_rng(1404)
    labels = pl.read_parquet(ROOT/"labels.parquet").partition_by("file_id",as_dict=True)
    train, test = [], []
    for group in read_files(ROOT).partition_by("symbol"):
        for n,row in enumerate(group.iter_rows(named=True)):
            if not predict and n >= 8: break
            key = row["file_id"]
            folder = ROOT if (ROOT/"features"/(key+".parquet")).is_file() else Path("data/reserve")
            ids,x = cohort(read_tape(folder,row),row)
            y = ids.join(labels[key,],on=["file_id","order_id"],validate="1:1",maintain_order="left")["label"].to_numpy()
            assert len(x)==len(y)
            if not predict and n>=6:
                test.append((key,x,y))
            else:
                take=(y==1)|(rng.random(len(y))<0.08)
                train.append((x[take],y[take]))
        print("loaded",group["symbol"][0],flush=True)
    x,y=map(np.concatenate,zip(*train))
    clf=HistGradientBoostingClassifier(max_iter=150,max_leaf_nodes=15,learning_rate=.08,
            l2_regularization=2,early_stopping=False,random_state=42).fit(x,y)
    if predict:
        pub=Path("data/public_test")
        scores=[]
        for row in read_files(pub).iter_rows(named=True):
            ids,x=cohort(read_tape(pub,row),row)
            scores.append(ids.with_columns(score=clf.decision_function(x)))
        pl.concat(scores).write_parquet(OUT/"scores.parquet")
    else:
        ap=[average_precision_score(y,clf.decision_function(x)) for _,x,y in test]
        print("held-seed AP",np.round(ap,4),np.mean(ap))


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        run("--public" in sys.argv)
