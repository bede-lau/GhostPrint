"""Build the public, read-only model walkthrough. No weights or order labels."""
import json
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from ghostprint.scoring import FEATURES, load_model, read_files, read_tape, score_day

BASE = Path(__file__).resolve().parents[1]
BUDGETS = [5, 10, 20, 50, 100]
REFERENCE = "03d77ff58159"


def trace(estimator, samples):
    """Record branch topology and visited comparisons. Omit training rows and leaf values."""
    trees = []
    for (predictor,) in estimator._predictors:
        nodes = predictor.nodes
        if nodes["is_categorical"].any():
            raise ValueError("The walkthrough supports numeric splits only")
        topology = []
        for node in nodes:
            topology.append([] if node["is_leaf"] else
                            [int(node[k]) for k in ("feature_idx", "left", "right")])
        visited = {}
        for sample in samples:
            pos = 0
            while topology[pos]:
                feature, left, right = topology[pos]
                threshold = float(nodes[pos]["num_threshold"])
                visited[pos] = threshold
                pos = left if sample[feature] <= threshold else right
        trees.append(dict(nodes=topology, thresholds=visited))
    return trees


def example(day, model):
    target = day.row(2, named=True)
    population = day.filter(pl.col("side") == target["side"])
    variants = {"observed": None, "placements": 1, "distance": 0,
                "lots": population["lots"].median(), "elapsed": population["elapsed"].median()}
    inputs = [dict(target, **({name: value} if value is not None else {}))
              for name, value in variants.items()]
    samples = np.array([[r[key] for key in FEATURES] for r in inputs], dtype=float)
    if not np.isfinite(samples).all():
        raise ValueError("The reference requires complete features")
    with threadpool_limits(limits=4):
        curves = np.array([p[:, 1] for p in model.estimator.staged_predict_proba(samples)]).T
        np.testing.assert_allclose(curves[:, -1], model.estimator.predict_proba(samples)[:, 1])
    np.testing.assert_allclose(curves[0, -1], target["score"])
    return dict(rank=target["rank"], orders=day.height, side=target["side"],
                trees=trace(model.estimator, samples), features=FEATURES,
                scenarios=[dict(change=k, inputs=x.tolist(), scores=y.tolist())
                           for k, x, y in zip(variants, samples, curves)])


def build(root):
    model = load_model()
    files = read_files(root)
    test = files.filter(pl.col("symbol") == "GSK")
    train = files.filter(pl.col("file_id").is_in(model.training_files))
    if (test.height != 16 or train.height != len(model.training_files)
            or set(test["file_id"]).intersection(model.training_files)
            or test["date"].n_unique() != 1):
        raise ValueError("Expected one GSK calibration day held out from training")
    labels = pl.scan_parquet(root / "labels.parquet")
    fitted = labels.filter(pl.col("file_id").is_in(model.training_files)).select("label").collect()
    config = model.estimator.get_params()
    result = dict(version=model.version, budgets=BUDGETS, runs=[], date=str(test["date"][0]),
                  train=dict(symbols=train["symbol"].to_list(), count=fitted.height,
                             positives=fitted["label"].sum()),
                  params={k: config[k] for k in ("learning_rate", "max_leaf_nodes", "max_bins",
                          "min_samples_leaf", "l2_regularization", "loss", "random_state")})
    for metadata in test.iter_rows(named=True):
        key = metadata["file_id"]
        ranked = score_day(read_tape(root, metadata), metadata, model)
        if key == REFERENCE:
            result["example"] = example(ranked, model)
        truth = labels.filter(pl.col("file_id") == key).select("order_id", "label").collect()
        day = ranked.join(truth, on="order_id", validate="1:1", maintain_order="left")
        if (day.height != ranked.height or day.height != truth.height or day.height < max(BUDGETS)
                or day["label"].null_count() or not day["label"].is_in([0, 1]).all()):
            raise ValueError("Incomplete evaluation")
        run = dict(total=day.height, positives=day["label"].sum())
        for name in ("score", "rule"):
            queue = day if name == "score" else day.sort(["rule", "start"], descending=[True, False])
            run[name] = dict(hits=[queue["label"].head(n).sum() for n in BUDGETS],
                             ap=float(average_precision_score(day["label"], day[name])))
        result["runs"].append(run)
    if "example" not in result:
        raise ValueError("Reference session unavailable")
    return result


if __name__ == "__main__":
    output = json.dumps(build(BASE / "data/train"), allow_nan=False, separators=(",", ":"))
    (BASE / "web/model-atlas.json").write_text(output + "\n")
