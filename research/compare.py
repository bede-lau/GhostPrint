"""Compare the packaged model and locally trained candidate on GSK only."""
from pathlib import Path
import pickle

import numpy as np
import polars as pl
from sklearn.metrics import average_precision_score

from ghostprint.scoring import FEATURES, Model, load_model, read_files, read_tape, score_day
from ghostprint.train import TRAIN_SYMBOLS


def main():
    root = Path("data/train")
    files = read_files(root)
    allowed = set(files.filter(pl.col("symbol").is_in(TRAIN_SYMBOLS))["file_id"])
    gsk = files.filter(pl.col("symbol") == "GSK")
    # Trusted output of the local training CLI only.
    columns, ids, estimator = pickle.loads(Path("data/candidate.pkl").read_bytes())
    baseline = load_model()
    if (columns != FEATURES or len(ids) != 48 or set(ids) != allowed
            or not set(baseline.training_files) <= allowed or gsk.height != 16):
        raise ValueError("Expected 48 eligible training files and 16 held-out GSK sessions")
    models = (baseline, Model("candidate", ids, estimator))
    labels = pl.scan_parquet(root / "labels.parquet")
    results = []
    print("file_id  orders  positives  packaged_AP  hits@20  candidate_AP  hits@20")
    for row in gsk.iter_rows(named=True):
        key = row["file_id"]
        tape = read_tape(root, row)
        truth = labels.filter(pl.col("file_id") == key).select("order_id", "label").collect()
        daily = []
        for model in models:
            ranked = score_day(tape, row, model)
            day = ranked.join(truth, on="order_id", validate="1:1", maintain_order="left")
            if (day.height != truth.height or day.height != ranked.height or
                    day["label"].null_count() or not day["label"].is_in([0, 1]).all()):
                raise ValueError(f"{key}: invalid or incomplete truth")
            daily.append((average_precision_score(day["label"], day["score"]),
                          day["label"].head(20).sum()))
        print(key, truth.height, truth["label"].sum(), *(f"{ap:.6f} {hits}" for ap, hits in daily))
        results.append(daily)
    paired = np.asarray(results)
    for model, (ap, hits) in zip(models, paired.mean(axis=0)):
        print(model.version, f"mean AP {ap:.6f}  mean P@20 {hits / 20:.6f}  hits {hits * len(gsk):.0f}/320")
    for metric, delta in zip(("AP", "P@20"), (paired[:, 1] - paired[:, 0]).T):
        print(metric, "candidate wins/ties/losses", (delta > 0).sum(), (delta == 0).sum(), (delta < 0).sum())


if __name__ == "__main__":
    main()
