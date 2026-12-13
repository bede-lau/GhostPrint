# Offline ranking

Run `uv sync --locked` once on Python 3.12 or newer with the dependencies available. The locked environment and packaged estimator are sufficient for prediction. No credentials, labels, review server or network connection are needed.

```sh
uv run predict --input /data/private_test --output predictions.csv
uv run --offline pytest -q tests/test_backend.py
```

The input directory must contain `files.parquet` and every referenced `features/<file_id>.parquet`. Prediction rejects incomplete downloads. The local training directory is deliberately incomplete. Use a manifest limited to available files in a separate directory for a rehearsal. Preserve ID columns as strings when importing CSV.

## Data flow

1. [Prediction](../ghostprint/predict.py) validates unique metadata keys, units and file availability. It reads only the necessary columns for one file at a time. This bounds memory by session size at the cost of serial processing.
2. [Scoring](../ghostprint/scoring.py) checks message count when specified, sequence and time order. It uses the preceding snapshot for placement context, then collapses all resting spells for a placed ID. Only a TRADE with that resting ID counts as a fill. The observed span ends at the last recorded message and can understate exposure for open orders.
3. The fixed model receives eleven lifecycle and book features. Identifiers, symbols, labels and episodes stay outside its feature matrix. The scorer checks finite values and exact agreement with distinct PLACE keys. It breaks score ties by first placement sequence. The review queue and export consume this same ranked table. A score ranks a completed session and cannot establish intent.
4. The writer outputs files in string ID order with one header and full-precision scores. A same-filesystem rename publishes the complete CSV only after all sessions pass. A failed run leaves any previous export untouched.

## Training and limits

`uv run train-ghostprint --input data/train` replaces the packaged model using all locally present seeds for 700, 939 and LLOY. Each group must contribute at least one file. Use `--output candidate.pkl` for a separate fit. Labels join one-to-one only after feature extraction. Loading always uses the trusted bundled pickle, never an artifact from the prediction directory. The version uses the first ten hex digits of its SHA-256.

The bundled model `A-3d1a7d43da` was trained on three files, one per eligible group, covering 217,391 orders and 217 positives. Two local fits produced identical bytes. GSK was held out from this fit and HKEX 388 remains reserved. The [pilot](data-audit.md) explains the lifecycle choice and tradeoff with the peer-feature challenger.

The GSK rehearsal on `03d77ff58159` produced 117,461 distinct scores, AP 0.24249, precision 13/20, recall 13/118 and seven false alerts at 20. The offline CLI took 1.05 seconds with 345 MiB peak resident memory on the local Apple silicon machine with dependencies installed. Other development groups still need full-seed holdouts.

## Public batch rehearsal

`uv run --offline --locked predict --input data/public_test --output data/predictions.csv` processed 5,065,254 messages across all 25 public sessions. The CSV contains 1,938,047 finite scores. A separate check joined each file to its distinct PLACE keys and first placement sequences. There were no omissions, extra keys or duplicates. All scores and per-session ranks matched a fresh call to the review scorer, including first-placement tie breaks.

Two runs on the same machine took 2.54 and 1.91 seconds, with peak resident memory of 703.5 and 755.3 MiB respectively. Both exports had SHA-256 `a74430018a438eb8c04cb10f290780802c8c88ae3a2b7500fe9791372ca9ecfe`. This unlabelled batch measures execution and coverage only. No predictions were submitted.

The [backend tests](../tests/test_backend.py) run generated order histories through both the packaged model and a constant estimator. They check CSV round trips, rank ties and repeated placements. The same scorer rejects nonfinite outputs from substitute estimators before export.

## Comparing three and 48 training files

The [paired comparison](../research/compare.py) uses the same eleven features and training settings, varying only the number of seeds for 700, 939 and LLOY. The separate candidate used 3,458,285 orders and 3,472 positives. Both models scored the same 16 GSK simulations, comprising 1,890,712 placed orders and 1,888 positives.

| Model | Mean daily AP | Mean precision at 20 | Hits in 320 reviews |
|---|---:|---:|---:|
| Packaged, three files | 0.211945 | 64.69% | 207 |
| Candidate, 48 files | 0.241137 | 54.06% | 173 |

The candidate won on AP in 13 sessions and lost in three. On precision at 20 it won in three, tied in one and lost in 12. That amounts to 34 fewer true alerts within the analyst budget. These are 16 seeds of one calibration day. HKEX 388 remains reserved. This comparison left the packaged estimator and public predictions unchanged.

Reproduce with the trusted local training files. The fit took 4.73 seconds and comparison took 3.13 seconds on the same machine.

```sh
uv run --offline --locked train-ghostprint --input data/train --output data/candidate.pkl
uv run --offline --locked python research/compare.py
```
