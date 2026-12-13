[![Ghostprint — Market surveillance. Which orders deserve a closer look?](docs/readme/ghostprint.svg)](https://ghostprint.bedelau59.chatgpt.site/)

<p align="center">
  <a href="https://ghostprint.bedelau59.chatgpt.site/"><strong>Open the demo</strong></a> &nbsp; · &nbsp;
  <a href="https://ghostprint.bedelau59.chatgpt.site/#validation">Try a blind comparison</a> &nbsp; · &nbsp;
  <a href="#architecture">Architecture</a> &nbsp; · &nbsp;
  <a href="#research">Research</a> &nbsp; · &nbsp;
  <a href="#run-locally">Run locally</a>
</p>

**117,461 orders. 118 labelled spoofs. Which 20 would you review?**

Ghostprint ranks potential spoofing orders in completed market simulations. An analyst can replay each order, check nearby trades and record why they would escalate, dismiss or defer the alert. The [public demo](https://ghostprint.bedelau59.chatgpt.site/) includes 65 Simudyne Pulse sessions and runs in the browser.

## Public leaderboard

**Ghostprint scored 0.804 mean daily AP** on Simudyne’s public test, 0.013 above the organiser baseline of **0.791**. Ghostprint ranked **1st of 6 entries** when checked. Simudyne matched **1,938,047 of 1,938,047 orders** across 25 simulations. Each session contributes equally to the mean, regardless of its order count.

| Entry | Mean daily AP | Gap to organiser |
| --- | ---: | ---: |
| Organiser baseline | 0.791 | — |
| Ghostprint · [five-model sequence ensemble](research/public_rehearsal.py) | 0.508 | −0.283 |
| Ghostprint · [multiscale timing model](research/cohort.py) | 0.604 | −0.187 |
| Ghostprint · [order graph and book pressure](research/joint_fit.py) | 0.664 | −0.127 |
| Ghostprint · [two-pass graph ranking](research/support.py) | 0.775 | −0.016 |
| Ghostprint · [burst and trade context](research/support.py) | 0.797 | +0.006 |
| Ghostprint · [four-model second pass](research/support.py) | **0.804** | **+0.013** |

[Public leaderboard in the hackathon console](https://f-hackathon-ui-f-hackathon.apps.pulse.gcp.simudyne.com/hackathon) (Pulse API key required) · [Challenge rules](https://f-hackathon-website-f-hackathon.apps.pulse.gcp.simudyne.com/hackathon) · Results checked 13 December 2026. The browser demo uses the original lifecycle model. The training studies below use separate evaluation splits.

### What improved the ranking?

Genuine orders can arrive and disappear together. The [first pass](research/joint_fit.py) scores each order using [timing, price ladders, book pressure and trades](research/zai_features.py). It keeps every labelled spoof and samples 3.5% of the negative orders during training.

The [second pass](research/support.py) reranks the top one in 30 orders per session. It checks whether nearby high-scoring orders share the same side, move together at different prices or withdraw at similar times. Three folds keep each training session out of the model that generates its first-pass scores. The winning model also counts separate bursts over 90 seconds to 30 minutes and measures the timing of trades and opposite-side orders around each burst.

The final ensemble averages the raw scores of four second-pass models trained with different tree sizes and feature subsets. This lifted public AP from 0.797 to **0.804**. On the 20-session development split it scored 0.799, compared with 0.688 for the first pass alone.

### Reproduce the ensemble submission

Provide all 80 labelled simulations in `data/train` (with optional fallback tapes in `data/reserve/features`) and all 25 public sessions in `data/public_test`. Run this from the repository root.

```sh
POLARS_MAX_THREADS=2 uv run --locked python research/support.py --ensemble --public
```

The script writes `data/cohort/ensemble.parquet` locally. Omit `--public` for a development comparison on 20 held-out simulations of the same five instruments. The public results informed model selection and do not establish performance on new instruments or real markets.

## Follow one order

Open the **GSK · 14 Apr 2026** session and select **#03**. A seller displayed 412 lots, moved two ticks closer to buyers and withdrew the entire order. Would you escalate?

![GSK ask number 3 was placed at 2,177, repriced to 2,175 after 286.950 ms and cancelled after 616.493 ms.](docs/readme/order-trace.svg)

1. **Measure the size.** Select **Placed**, then **Subtract order**. Displayed volume at 2,177 falls from 4,169 to 3,757 lots. The order accounted for 9.9% of that price level.
2. **Check the fills.** Two trades printed at 2,175 shortly after the cancellation. Both belonged to other orders. This ask received zero resting fills.
3. **Look for another explanation.** Three other asks and four bids also withdrew within eight messages on either side of the cancellation. A wider market pullback could explain the activity.

A defensible note might read *“Both sides withdrew. Check whether the same pattern recurs before escalating.”* The feed has no participant IDs, so timing alone cannot establish common ownership or intent.

[Walk through the demo](docs/demo.md) · [See the review screen](docs/review-desktop.png) · [Read the analyst research](docs/analyst-research.md)

## Architecture

The command line and browser use **one ranking per session**. Each distinct placed order gets one score, even when it changes price or size. Ties go to the earlier placement.

![Session data and trained weights feed scoring.py. The ranking goes to predict.py for CSV and review.py for evidence. The local server or static snapshot delivers the evidence to the browser.](docs/readme/architecture.svg)

| Where to look | What happens there |
| --- | --- |
| [Training](ghostprint/train.py) and [scoring](ghostprint/scoring.py) | Polars reconstructs order histories. A scikit-learn gradient-boosted tree model ranks them using 11 features, including size, lifetime, fills and distance from the best price. |
| [Review](ghostprint/review.py) and [investigation](ghostprint/investigation.py) | Rebuild book snapshots, find related orders and test how individual feature changes affect a score. Held-out labels enter the validation exercise after ranking. |
| [Local server](ghostprint/server.py) and [static exporter](tools/export_site.py) | Serve the same evidence from local Parquet files or a precomputed [browser snapshot](tools/site-client/). |
| [Analyst console](web/) and [prediction CLI](ghostprint/predict.py) | Keep decisions in browser storage. Export a case report for review or a separate CSV containing every scored order. |

[Architecture notes](architecture.md) · [Data contracts](design.md) · [Engineering decisions](decisions.md) · [Verification](docs/verification.md)

## Research

### How many spoofs fit into 20 reviews?

Across 16 simulations of one GSK trading day, the **demo model found 207 labelled spoofs in 320 review slots**. A simple rule that prioritised large, short-lived cancellations found zero. The model achieved **64.69% precision at 20** but reached only **10.96% of all spoofs**. Most positives remained outside the shortlist.

[Benchmark results](docs/demo.md#what-did-20-reviews-buy) · [Reproduce the comparison](research/demo_benchmark.py)

### Do nearby orders arrive and disappear together?

The [experimental model](research/sequence_study.py) looks for the **same neighbouring order** at both ends of a cancellation. It compares orders on the same side, one to four ticks apart, then combines timing, repricing and size features. Five models trained on different groups of simulation runs each contribute a rank.

We tested the method on [64 development sessions](docs/sequence-study.md), then froze it before evaluating 16 simulations of **HKEX 388**. The comparison below uses a lifecycle model refitted on the same four training instruments. The public demo still uses its original model.

| HKEX 388 holdout | Lifecycle model | Sequence ensemble |
| --- | ---: | ---: |
| Mean daily average precision (AP) | 0.329 | **0.523** |
| Labelled spoofs in 320 review slots | 181 | **218** |
| False alerts | 139 | **102** |
| Distinct episodes reached out of 168 | 58 | **70** |

![Across 16 HKEX simulations, AP improved every time. Hits in the top 20 improved in 13 simulations, tied in two and fell by seven in simulation 04.](docs/readme/reserve-results.svg)

**Why track both measures?** AP evaluates the full ranking. A reviewer sees only the first 20. In simulation 04, AP rose from 0.410 to 0.503 while the shortlist fell from 20 true positives to 13. The chart follows the [per-session results](docs/reserve-study.md#results-by-session) in file order.

These 16 runs share one instrument and one calibration date. Performance on a live exchange or a private test set remains unknown.

[Study design](docs/research.md) · [Feature experiments](docs/sequence-study.md) · [Holdout protocol](docs/reserve-study.md#protocol) · [Next experiments](docs/next-steps.md)

## Run locally

For a walkthrough without downloading data, [open the hosted demo](https://ghostprint.bedelau59.chatgpt.site/). To score your own compatible sessions, install Python 3.12+ and [uv](https://docs.astral.sh/uv/). The trained model is bundled. No runtime API key is required.

Place the extracted [Simudyne Pulse files](https://f-hackathon-website-f-hackathon.apps.pulse.gcp.simudyne.com/hackathon) under `data/train/`. Review requires `files.parquet` and at least one matching `features/<file_id>.parquet`. Add `labels.parquet` for the held-out GSK validation exercise.

```sh
uv sync --locked
uv run --offline ghostprint --input data/train
```

Open [localhost:8794](http://127.0.0.1:8794). **Escalate** saves a decision locally. It sends nothing to an external case system.

<details>
<summary><strong>Score an entire split</strong></summary>

Place the complete public split under `data/public_test/`. Every feature file listed in its manifest must be present.

```sh
uv run --offline predict --input data/public_test --output data/predictions.csv
```

The output columns are `file_id,order_id,score`. Read both IDs as strings to preserve leading zeros. The [public rehearsal](docs/backend.md#public-batch-rehearsal) produced 1,938,047 scores across 25 unlabelled sessions. This command makes no submission.

</details>

<details>
<summary><strong>Run the tests and reproduce the demo benchmark</strong></summary>

Use Node.js 22.7+ for the browser tests. Some integration checks skip when local data is absent. The benchmark requires all 16 GSK sessions and their labels.

```sh
uv run --offline --locked pytest -q
node --test web/*.test.mjs
uv build --offline --wheel
uv run --offline --locked python research/demo_benchmark.py
```

</details>

<details>
<summary><strong>Rebuild the static demo</strong></summary>

From a fresh checkout with dependencies and authorised simulation files in place, copy the browser assets and replace the local HTTP adapter with the static reader.

```sh
mkdir -p sites/ghostprint/dist
cp web/*.html web/*.js web/*.css web/*.svg web/*.png web/*.json sites/ghostprint/dist/
cp tools/site-client/*.js sites/ghostprint/dist/
uv run --offline python tools/export_site.py
python3 -m http.server 8864 --bind 127.0.0.1 --directory sites/ghostprint/dist
```

Open [the static preview](http://127.0.0.1:8864/). It includes simulation histories and validation answers. Keep generated sessions and credentials out of Git. To check the snapshot against a local server using the same inputs, run `node tools/verify_site.mjs 8794`.

</details>
