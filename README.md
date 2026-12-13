[![Ghostprint — Market surveillance. Which orders deserve a closer look?](docs/readme/ghostprint.svg)](https://ghostprint.bedelau59.chatgpt.site/)

<p align="center">
  <a href="https://ghostprint.bedelau59.chatgpt.site/"><strong>Open the demo</strong></a> &nbsp; · &nbsp;
  <a href="https://ghostprint.bedelau59.chatgpt.site/#validation">Try a blind comparison</a> &nbsp; · &nbsp;
  <a href="#simudyne-leaderboard-results">Results</a> &nbsp; · &nbsp;
  <a href="#architecture">Architecture</a> &nbsp; · &nbsp;
  <a href="#research">Research</a> &nbsp; · &nbsp;
  <a href="#run-locally">Run locally</a>
</p>

**117,461 orders. 118 labelled spoofs. Which 20 would you review?**

Ghostprint ranks potential spoofing orders in completed market simulations. An analyst can replay each order, check nearby trades and record why they would escalate, dismiss or defer the alert. The [public demo](https://ghostprint.bedelau59.chatgpt.site/) includes 65 Simudyne Pulse sessions and runs in the browser.

<a id="public-leaderboard"></a>

## Simudyne leaderboard results

**Ghostprint ranked first on both boards.** On the public test it scored **0.821** mean daily average precision (AP) against Simudyne’s **0.791** organiser baseline. That’s **+0.030 AP**, or **3.79% higher** relative to the baseline.

| Test set | Rank | Ghostprint | Comparison on the same set | Lead |
| --- | ---: | ---: | --- | ---: |
| Private · final submission | **1 of 5** | **0.805** | Runner-up · 0.636 | **+0.169** |
| Public · best submission | **1 of 6** | **0.821** | Organiser baseline · 0.791 | **+0.030** |

The private board lists no organiser baseline. Its margin compares the top two submissions. Simudyne matched every order across 25 sessions per split, with **1,937,785** orders on the private test and **1,938,047** on the public test. Each session carries equal weight.

[Live standings](https://f-hackathon-ui-f-hackathon.apps.pulse.gcp.simudyne.com/hackathon) · [Scoring rules](https://f-hackathon-website-f-hackathon.apps.pulse.gcp.simudyne.com/hackathon#final) · Checked 13 December 2026. The console requires a Pulse API key. Look for **Bede Lau** on each board.

### How the model ranks orders

The [first pass](research/joint_fit.py) scores every order using [timing, price ladders, book pressure and trades](research/zai_features.py). During training it keeps all labelled spoofs and samples 3.5% of the other orders. Three training folds ensure each session’s first-pass scores come from a model trained on other sessions.

The [second pass](research/support.py) reviews the highest-scoring one in 30 orders plus orders within 12 placements of a strong alert. It uses [38 additional features](research/refine_graph.py) to distinguish coordinated withdrawals from ordinary activity on both sides of the book. Four models contribute equally to the final ranking.

<details>
<summary><strong>See all eight public submissions</strong></summary>

| Model | Mean daily AP | Gap to organiser |
| --- | ---: | ---: |
| [Five-model sequence ensemble](research/public_rehearsal.py) | 0.508 | −0.283 |
| [Multiscale timing](research/cohort.py) | 0.604 | −0.187 |
| [Order graph and book pressure](research/joint_fit.py) | 0.664 | −0.127 |
| [Two-pass graph ranking](research/support.py) | 0.775 | −0.016 |
| Burst and trade context | 0.797 | +0.006 |
| Four-model second pass | 0.804 | +0.013 |
| Wider shortlist | 0.809 | +0.018 |
| [Wider shortlist with group and trade features](research/refine_graph.py) | **0.821** | **+0.030** |

</details>

### Reproduce the submitted model

Use Python 3.12 and the released Pulse files. Put all 80 labelled simulations in `data/train/`, with `data/reserve/features/` available as a fallback for training tapes. Extract each test split into its own directory, `data/public_test/` or `data/private_test/`. From the repository root, run the command for the split you want to score.

```sh
uv sync --locked --python 3.12
POLARS_MAX_THREADS=2 uv run --offline --locked python research/support.py --graph --public
POLARS_MAX_THREADS=2 uv run --offline --locked python research/support.py --graph --private
```

These commands fit the model locally and write `data/cohort/wide-graph.parquet` and `data/cohort/wide-graph-private.parquet` respectively. Neither command uploads predictions. A separate run reproduced the submitted private file byte for byte.

The public scores informed model selection. Simudyne allowed one private submission. Both tests use simulated order flow. Performance on live exchanges remains untested. The [browser demo](https://ghostprint.bedelau59.chatgpt.site/) uses the original lifecycle model.

## Follow one order

Open the **GSK · 14 Apr 2026** session and select **#03**. A seller displayed 412 lots, moved two ticks closer to buyers and withdrew the entire order. Would you escalate?

![GSK ask number 3 was placed at 2,177, repriced to 2,175 after 286.950 ms and cancelled after 616.493 ms.](docs/readme/order-trace.svg)

1. **Measure the size.** Select **Placed**, then **Subtract order**. Displayed volume at 2,177 falls from 4,169 to 3,757 lots. The order accounted for 9.9% of that price level.
2. **Check the fills.** Two trades printed at 2,175 shortly after the cancellation. Both belonged to other orders. This ask received zero resting fills.
3. **Look for another explanation.** Three other asks and four bids also withdrew within eight messages on either side of the cancellation. A wider market pullback could explain the activity.

A defensible note might read *“Both sides withdrew. Check whether the same pattern recurs before escalating.”* The feed has no participant IDs, so timing alone cannot establish common ownership or intent.

[Walk through the demo](docs/demo.md) · [See the review screen](docs/review-desktop.png) · [Read the analyst research](docs/analyst-research.md)

## Architecture

The demo’s prediction CLI and browser use **one ranking per session**. Each distinct placed order gets one score, even when it changes price or size. Ties go to the earlier placement.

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

These 16 runs share one instrument and one calibration date. This earlier experiment is separate from the [leaderboard evaluation](#simudyne-leaderboard-results).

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
<summary><strong>Score an entire split with the demo model</strong></summary>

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
