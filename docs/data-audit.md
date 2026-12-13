# What is actually in the Pulse release?

**13 December 2026 · Training release only**<br>
[Product requirements](../PRD.md) · [Method decisions](research.md) · [Reproducible pilot](../research/pilot.py)

## Scope and provenance

Authenticated access to the [documented challenge API](https://f-hackathon-website-f-hackathon.apps.pulse.gcp.simudyne.com/hackathon) confirmed 80 training files, 25 public files and 25 private files. The private split is inaccessible to participants. This audit uses training data only. No predictions were submitted.

We read the full training metadata and label table plus the lexicographically first feature file in each calibration group. The selection rule is independent of scores and labels. Downloaded file sizes and MD5 checksums matched the organiser’s manifest. This was the original five-file pilot. The later [build verification](verification.md) covers 65 training files and all 25 public files. The ignored `.env` file holds `PULSE_API_KEY`. Only downloads require the key.

## Five market conditions behind 80 files

The unit of generalisation matters. Each instrument has one calibration date and 16 simulation seeds. A file split can still expose the same liquidity regime in training and validation. Keep those 16 seeds together. Reserve HKEX 388 for final model evaluation. Its schema, row counts and label totals have been checked, but its predictive performance has not been examined.

| Venue | Symbol | Date | Messages | Placed orders | Spoofs | Shares per lot | Tick |
|---|---|---|---:|---:|---:|---:|---:|
| HKEX | 388 | 2026-01-20 | 2,211,298 | 839,880 | 848 | 100 | 0.20 |
| HKEX | 700 | 2026-06-23 | 5,600,142 | 2,062,385 | 2,080 | 100 | 0.20 |
| HKEX | 939 | 2026-03-17 | 1,713,918 | 602,835 | 608 | 1,000 | 0.01 |
| LSE | GSK | 2026-04-14 | 4,723,987 | 1,890,712 | 1,888 | 1 | 1.00 |
| LSE | LLOY | 2026-01-20 | 1,814,731 | 793,065 | 784 | 1 | 0.01 |
| **Total** | | | **16,064,076** | **6,188,877** | **6,208** | | |

All label keys were unique and labels were binary. The observed positive rate was 0.1003%, with 38 to 130 positives per file. The 1,298 distinct file-episode pairs include 78 with one spoof and 523 with no labelled genuine leg. A further 1,132 **negative orders** belong to episodes. Requiring multiple layers or a visible beneficiary would remove valid examples. Treating every member as positive would introduce known errors.

## Pilot with four development days

One file each from 700, 939, GSK and LLOY gave 334,852 orders, including 335 positives. Each fold trained on three files and scored every placed order in the fourth. No episode, file ID, symbol or order ID entered the predictor. Each column below gives **daily average precision / true spoofs among the first 20**. The counts-only variant was added after seeing the first results, so its comparison is exploratory.

| Day | Rule | A · Lifecycle and book | B · A plus peer counts and volume | A plus peer counts only |
|---|---:|---:|---:|---:|
| 700 | .0022 / 0 | .3217 / 13 | .3941 / 18 | .3511 / 15 |
| 939 | .0078 / 0 | .3478 / 12 | .3841 / 14 | .4030 / 14 |
| GSK | .0013 / 0 | .2425 / 13 | .3619 / 11 | .2848 / 10 |
| LLOY | .0012 / 0 | .1089 / 9 | .0714 / 2 | .0288 / 2 |
| **Mean AP / total hits in 80** | **.0032 / 0** | **.2552 / 47** | **.3029 / 45** | **.2669 / 41** |
| Mean precision at 20 | 0% | 58.75% | 56.25% | 51.25% |
| Mean recall at 20 | 0% | 17.74% | 16.02% | 15.23% |
| Distinct episodes reached across four queues | 0 | 17 | 16 | 15 |

The competition metric favours B here. A yields two more true positives in 80 reviews and a stronger weakest day. In LLOY, 16 of B’s 18 false alerts had repeated placements. Removing peer volumes did not fix this. The median genuine initial distance in ticks was 14 for LLOY and 1, 0 and 1 for 700, 939 and GSK. The corresponding spoof medians were 4, 4, 3 and 4. This reversal is a reason to test local context. It does not by itself explain the failure.

**Decision.** Retain A as the working product baseline. Prioritise B for the next full-group comparison because it leads on the official metric. B has not passed the proposed analyst precision safeguard. Test B with within-file depth percentiles alongside raw ticks, and measure the incremental value of placement count by removing it. Choose the simplest variant that passes both checks. Freeze one scorer for the queue and submission. Do not use these four pilot days to claim generalisation to the private set.

## Why a simple filter fails

- Of 335 development spoofs, 19 did not end in a cancellation and 23 had at least one resting execution. The groups can overlap. A zero-fill gate alone would miss 6.9%.
- Of 334,517 development negatives, 258,271 ended in cancellation. A cancellation alert by itself would overwhelm the queue.
- Repeat placements occurred in 145 of 335 spoofs and 353 of 334,517 negatives. Some genuine orders had thousands of placements. Check whether this is a simulator-specific shortcut by measuring performance on single-placement orders separately.
- Across all five feature files, 443,621 PLACE rows collapsed to 387,377 order keys. Predicting once per PLACE row would create 56,244 extra rows. In each file the deduplicated keys matched the labels one to one.

## Reproduce the evidence

Run from the repository root with the local training files. The pilot is a research script. It writes no model, reads no key and makes no submission. The package manager may need to fetch dependencies on a fresh machine.

```sh
OMP_NUM_THREADS=4 POLARS_MAX_THREADS=6 uv run --no-project --python 3.12 \
  --with polars==2.2.0 --with numpy==2.5.5 --with scikit-learn==1.10.0 \
  python research/pilot.py
```

The sample IDs are `0ce48f4ece77` (388), `0299a79b7b00` (700), `084d705d7ad4` (939), `03d77ff58159` (GSK) and `019b15b9c028` (LLOY). The pilot tests a subset of the [planned features](research.md#feature-contract). A uses first placement size and price context, first-to-last observed span, event count distance, placements, fill count, cancellation state, last message size and withdrawal ratio. For a still-open order that span can understate its time at risk. Add explicit censoring before full training. B adds before/after terminal withdrawal counts and lots on each side at 8 and 64 messages. The rule ranks terminal cancellations by initial size percentile times inverse observed duration percentile.

In addition to script assertions, direct enumeration agreed with all 1,600 sampled peer-window count and volume comparisons across the five files. These checks cover data alignment and arithmetic. The final packaging, runtime on 25 days, analyst walkthrough and private score remain untested.
