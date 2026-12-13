# Algosoup | Spoof order review

**Product requirements · 13 December 2026 · Proposed MVP**<br>
**User** Exchange surveillance analyst reviewing a completed simulated session<br>
**Decision** Which orders deserve investigation, and what evidence could change my mind?

[Research and experiments](research.md) · [Data audit](data-audit.md) · [Official challenge](https://f-hackathon-website-f-hackathon.apps.pulse.gcp.simudyne.com/hackathon#account)

## 1. What we should build

Give the analyst the 20 highest-ranked orders from one session. Selecting an order reveals what appeared on the book, how the order evolved, what else traded and whether the surrounding market withdrew at the same time. The analyst can dismiss it or send it for further review in under a minute. Every claim links to events in that file.

We will score **every placed order** with an offline CPU model. The submission and the analyst queue use exactly the same scores. Only the queue is shortened. A high rank is a reason to look closer. The data cannot establish ownership or intent.

The original event brief, pp. 1–2, asks for detection, precision and a useful dashboard across examples of abuse. The [special-track rules](https://f-hackathon-website-f-hackathon.apps.pulse.gcp.simudyne.com/hackathon) define a narrower scored task. We follow those rules for ranking and use the PDF to design the investigation experience. The private ranking is determined by average precision across days. There is no published numeric dashboard weight.

**Decision from the [first pilot](data-audit.md#pilot-with-four-development-days).** Build the queue against the lifecycle and book model first. It found 47 spoofs in 80 reviews. Adding nearby withdrawals raised mean daily AP from 0.255 to 0.303 but reduced correct top-20 alerts on LLOY from nine to two. Make that variant the first challenger on the full release. The four development files are too few to declare a winner.

## 2. Success criteria

| Question | Measure | Acceptance test |
|---|---|---|
| Do spoof orders rise to the top? | Average precision (AP) over all placed orders within each file, then arithmetic mean across files | Compare the candidate against a simple size-and-cancellation rule and the lifecycle-only model on identical unseen days. Publish the result even if the rule wins. |
| What does reviewing 20 orders buy? | Mean precision and recall at 20, false alerts per 20 and distinct spoof episodes found | Show daily numerators and denominators, plus the weakest calibration group. Count each reviewed order once. |
| Can an analyst defend a decision? | Time to locate the source events, name one reason for and against escalation and record a disposition | In a timed walkthrough, complete each of three previously unseen examples within 60 seconds. Track incomplete tasks. |
| Can the organisers reproduce it? | Unique order coverage, schema, runtime, memory and determinism | On an offline CPU replay, output one finite score for 100% of eligible keys, zero extra or duplicate keys and identical ranks on rerun. |

The review budget of 20, the usability test and the timing milestones below are team choices. No performance target has been passed merely by specifying it. Accuracy across all orders would flatter a detector that misses every spoof.

## 3. Analyst experience

**Open the day.** Choose a session by venue, symbol, date and simulation ID. Show total scored orders, the review budget, progress and model version. Rank within that file. Rows show rank, local time, side, size in lots, ticks from the best price, terminal state and one concrete observation. Display raw score as a ranking value, never as a confidence percentage. Provide top 20, top 50 and search by exact ID. Filters preserve the original rank.

**Inspect one order.** Keep the list visible while the detail pane changes. Show order ID, resting spells, partial fills, amendments, replacements and final state on a sequence-ordered strip. Mark nearby independent executions separately from confirmed fills of the selected order. Jump to the messages immediately before and after placement and withdrawal. Show the observed ten-level ladder at each point with price, side and quantity, plus a text table. Distinguish bid and ask with words as well as colour.

**Challenge the alert.** Show a reason to investigate beside contrary evidence. For example, many same-side orders disappeared together, but the other side also withdrew. Expose counts and the exact window. If the focal remainder is known and visible, let the analyst subtract it at its observed price to see its share of displayed depth. Hold all other prices and sizes fixed. This is arithmetic on one snapshot. It cannot reconstruct how the market would have reacted. Disable the control outside visible depth and say why.

**Decide.** Offer “Escalate”, “Dismiss” and “Defer” with an optional note and undo. Save the decision locally against model version, file and order. Return to the next unreviewed row. Analyst actions must never change the submission. Unknown values stay unknown. If the source file is missing, keep the rank visible, flag replay as unavailable and disable unsupported claims.

**Validation mode only.** Pair a held-out alert with a similar genuine order from that day using side, size, distance and duration. Hide labels until the reviewer chooses. Reveal both labels and the rank of each, including one real model error if present. Show when no close comparison exists. On public or private files remove truth controls and label-based metrics entirely.

## 4. The data contract

The [live specification](https://f-hackathon-website-f-hackathon.apps.pulse.gcp.simudyne.com/hackathon) describes 80 labelled training simulations, 25 unlabelled public files and 25 hidden final files. About one order in a thousand is a spoof. LSE and HKEX are calibration venues. Multiple files can represent different runs of the same instrument-day. The organiser warns of unfamiliar instruments or days and spoof setups outside training.

| Input | Required interpretation |
|---|---|
| Per-file Parquet | L3 messages in exchange sequence and ten levels per side **after** each message. Use the preceding row for the pre-event book. Preserve exchange-local timestamps. |
| File metadata | Use tick and lot sizes for units. Use exchange, symbol and date for grouping and stress tests. Keep IDs as strings. |
| Order identity | One prediction per distinct (file_id, order_id) with a PLACE. A cancellation followed by a new placement of that ID can be a replacement. A purely aggressive ID never placed is ineligible. |
| Executions | TRADE side and order ID describe the resting order. The aggressor has a separate ID. Keep confirmed executions apart from surrounding trade activity. |
| Training truth | Only label 1 denotes a spoof. An episode can contain a genuine order labelled 0, or lack a resting beneficiary. Use episode IDs for audits only. No participant IDs are available. |

## 5. Build order and release decision

1. **Ingest one file at a time.** Validate sequence, units, required columns and distinct placed keys. Collapse spells to a compact order table. Join training labels only after feature generation. Exclude identifiers, calibration dates, episode membership and ground truth from predictors.
2. **Fit a supervised baseline.** Use a small CPU histogram tree ensemble on size in lots, depth, time exposed, replacements, fills and withdrawal behaviour. Apply the same feature definitions to every file. No compulsory cancellation, size, speed or trade condition.
3. **Test surrounding behaviour.** Compare same-side and opposite-side withdrawals over short and longer message windows. Test nearby trade direction and timing separately. Keep an addition only when grouped validation supports it. See [experiment gates](research.md#evaluation-protocol).
4. **Freeze and replay.** Split by calibration group before fitting. Rotate 700, 939, GSK and LLOY as development holdouts with all 16 seeds together. Reserve all 16 HKEX 388 files for a single final evaluation. Bundle the selected weights, feature version and dependency lock. Generate the evidence view from the scored file and the corresponding raw messages.

## 6. Hand-in and constraints

Supply a repository with `pyproject.toml`, a `predict` console entry point and trained weights available locally. The organiser invokes the following command on CPU without network access.

```sh
uv run predict --input /data/private_test --output predictions.csv
```

The input contains `files.parquet` and `features/<file_id>.parquet`. Write exactly `file_id,order_id,score`. Round-trip both ID columns as strings, preserving leading zeros and exponent-like hex. Reject invalid outputs before release. Public uploads can use Parquet to avoid spreadsheet coercion. Score unseen folders without training labels, API credentials, the review UI or a hosted service.

Use the documented Pulse endpoints only. Keep the key and downloaded files outside version control. No live connections, external market data, extra simulation, other abuse detectors, production case management or automated accusations. The site still marks the CPU time limit, team size, deadline, hand-in channel and outside-data permission as pending. Confirm these before final hand-in. Use supplied files alone in the meantime.

## 7. Two-hour execution plan

| Elapsed | Detector and data | Analyst product and verification |
|---|---|---|
| 0–15 min | Freeze groups, check one file and emit valid rule scores. | Define shared score and evidence fields. Pick a held-out session for replay. |
| 15–45 min | Stream lifecycle features, fit baseline and report per-file AP. | Build queue, evidence table and exact event jumps using rule output. |
| 45–75 min | Add peer withdrawals. Compare paired results. Try trade context only if affordable. | Add book snapshots, contradictory evidence and review state. |
| 75–100 min | Freeze model, run untouched validation, package CPU runner. | Add the matched comparison if time allows. Check the actual highest-ranked mistakes. |
| 100–120 min | Run offline public-folder rehearsal, measure resources and verify keys. | Time three tasks and rehearse the demo using the same saved scores. |

These are parallel workstreams. Start the remaining downloads immediately and use the local pilot files until they finish. With a single builder, cut the trade experiment, matched comparison and depth subtraction first. Keep the ranked list, event trace, independent evaluation and runnable submission. If training stalls, package the best verified simpler scorer and disclose its training coverage. If time extends beyond two hours, prioritise additional group holdouts and hard-negative analysis before adding interface features.
