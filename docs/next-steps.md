# Put more true spoofs in the first 20 alerts and help analysts defend each decision in under a minute.

## Which model should we take forward?

Test the **five-model sequence ensemble** as the candidate for the next release. It looks for two orders a few ticks apart that appeared and disappeared together. A nearby cancellation on its own is common. Requiring the same neighbour at both ends gives the reviewer a second order to inspect. Timing still cannot identify a trader or establish intent.

| Paired comparison | Mean daily AP | Spoofs in first 20 | False alerts |
|---|---:|---:|---:|
| [Four development groups, 64 sessions](sequence-study.md) | 0.242 → 0.441 | 745 → 855 of 1,280 | 535 → 425 |
| [One reserved group, 16 sessions](reserve-study.md) | 0.329 → 0.523 | 181 → 218 of 320 | 139 → 102 |

The reference is a lifecycle model refit without the held instrument. The published demo uses its original three-file fit. The reserved group is one HKEX instrument on one date with 16 simulation seeds. The candidate reached 70 of 168 episodes, up from 58. Even so, it missed 630 of 848 positive orders at this budget. AP rose in every reserved file, yet one queue fell from 20 correct alerts to 13. Show both measures. No official benchmark or private leaderboard comparison follows from these numbers.

## Public file rehearsal

[Two offline runs](../research/public_rehearsal.py) scored all 1,938,047 distinct placed orders on 25 unlabelled public sessions. Both CSVs passed exact ID, score and rank checks with identical SHA-256 fingerprints. The runs took 19.25 and 18.89 seconds including training and validation. Only 182 of 500 shortlisted orders overlapped the demo model's choices. That measures disagreement. Public labels are unavailable, so we cannot infer which choices were better. The script deletes its temporary files and leaves the existing predictions intact.

## Where to spend the next hour

1. **Rehearse a handoff.** Open the [three-case moderator sheet](analyst-trial.html) alongside Ghostprint. Have a second person try to reconstruct each decision. Count wrong fills and unsupported claims even when the analyst finishes quickly. [Analyst research](analyst-research.md) supports testing documentation and escalation. The time target is a product hypothesis.
2. **Prototype an evidence record.** Let a reviewer pin the selected order and its nearest matching neighbour. Include both entry and exit sequences, observed fills, one alternative explanation, model version, disposition and a follow-up question. Keep deferred cases visible. Preserve every original order rank and keep this record separate from prediction CSVs.
3. **Package the candidate separately.** Freeze weights, feature schema and version. Repeat the rehearsal from packaged weights and verify queue and CSV agreement and a rollback. Recheck the false-alert and episode tradeoff on a new calibration before claiming generalisation. The current [research scripts](../research/sequence_study.py) evaluate models in memory.

## After the demo

**Import first.** The existing [local workflow](../README.md#run-locally) opens compatible Pulse folders. For Sites, validate a pre-scored session package in the browser and keep it in memory. Bind decisions to a dataset fingerprint. Reject corrupt files without disturbing the current case.

**Investigate the weakest group.** On development data, compare raw timing with timing relative to the local message rate. Test whether a simultaneous pullback on both sides reduces false alerts, especially in LLOY. Hold the training budget fixed and measure AP, hits and distinct episodes. Do not choose another threshold on HKEX 388.

**Live scoring needs a new test.** Train on information available at each event. Change all messages after a chosen point and require identical earlier alerts. Pause on gaps and test recovery without duplicates before connecting a read-only feed. The [pilot plan](roadmap-review.md) covers access controls, case history, recovery and retention.
