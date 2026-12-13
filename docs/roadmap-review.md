# Ghostprint product roadmap

**Build a replayable investigation first.** A reviewer should be able to show a colleague what changed, which event supports each claim and what might change the decision. The current [brief](full-brief.md) covers completed synthetic sessions. A connected feed or real client data would require a separate pilot.

## 1. Make the next demo measurable

Give [GSK order #03](demo.md) a play button, pause, single-message stepping and a speed control. Keep the exchange sequence and clock visible. Mark the score as a **completed-session rank**. Show the known 412 of 4,169 lots at placement, the reprice and cancellation. Link the claim about seven other withdrawals to their sequence numbers. Show both sides of the eight-message window. Mark skipped spans explicitly when the [history limit](../design.md) applies.

Add a **case summary** that captures the session, exact string ID, model version, rank, supporting and contrary evidence, source sequences, note and disposition. Keep it separate from the three-column prediction export. Let a reviewer reopen the same evidence. Group repeated alerts around a common withdrawal window as a navigation aid while preserving every underlying rank. Never infer common ownership from proximity.

**Acceptance test.** Time three unfamiliar cases, including a false alert and a partially filled order. Within 60 seconds each, can an analyst locate the events, explain evidence on both sides and record a decision? Record incomplete cases and wrong event references. [Existing browser checks](verification.md) establish functional coverage only.

## 2. Open another dataset without a hosted upload

| Route | First release | Acceptance test |
|---|---|---|
| Local raw data | Add a folder preflight to the [existing Python workflow](../README.md#run-locally). Check the manifest, required columns, units, IDs, sequencing and missing files before scoring. Show a file-level error report. Allow partial review and require complete prediction coverage. | Reopen the 25 public files. Match all 1,938,047 scored keys, scores and ranks against the CLI. Reject a corrupted file without replacing a valid result. |
| Browser-only review | Accept a pre-scored session bundle through a file picker. Read it in a worker using the [File API](https://developer.mozilla.org/en-US/docs/Web/API/File_API). Include schema version, data checksum, model version, original IDs, scores and evidence. Keep imported data in memory by default. | Open a bundle with outbound requests blocked. Verify search, book snapshots, rank parity, leading zeros, memory limits and a clear-data action. |

The current [site packer](../tools/export_site.py) assumes hexadecimal IDs, integer lots and microsecond timestamps. Validate those assumptions or introduce a lossless format before accepting arbitrary datasets. Add a dataset fingerprint to decision keys to prevent notes crossing datasets that reuse IDs. Exclude answer files from ordinary bundles and keep weights outside all imports. [Scikit-learn warns against loading untrusted pickle files](https://scikit-learn.org/stable/model_persistence.html).

## 3. Improve training before changing the default

**Update.** The grouped comparison and frozen HKEX evaluation below are now complete. See the [results and next steps](next-steps.md).

The [48-file candidate](backend.md#comparing-three-and-48-training-files) raised mean AP from 0.212 to 0.241 while losing 34 hits in 320 reviews on one GSK instrument-day. Repeat the comparison across four instrument-day holdouts, keeping all seeds together. Test lifecycle alone, then withdrawal context and trade context separately. Report daily AP, precision and recall at 20, false alerts, distinct episodes and the weakest group. Freeze the selection rule before opening the reserved HKEX 388 evaluation. Use one versioned scorer for the queue and CSV in each run.

## 4. Pilot live scoring on recorded messages

Train a separate model using only information observable at each decision time. Start with one alert opportunity at placement and a second at withdrawal. The [batch scorer](../ghostprint/scoring.py) knows final duration, fills, last size and cancellation status. Even [earlier peer cancellations](../ghostprint/review.py) may only be identifiable as terminal after ruling out a later replacement. Delay forward-looking counts until their window closes. Keep provisional alerts separate from final ranks.

**Test for future leakage.** Replay identical messages through sequence N, then vary every later message. All alerts, evidence and displayed ranks through N must stay identical. Inject sequence gaps, duplicates and restarts. Pause on gaps and resume from verified state without duplicate alerts. Measure time to first alert, alert volume per hour, false alerts and episode coverage at a fixed review budget before considering a read-only shadow feed.

## 5. Prepare an on-premises pilot

Replace the [single-user server](../ghostprint/server.py) before network deployment. Python explicitly [discourages production use of http.server](https://docs.python.org/3/library/http.server.html). Start with one authenticated service, role-scoped dataset access, an approved model registry and a durable case store. Record reviewer, timestamp, version, source references and changes as append-only events. Undo should create a correction. Keep training truth outside operational deployments.

Agree on expected concurrent reviewers, largest session, response-time targets and retention with the pilot owner. Rehearse simultaneous edits, interrupted imports, model rollback and backup restoration. Verify access boundaries and recover a case from its recorded inputs before admitting sensitive data. Treat review decisions as analyst judgments until independently adjudicated.
