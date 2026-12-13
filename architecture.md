# Ghostprint architecture

The [decisions](decisions.md) and [design contracts](design.md) use `$software-design-patterns`. One analyst operates on local simulation files. No credentials are needed for scoring or review.

```
training files + labels → train → trusted lifecycle weights
session metadata + L3/L2 → features → score_day → ranked orders → predict → CSV
                                      ↓
                      review evidence + snapshots → local HTTP → web interface → browser decisions
held-out labels ────────────────────→ validation pair and reveal
```

## Component review matrix

| Component and contract | Change boundary | Verification target |
|---|---|---|
| Training and scoring in ghostprint/scoring.py, train.py | Estimator strategy behind a fixed feature order. Identifiers stay outside the model. | Substitute estimator, reproducible weights, one finite rank per placed ID |
| predict.py and shared CSV writer | Direct implementation of the fixed three-column format | Full input coverage, ID preservation, output parity |
| review.py | Adapter from message rows to order evidence. Same vocabulary for every venue. | Prior snapshot, missing levels, lot conversion and adjacent trades |
| server.py | HTTP facade over a session catalog, one active file and read-only routes | Unknown keys, no truth in ordinary payloads, bounded cache |
| web | Separate UI state, storage, charts and view composition | Decision isolation, replay, keyboard navigation, blind comparison |
| [Demo benchmark](research/demo_benchmark.py) | Read-only consumer of the ranked table. A fixed GSK cohort and budget keep the comparison reproducible. New experiments can consume the same table without changing the scorer or UI. | Passed on all 16 sessions. [Rule and model results](docs/demo.md#what-did-20-reviews-buy) |

The target is one local analyst and sequential scoring of 25 test days. A complete training split is unnecessary for inference. Data stays in ignored folders. The main bottlenecks are session reads and feature extraction. Reload after replacing weights or inputs. CPU deadline remains unspecified.

## Observed checks

The five application components passed the local checks in [verification](docs/verification.md). The scorer accepted a constant estimator and rejected nonfinite scores without changing ranking or validation code. Direct CSV, evidence and static-file interfaces remained unchanged across both venues and 90 local inputs. The UI rendered new sessions without edits. The two sets of 16 GSK evaluation runs use one underlying market calibration. See [model comparison](docs/backend.md) for that limitation. No multi-user or live-trading capacity is claimed.

## Sites snapshot

[The exporter](tools/export_site.py) consumes the same catalog and scored sessions as the local server. The separate Sites checkout contains its own browser adapter in `sites/ghostprint/dist/archive.js`. It loads the top ranks and book snapshots first. CSV export only needs the ordered IDs and scores. An exact lookup also reads the selected session's compressed event columns and depth changes. This preserves search beyond rank 50 without remote Python, an API credential or a connection to the analyst's computer. Notes live in browser storage on the current origin. The hosted app cannot ingest a new folder or observe a live feed.

## Investigation review matrix

The investigation runs on the completed ranking and exchange tape. The browser consumes the resulting case, applies a decision policy and supports question routing, linked inspection, replay and local report export. The deployed snapshot is public. Its inputs are the previously published simulation sessions. No assistant question, analyst note or disposition is uploaded by this workflow.

| Component | Contract and expected variation | Extension and protected paths | Evidence and verdict |
|---|---|---|---|
| Lot conversion and model | Physical units vary by file | Metadata controls conversion. Prediction schema and estimator interface remain fixed | Hypothesis including 850-share lots, fractional checks and public CSV digest passed |
| Investigation and review | One case per placed ID for any supported model/session | Injected estimator handles probes. Direct bounded search is one fixed policy. Scoring and validation never read case data | Alternate estimator, generated histories, 90-session bounded case check and GSK fixture passed |
| Transport and export | get and exportCSV for local HTTP and published files | Composition through transport.js. Asset allowlist, archive decoding and static probes stay outside the UI | 65 complete overviews and 294 lookups matched. CSV unchanged. Passed |
| Findings and replay | Ordered history and bounded linked records, unknown or omitted events allowed | Shared facts and sorted projection for any number of returned candidates. Existing book arithmetic stays independent | Generated interleavings, truncated histories, desktop and mobile checks passed |
| Assistant and recommendation | Case, supported question, answer and optional links | Ordered question handlers accept additional topics. One direct advisory policy shared with reports, independent of dispositions | Injected handler, generated decision cases and day-wide comparison tests passed |
| Review controls and reports | Local selection history, notes and plain-text case download | Direct browser state, one report format. No changes to decision keys or CSV format | Browser linked inspection, return, download and generated report isolation checks passed |

This is a completed-session tool for one reviewer per browser. The local server locks a single active session. The static adapter reads one tape for exact lookups. It keeps the most recently requested ranking in memory. No multi-user transaction or performance guarantee is implied.
