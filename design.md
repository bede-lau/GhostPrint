# Ghostprint contracts

Apply `$software-design-patterns` with the [architecture](architecture.md). The browser requests JSON from the same loopback origin. Model weights, data files and secrets never enter the static asset directory.

| GET | Result |
|---|---|
| /api/sessions | Available local files, model version, counts and default file |
| /api/sessions/{file} | First 50 ranked orders, evidence, books and optional blind pair |
| /api/sessions/{file}/orders/{id} | Exact placed order, original rank and books |
| /api/sessions/{file}/predictions.csv | File’s complete CLI-compatible scores |
| /api/sessions/{file}/reveal | Held-out pair label and daily metrics for validation only |

Histories use exchange sequence, local time, event, price and lots. A trade references the passive order. An incoming order’s fills are tracked separately. Adjacent trades have no ownership implication. Books list ten bids from far to near followed by ten asks from near to far. Missing depth stays unknown. Replacement placements keep one order key. History bounds must visibly disclose truncation.

Prediction uses only feature files and metadata. File IDs and order IDs remain strings. Order by descending finite score then first placement. Average precision groups equal scores. Unknown resources return 404. A missing or invalid input must not produce a partial successful prediction. The UI stores the analyst’s disposition independently of this ranking. New response fields may be additive. Breaking schema changes require coordinated client and producer changes and regression checks.

The review facade selects the first and last 100 messages for a lifecycle longer than 200 and marks the omitted span. It includes pre-event and post-event depth when present. Independent prints cover the eight messages on either side of the final observation. Matching prefers the top 20 and falls back to the top 50. Candidates must be cancelled orders on the same side, differ by no more than two ticks in initial distance, and be within a factor of two in size and duration. Pair order follows the score ranking. The browser asks for truth only after a choice. The endpoint is accessible locally to the same user, so this is a teaching exercise.

Implementation details and regression evidence are in [frontend](docs/frontend.md), [backend](docs/backend.md) and [verification](docs/verification.md).

The [demo benchmark](research/demo_benchmark.py) consumes the packaged ranking and the existing cancellation rule offline. It checks that all 16 GSK files were excluded from fitting, joins binary labels one-to-one after ranking and reports the first 20 hits and full-ranking average precision for each method. It writes no model, labels or decisions. The [presenter notes](docs/demo.md) distinguish these aggregate results from the single session on screen.

## Snapshot contract

Keep the local server and browser client independent of the export format. The Sites adapter supplies the existing session, overview, order and reveal shapes and downloads a CSV in rank order. An ID is encoded as eight bytes and rendered as 16 hex characters. Each session retains full precision scores. Prices are reconstructed on the instrument tick grid. Other ID formats and fractional lots require a different codec. Run the exporter against the intended catalog in a clean staging area with the existing Sites client. Check for obsolete session directories and answer files before publication. The bundled GSK teaching examples contain accessible answers. Do not treat a hidden answer as confidential.

## Investigation contract

Every reviewed order includes an additive investigation object. Its baseline contains the same-side order count, median initial lots, median observed duration in milliseconds, multiple-placement count and unfilled terminal cancellation count. The session also exposes a rank-ordered summary of repeatedly placed orders that ended in cancellation without resting fills. A comparison outside the local window uses the same side and half to twice the focal size, showing up to two examples.

For each case, compare the score with alternative inputs of one placement, same-side median duration, same-side median initial lots and zero ticks from the same-side best. Exclude missing inputs, unchanged scores and unchanged inputs. Return the three largest absolute changes, in probe order for ties. Inputs change independently. The source ranking remains immutable.

For a terminal cancellation without a resting fill, search within 64 messages either side of initial placement, clipped to the tape. Take up to two other same-side unfilled terminal cancellations with multiple placements and initial sizes within a factor of two. Then take up to two opposite orders initially placed during the focal or a matched order's observed span, within the search window, with at least one resting fill anywhere in their histories. Prefer nearest initial sequence then earliest sequence. Each candidate carries at most its first and last ten events. Replay merges visible events in sequence order and discloses omissions. These associations cannot determine ownership, intent or benefit.

The recommendation is advisory. Escalation requires a complete focal history, a comparison, repeated placement, cancellation, no observed fills on either role and both candidate types. A fully filled single placement with complete evidence can suggest dismissal. Other cases defer. Interactive questions are routed locally, with ten visible exchanges per order view. Navigation retains a trail of up to 20 linked inspections. The downloaded text report includes the current note, saved decision, evidence and event sequences. No automatic action or communication follows a suggestion.

Sites loads investigation.bin only on exact lookups beyond cached rows. Its gzip payload holds a little-endian uint32 JSON byte length, UTF-8 metadata (baselines, radius, probe names and order count), then one little-endian float64 column per probe in rank order. NaN indicates no displayed change. Reject mismatched lengths. The overview, probe files and client form one release. The cases-only exporter is for an unchanged tape and ranking and checks the catalog, original overview and validation reveal. Use full export when data or model changes.
