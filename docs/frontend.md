# Ghostprint browser

The server serves native ES modules from [web](../web/). No package install, build step, third-party font or network service is required. The shell and stylesheet carry over the supplied desktop and mobile mockups. The working screens add session selection, export, a note, undo, fill details and snapshot controls. Validation offers one server-selected pair per eligible session.

## Contracts and change boundaries

| Component | Stable contract and extension mechanism | Check |
|---|---|---|
| [app.js](../web/app.js) | Composes a read-only HTTP client and the two screens. New sessions, file IDs and model versions arrive through the catalog. Request counters discard stale responses. The server owns score order and CSV output. | Chromium review and reveal with fixture responses, exact-ID lookup and session switching |
| [model.js](../web/model.js) | Maps the closed exchange event vocabulary to resting size. Unrecognised events invalidate subtraction. Missing depth stays unknown. Additional order fields have no effect. | Generated histories, peer counts, two-sided ladders and queue traversal |
| Decisions in app.js | Browser storage owns a JSON tuple key of model, file and opaque order ID. Each click saves the action and note as a single value. Undo restores up to 50 prior decisions for the active session. A failed write leaves progress unchanged. | Generated keys, review, undo and refresh |
| [charts.js](../web/charts.js) | SVG receives the same snapshot as the table. A projection only subtracts a known visible remainder. Validation compares both histories on shared axes. No labels are requested before a choice. | Desktop and mobile browser checks, snapshot conservation |

Keep these direct functions while there is one data source and one browser user. Multi-user storage would need a separate write contract with conflict handling. Clearing site data removes decisions. Undo history expires on refresh or session change. A note is saved only when an action is chosen. Training labels and rankings never depend on reviewer actions.

Run `node --test web/model.test.mjs` with Node 22.7+ for reproducible generated cases. Open the review page, use `/` to focus exact-ID search and Enter to submit. A selected result outside the current budget appears above the queue at its original rank. Click a history row to see its post-event snapshot, then Before to inspect the preceding message. The history explicitly marks any omitted middle span.
