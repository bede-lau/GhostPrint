# Ghostprint

[Open the public demo](https://ghostprint.bedelau59.chatgpt.site/) · [Demo guide](docs/demo.md) · [Model experiments](docs/next-steps.md)

**Problem** — Exchange surveillance analysts have to spot misleading orders among thousands of genuine cancellations and decide which ones deserve investigation.

**Solution** — Ghostprint ranks every placed order and replays the evidence for and against each alert so analysts can explain which cases they escalate.

**Measured impact** — Across 16 simulations of one GSK trading day, Ghostprint surfaced **207 labelled spoofs in 320 review slots**. A rule that prioritised large, short-lived cancellations surfaced **zero** in the same number of slots. [Read the demo script and benchmark](docs/demo.md).

## Run locally

With Python 3.12 and uv, install dependencies once. The browser uses native modules.

```sh
uv sync --locked
uv run --offline ghostprint --input data/train
```

Open [Ghostprint](http://127.0.0.1:8794). Use `--port 8795` to run another instance with `--input data/public_test`. Both folders are already in the original workspace. For a fresh checkout, supply the corresponding unzipped [Simudyne files](https://f-hackathon-website-f-hackathon.apps.pulse.gcp.simudyne.com/hackathon). Inputs are local and excluded from the source archive. A manifest and at least one feature file are sufficient for review. Only labelled GSK sessions offer the validation exercise. The trained estimator is bundled. No API key is needed at runtime.

## Demo in a minute

Open the [presenter script](docs/demo.md) beside **GSK · 14 April 2026 · 03d77ff58159**. Start on order **#03**.

> Imagine you’re the exchange surveillance analyst after the close. You know how to read the order book. But in this simulation, 98,967 genuine orders ended in cancellation. Only 118 of 117,461 orders were spoofs. With time to check 20, where do you start?

Follow one alert from the **Review queue** through replay and counterevidence to a decision. Then open **Validation** to show two equally scored orders with opposite labels. The [benchmark](docs/demo.md#what-did-20-reviews-buy) explains how often the shortlist was right and what it missed.

Decisions stay in this browser. **Escalate** records a decision locally and sends nothing. **Export CSV** includes every placed order with the same ranking as the queue. Ties go to the earlier placement.

## Score an entire split

```sh
uv run --offline predict --input data/public_test --output data/predictions.csv
```

The CLI requires all feature files listed in that split. The local public split is complete. The training folder has 65 of 80 features for development, including every seed of 700, 939, LLOY and GSK. Fifteen HKEX 388 files remain outside the development set. Preserve IDs as strings. This command never submits results.

## Verify

```sh
uv run --offline --locked pytest -q
node --test web/*.test.mjs
uv build --offline --wheel
```

Node 22.7+ is needed only for the frontend tests. Some integration cases skip if their local datasets are absent. Read the [verification record](docs/verification.md), [backend experiments](docs/backend.md), [browser design](docs/frontend.md), [architecture](architecture.md), [contracts](design.md) and [decisions](decisions.md). The packaged three-file model prioritises review yield. The 48-file candidate has higher mean AP on the GSK development sessions. These results do not establish private-test performance.

## Rebuild the static demo

The browser interface lives in `web/`. The local app reads sessions through Python. The hosted demo uses the two modules in `tools/site-client/` to read a precomputed snapshot. From a fresh checkout, install the locked dependencies and place the authorised simulation files under `data/train`. Then run the following commands from the repository root.

```sh
mkdir -p sites/ghostprint/dist
cp web/*.html web/*.js web/*.css web/*.svg web/*.png web/*.json sites/ghostprint/dist/
cp tools/site-client/*.js sites/ghostprint/dist/
uv run --offline python tools/export_site.py
python3 -m http.server 8864 --bind 127.0.0.1 --directory sites/ghostprint/dist
```

Open [the static preview](http://127.0.0.1:8864/). The export includes simulated order histories and validation answers. Keep generated sessions and credentials out of Git. To compare the export against a local server running on the same input files, run `node tools/verify_site.mjs 8794`.
