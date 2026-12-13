# Ghostprint

**Find the spoof. Show what could prove you wrong.**

An exchange analyst has 60 seconds to decide whether a suspicious order deserves investigation.

**[Review](mockups/review.png)** · Rank every placed order in a completed session. Open the top 20, replay book changes, separate confirmed fills from nearby trades and weigh contrary evidence. Escalate, dismiss or defer. A score cannot prove intent.

**[Validate](mockups/validation.png)** · Compare a held-out alert with a similar genuine order. Decide before revealing the labels.

**Win condition** · Maximise mean daily average precision. Track precision, recall and false alerts at 20. Hold out entire instrument-days.

**Delivery** · Offline CPU. One finite score per distinct placed order. Preserve string IDs in `file_id,order_id,score`. Use identical ranks in the queue and export.

[Full requirements](docs/full-brief.md) · [Pilot results](docs/data-audit.md) · [Research](docs/research.md)
