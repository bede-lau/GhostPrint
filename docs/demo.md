# Ghostprint · Hackathon demo

**Problem** — How can exchange surveillance analysts spot orders that fake supply or demand when thousands of genuine orders also disappear?

**Value** — Ghostprint gives the analyst a ranked shortlist and the evidence to defend or reconsider each escalation.

## One-minute script

Open [Review queue](http://127.0.0.1:8794/#review) with the [local training files](../README.md#run-locally). Select **GSK · LSE · 14 Apr 2026 · 03d77ff58159**, **Top 20 orders**, **#03**, **Placed**. The bold lines are stage directions. Read the quotes aloud.

**0–18 seconds · Point to the order count and the review budget.**

> You’re an exchange surveillance analyst. After the close, you scan the order book for signs of spoofing. In this simulation, nearly 99,000 genuine orders were cancelled. Only one order in a thousand was a spoof. Which 20 do you check?

**18–32 seconds · Show #03. Select Subtract order, then Repriced and Cancelled.**

> Ghostprint ranks every order. Number three accounted for nearly ten percent of the sell volume at its price. It moved closer to buyers, then vanished without a fill.

**32–41 seconds · Point to Counterevidence. Select Defer.**

> Three other asks and four bids disappeared too. I’ll defer and check for a wider market pullback.

**41–49 seconds · Open Validation. Pause for a choice, then select A or B.**

> Which bid was the spoof? B. The scores tied.

**49–60 seconds · Point to the genuine order, then close with the benchmark.**

> Across 16 simulations of this day, Ghostprint surfaced 207 spoofs in 320 review slots. Prioritising large, quickly cancelled orders found none.

## What did 20 reviews buy?

We used the same 20 slots per session for both rankings. Each slot represents one distinct order. The simulation labels tell us whether it was a spoof. No human reviewers were timed.

| Across 16 GSK simulations | Simple rule | Ghostprint |
|---|---:|---:|
| Spoofs in 320 slots | 0 | **207** |
| Genuine orders in those slots | 320 | 113 |
| Spoofs per queue of 20 | 0 | 9–17, averaging 12.94 |
| Precision at 20 | 0% | 64.69% |
| Share of all 1,888 spoofs found | 0% | 10.96% |
| Mean average precision across complete rankings | 0.001630 | 0.211945 |

**What improved?** At the same review budget, 207 slots that the rule spent on genuine orders went to labelled spoofs. The top 20 still missed 1,681 spoofs. This measures prioritisation. We have no measured time savings or live-market results.

**Where do the numbers come from?** Simudyne Pulse generated 16 versions of the same GSK instrument-day, 14 April 2026. The packaged model `A-3d1a7d43da` was fitted without GSK. These development simulations contain 1,890,712 placed orders and 1,888 spoofs, about one in a thousand. The rule ranks terminal cancellations by initial size percentile multiplied by one minus duration percentile. Other orders score zero. Both rankings break ties by first placement. The rule is a project benchmark, not a claim about an exchange’s existing system.

**Reproduce the comparison** from the repository root with the 16 local GSK files, metadata and labels. The [benchmark](../research/demo_benchmark.py) prints per-session counts before the totals.

```sh
uv run --offline --locked python research/demo_benchmark.py
```

## Presenter notes

- **Why start here?** The analyst can read placements, trades and cancellations in the exchange messages. The hard part is deciding what to inspect first and whether the surrounding activity weakens the case. A spoof can make supply or demand look stronger than it is. A cancellation alone cannot establish intent.
- **Why this order?** In the [demo session](review-desktop.png), 98,967 genuine orders ended in cancellation. The queue surfaced 13 of 118 spoofs in 20 slots, with seven false alerts across the queue. Those are the single-session numbers on screen. The closing comparison covers all 16 simulations.
- **How much did it matter?** At placement, order `9d6c8425715d6e72` contributed 412 of 4,169 lots at 2,177. Subtracting it leaves 3,757 lots at that price. This holds the rest of the snapshot fixed. We cannot infer how anyone would have reacted.
- **What changed the decision?** The order repriced to 2,175 and was cancelled after 616.493 ms. The two nearby trades belonged to other orders. Three other asks and four bids withdrew within eight messages either side of cancellation. A sample note is “Both sides withdrew. Check wider activity.” **Defer** saves it locally and advances the queue. **Undo** restores the previous decision.
- **Why keep an analyst involved?** The [blind comparison](validation-desktop.png) uses two different orders, #05 and #06. Both bids scored 0.8866 on screen. A was genuine and B was a spoof. Pause for a choice before revealing the answer. A rank can guide investigation. It cannot establish intent.
- **Why this model?** The [48-file challenger](backend.md#comparing-three-and-48-training-files) improved mean average precision to 0.241137 but found 34 fewer spoofs in the same 320 slots. The demo prioritises the first 20. The competition scores the full ranking.
- **If asked about scale**, return to the queue and select **Export CSV** for all 117,461 orders. The separate [public rehearsal](backend.md#public-batch-rehearsal) produced 1,938,047 scores across 25 unlabelled sessions. That checks coverage only.
