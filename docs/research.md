# Spoof detection research plan

**Algosoup · Simudyne track · 13 December 2026**<br>
[Product requirements](../PRD.md) · [Competition contract](https://f-hackathon-website-f-hackathon.apps.pulse.gcp.simudyne.com/hackathon)

## Decision

Start with one shallow histogram gradient-boosted classifier. Learn from individual order histories and the book at placement. Challenge it with other orders’ withdrawals, then with nearby executions. Each extra feature family has to improve ranking on complete unseen days. This is a hypothesis for a two-hour build. No published paper establishes a winner on the Pulse files.

**Update after the [pilot](data-audit.md).** Peer withdrawals improved mean AP but failed the review-budget safeguard. Before testing trades, try local depth percentiles, assess placement-count dependence and repeat across the other seeds of each development instrument. Keep HKEX 388 outside model selection.

The scarce resource is independent variation. Millions of orders share a small set of calibrated markets, and several positives can come from one episode. A random order split would reward recognising the same event on both sides of the split. A market-wide burst of legitimate repricing can resemble coordinated withdrawal. The model must also handle a single order far from the best price that rests for a long time.

## What survived the challenge round

| Proposal | Strongest objection | Resolution and test |
|---|---|---|
| Rank large, quickly cancelled orders | Simudyne includes decoys, variable depths, sizes, delays and withdrawal styles. | Retain this as a transparent comparator. Show its highest-ranked mistakes. No eligibility threshold. |
| Learn a trader’s repeated cycles | The files have no participant ID. The same order ID identifies an order, including its replacements. | Use anonymous nearby events. Ban owner, profit and intent claims. Never group by an inferred person. |
| Count layers that disappear after a trade | A busy tape produces many coincident trades. Broad repricing removes both sides. A same-ID replacement can look like a withdrawal. | Start with separate bid and ask terminal cancellation counts, excluding the focal order. Preserve both channels. Add trade timing as a separate experiment. |
| Require a linked opposite-side execution | The beneficiary may be passive or aggressive, and a market order may never rest. No ownership link exists. | Keep both trade directions and explicit absence indicators. Exclude the focal order’s own executions from contextual prints. |
| Give every order in a cluster the same score | A genuine beneficiary can share the spoof episode. Smoothing could promote that negative. | Score each order independently with contextual inputs. Show related activity in the evidence pane only. Count ranked genuine legs in evaluation. |
| Use the most unusual event as the most suspicious one | An unusual genuine order and an ordinary-looking spoof both break this assumption. | Prefer learned discrimination. Keep a matched benign case in the demo as a challenge to the model. |

## Method choices and evidence

| Family | What it contributes | Decision for this build |
|---|---|---|
| Rules, robust percentiles, logistic regression | Interpretable controls for size, duration and cancellation. A linear score needs explicit interactions. | Keep a rule comparator. Use a regularised linear model only as a fallback if tree training fails. |
| Histogram trees on order features | Cheap nonlinear interactions between distance, size, exposure, fills and withdrawal. Do & Putniņš [5](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=4525036) report complementary evidence from imbalance, activity, cancellations and cycles in prosecuted cases. | Primary. Binary log loss gives a continuous score. Select by daily average precision. Do not interpret the score as a probability of wrongdoing. |
| Event windows, motifs and order graphs | Capture related orders across several levels. Expensive all-pairs links invite false attribution. | Start with prefix sums. Investigate distinct price levels and overlapping live spells only if baseline errors justify it. |
| Hawkes processes, point-process intensity and price-impact models | Fabre & Challet [2](https://arxiv.org/abs/2504.15908) model posting distance and size on crypto books to estimate potential manipulation gain. This differs from the competition label. | Borrow distance in ticks and multiple event scales. Leave intensity fitting and hypothetical profit out. |
| Execution risk and queue survival | Cartea et al. [6](https://www.oxford-man.ox.ac.uk/wp-content/uploads/2020/05/Spoofing-and-Price-Manipulation-in-Order-Driven-Markets.pdf) model the possibility of unwanted fills. | Keep partial fills, movement towards the touch and size at withdrawal. Defer a full survival model. |
| Isolation Forest, reconstruction error and deep sequences | Poutré et al. [4](https://marketsurveillance.esg.uqam.ca/wp-content/uploads/sites/161/Deep-Unsupervised-Anomaly-Detection-in-High-Frequency-Markets.pdf) study unusual subsequences. A window score does not identify which individual order is deceptive. | Defer. The training set has order labels and the final runner is offline CPU. |
| Pairwise ranking, ensembles, hard-negative mining | Could refine the top of the queue. Pair construction at day scale and extra model passes cost time. | Only after a stable baseline. If sampling, select hard negatives using training-fold predictions only. Preserve the complete evaluation population. |

These papers motivate candidate measurements. None validates a numeric cutoff or out-of-sample score here. No external observations enter the learner.

## Feature contract

Use increasing exchange sequence within each file, including ties in local time. A resting spell starts at PLACE and ends on full fill, cancellation or file end. A new PLACE with the same ID opens another spell in the same scored lifecycle. Keep an end-of-file censor flag. Treat TRADE size as executed shares, AMEND size as the new remainder and CANCEL size as removed shares. Never count AMEND size as executed volume.

**A · Order and book.** Take the snapshot immediately before first placement from the previous message. Row zero has no pre-book. With side sign s of +1 for bid and −1 for ask, distance in ticks is s × (best price on that side before placement − order price) / tick size. Positive means behind the touch. Retain negative improvements. Convert shares to lots. Record relative size against visible same-side depth, spread in ticks, signed changes in bid/ask imbalance, elapsed milliseconds and sequence steps, number of placements, price moves, size reductions, resting fills, quantities cancelled and final state. For a final-spell fill fraction use resting executions in that spell divided by its opening size. Keep replacement withdrawals separate. For a missing, crossed or zero-depth reference flag the condition instead of fabricating an extreme ratio.

**B · Peer withdrawals.** Mark at most one terminal CANCEL per order, excluding followed-by-replacement cancellations. At a focal terminal sequence c, count and sum other terminal cancellations on each side in [c−w,c) and (c,c+w] for w of 8 and 64 exchange messages. Clamp at file edges, keep actual exposure, convert quantities to lots and retain pre-cancel depth. Prefix sums per side support constant-time window queries after a linear pass. The center is excluded. Preserve the four directions separately so a two-sided burst stays visible. If there is no terminal cancellation, mark these values unavailable. Future context is permitted for end-of-day analysis and must be labelled as such in replay.

**C · Trade context.** For the final spell, look up the most recent independent trade before withdrawal by resting side using sorted sequence arrays. Compare counts and lags to an equal-length preceding window, capped at 64 messages. Flag truncation and missing prints. Skip trades where either ID is the focal order. One aggressor sweeping several levels can generate multiple prints. Distinguish print counts from distinct aggressors. A bid-side TRADE means a resting buyer and an aggressive seller. No field tells us that either belongs to the order under review.

**Challenge experiment.** Find similar orders by side, depth band, log lots and log duration in the same day. Compare the change in same-side peer removals around the focal withdrawal against both the opposite side and these neighbours. A single net statistic can hide simultaneous repricing. First expose the components to the tree, then test the contrast separately. If there are too few matches show the shortage. Labels can select a teaching example only after scoring.

## Evaluation protocol

1. Before fitting, enumerate (exchange, symbol, date) groups. Hold all seeds for one group together. Prefer rotating group holdouts, with a final group untouched when there are enough groups. If time permits only one split, record the exact held-out groups and describe the result as provisional. Do not fit thresholds, preprocessing or early stopping on the final group.
2. Start with a rules score for terminal cancellations using within-day size percentile times one minus duration percentile. Assign zero to the rest. Compare A, A+B, then A+B+C on identical complete validation files. Never drop zeros, use perfect negative filtering or require a true episode to generate features.
3. Compute non-interpolated average precision (AP) per file using score thresholds, handling equal scores as one threshold. Average files with equal weight. Record per-file predictions, mean, worst calibration-group mean, paired changes and number of groups improved. Never pool orders across files to select a model. A constant score yields each day’s prevalence.
4. At the first 20 unique orders per day report precision, recall, false alerts, number of label-zero episode members and distinct positive episodes covered. Use a stable tie-break for display only. Slice by venue, singleton versus multiple spoof orders, depth, size, duration, partial fills and replacement activity. A null episode ID cannot identify a decoy.
5. Retain a feature family if it improves mean AP and wins on a majority of development groups without lowering average precision at 20. If there is only one development group, prefer the simpler model when results conflict. Record runtime and peak memory alongside accuracy. Freeze before the final holdout. Any final retrain on all released labels gets a distinct model ID.
6. Save the split manifest, feature version, seed, package versions, CPU timing, weights checksum and metrics with the run. Public feedback is a smoke test. An attractive public score cannot override a failed offline replay.

## Product precedent

[LSEG Trade Surveillance](https://www.lseg.com/en/media-centre/press-releases/2026/lseg-launches-trade-surveillance) places activity in broader market context. Here that context is restricted to the supplied simulation. [Nasdaq SMARTS](https://www.nasdaq.com/products/fintech/surveillance/market-surveillance) already provides prioritisation, evidence cards and order-book replay. The proposed demo asks a more specific question. Can an analyst distinguish a high-ranked order from a similar genuine one, see conflicting evidence and check the answer against withheld simulation truth? No comparative accuracy claim follows from vendor materials.
