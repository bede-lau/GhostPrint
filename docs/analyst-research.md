🌐 last30days · trade surveillance analyst alert triage and spoofing inve... · Nov 13 to Dec 13, 2026 · v4.10.0

What I learned:

**A minute is a target for triage** - The useful outcome is a first decision another person can check. A [London Level 1 surveillance role advertised on 7 December](https://accountancy.jobserve.com/gb/en/search-jobs-in-London%2C-London%2C-United-Kingdom/TRADE-SURVEILLANCE-ANALYST-A806DB51E3CBCE0DB3/) asks analysts to document why they closed an alert, escalate suspicious cases to a second reviewer and respond to quality checks. The advert appeared in the search index but its page could not be reopened. An older [Société Générale role description from September](https://careers.societegenerale.com/en/job-offers/trainee-trade-surveillance-26000KQ4-en) independently describes preliminary investigation, escalation and detailed record keeping. Neither sets a one-minute deadline.

**The analyst needs to reconstruct a sequence** - In a [9 December account](https://www.eventus.com/cat-article/building-beyond-the-alert-the-next-era-of-trade-surveillance-investigations/), surveillance vendor Eventus describes moving from a broad market view to specific orders, price levels and executions. Its product leads say related activity may span months. This is vendor evidence about the workflow. Ghostprint can support a narrower question with its [single-session data](full-brief.md) - did nearby orders also withdraw, and which executions actually involved the selected order?

**Uncertainty needs a next step** - As historical context, the [SEC’s 2024 TD Securities order, paragraphs 8 to 15](https://www.sec.gov/files/litigation/admin/2024/33-11314.pdf#page=3), documents a spoofing alert that needed further review and a later reconstruction of repeated executions and cancellations. In Ghostprint, a deferred alert should stay visible with the unresolved question. A reviewer cannot establish common ownership from neighbouring messages in this dataset.

**Evidence limits** - The November 13 to December 13 search yielded no relevant firsthand analyst accounts among the returned Reddit and Hacker News discussions. Some Reddit searches failed. The counts below describe the material retrieved. The workflow hypotheses come from the linked web sources. No analyst interviews or timed trials have been conducted here. The 20-order budget and one-minute target are [project choices](full-brief.md).

KEY PATTERNS from the research:

1. **Measure what the first 20 buy.** Compare identical held-out sessions on true hits, false alerts and distinct spoof episodes at 20. Keep full-ranking average precision alongside those measures. In [the GSK comparison](backend.md#comparing-three-and-48-training-files), a higher average precision coincided with 34 fewer true hits across 320 slots. Test the same tradeoff on other instrument-days.
2. **Make claims inspectable.** Link each observation to an exchange sequence and the snapshots on either side. For [GSK order #03](demo.md), show the reprice, zero resting fills and the three other asks and four bids withdrawn nearby. Let the reviewer open those seven events and distinguish the two unrelated trades. Display missing evidence explicitly.
3. **Make the decision reproducible.** Capture the order ID, model version, supporting event, contrary observation, disposition and open question in a short review record. Keep the analyst’s interpretation editable. Preserve deferred items for follow-up and keep decisions separate from model labels.
4. **Test the complete task.** Give each analyst three unfamiliar cases, including a false alert. Time from opening the alert to recording a supported decision. Count a sub-minute review only when a second reviewer can locate the events and explain the rationale. Record incomplete cases, incorrect fill attribution and unsupported ownership claims separately.

Optional source omitted: X/Twitter was not enabled; research continued with the available sources.

```text
---
✅ All agents reported back!
├─ 🟠 Reddit: 6 threads │ 372 upvotes │ 89 comments
├─ 🟡 HN: 6 stories │ 115 points │ 34 comments
├─ 🗣️ Top voices: r/quant
└─ 🕒 Recent evidence is thin: only 5 of 12 dated items are from the last 7 days.
---
```

---

Two questions for the next analyst session

- Which missing fact would change your decision on order #03?
- If a colleague deferred this alert, what would you need to resume the investigation without starting over?
