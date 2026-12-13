# Ghostprint verification · 13 December 2026

One orchestrator integrated two GPT-6.3 Astra workstreams, backend and frontend. The independent integration pass exercised the application against local Pulse files. The compact PRD and Ghostprint mockups were the design baseline.

| Check | Observed result |
|---|---|
| Locked dependency sync and offline wheel | Passed. An extracted wheel imported from a temporary directory served the HTML, JavaScript and GSK evidence using the bundled weights. |
| Python | 17 passed including Hypothesis histories, ID round trips, provider substitution, invalid model outputs, peer windows and label-order invariance. |
| Browser model | Five seeded property suites, 500 generated cases each. Queue progression, key isolation, conservation of depth, lifecycle transitions and evidence counts passed. |
| Review and validation | Chromium at 1440 and 390 px. Top 20 and 50, 412-lot ask, pre/post snapshots, subtract to 3,757 lots, 20 depth rows, decision, note, reload, undo, blind choice, reveal and hide passed. No page exceptions or horizontal overflow on these journeys. |
| Search and session transitions | Unavailable ID produced a recoverable message. Lookup of 3a485640eb34bf66 outside the queue worked. LLOY switch isolated decisions, hid validation and downloaded 49,678 data rows. |
| Day coverage | 65 training and 25 public sessions each returned 50 orders and valid JSON. All 16 GSK files had matched pairs. No public pair. No episode or label fields in ordinary responses. One top-50 history required explicit truncation. |
| Resource observation | Local single-process overview generation including JSON averaged 79 ms for training and 70 ms for public files. Maximum observed 171 ms, maximum encoded payload 616 KB. Excludes network and browser paint. |
| Submission contract | Two runs produced the same CSV bytes. All 1,938,047 distinct public placements matched keys and scores. See [measurements](backend.md). |

Screenshots from the integrated browser pass are available for [review](review-desktop.png), [validation](validation-desktop.png), [mobile review](review-mobile.png) and [mobile validation](validation-mobile.png). The screenshots show the actual initial GSK queue and a revealed validation answer.

The stack is local and single-user. No analyst timing study, remote deployment, private evaluation or leaderboard upload occurred. The 60-second review goal awaits a human walkthrough. Model signals support prioritisation only.

## Subsequent Sites export and research checks

The 65-session snapshot uses model `A-3d1a7d43da`. Compared all 65 overviews and sampled 195 exact-order lookups against the Python implementation, allowing for tick reconstruction to eight decimals. Tested the static export in Chromium at 1440 and 390 px, including review, replay, reload, undo, blind reveal, exact lookup and an LLOY CSV with 49,678 data rows. All 218 ZIP entries excluding directories matched the static tree. A fresh temporary build reproduced all 65 decoded datasets and left the client files intact. The missing-client guard rejected a blank directory. Re-ran 17 Python tests and five browser model suites successfully.

The [moderator sheet](analyst-trial.html) passed the timer, recording, JSON export and event checks for all three orders on both screen sizes. These were automated checks. The proposed 60-second task still needs human trials. HKEX 388 has now been evaluated once in the [frozen comparison](reserve-study.md). Earlier references to it being reserved describe the period before model selection.

## Public release

[Ghostprint](https://ghostprint.bedelau59.chatgpt.site) was published on Sites from commit `8dfe6b35107ab3d9e7fd94bdce439674e8bd1105`. Its tree matched the tested export. Confirmed public access in Sites and in a fresh signed-out Chromium session. HTTP 200, 65 selectable sessions, 20 initial alerts and a successful exact-ID lookup. The demo uses the lifecycle model. [Sequence research and the two public rehearsals](next-steps.md) remain separate.

## Investigation release

Locked dependency sync and offline wheel build succeeded. Twenty Python tests and thirteen JavaScript tests passed, including generated link selection, model substitution, event interleaving, report isolation, conversation routing and fractional lot checks. The generated 850-share lot example is retained as an explicit regression. The rebuilt public predictions retained SHA-256 `a74430018a438eb8c04cb10f290780802c8c88ae3a2b7500fe9791372ca9ecfe`.

The investigation check covered 4,770 cases across 90 local sessions. The static comparison in tools/verify_site.mjs matched all 65 hosted overviews and 294 exact lookups against the review server at eight decimal places. Browser checks covered a 390-pixel and 1440-pixel layout, the 11-event replay, linked order #79346, navigation back, suggested and typed questions, a case download and blind reveal. The GSK example surfaced #16 and #79346 without labels. Candidate links and suggested actions have no measured precision of their own.

[Public investigation release](https://ghostprint.bedelau59.chatgpt.site) · Sites version 3 published from commit `22f3e150eb39053ded3d17bff558ffc50419a582` via remote build after the local archive upload timed out.
