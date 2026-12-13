# Frozen HKEX 388 evaluation

**The rank ensemble raised mean daily AP from 0.328827 to 0.523082, winning on all 16 sessions.** Its 320 reviews found 37 more labelled spoofs (+20.4%) and reached 12 more distinct episodes. The gain in AP was 0.194255, or 59.1% relative. These are 16 simulations of one instrument on one calibration date, 20 January 2026. They cannot establish performance on private files.

| Measure | Lifecycle | Mean rank | Ensemble wins / ties / losses |
|---|---:|---:|---:|
| Mean daily AP | 0.328827 | 0.523082 | 16 / 0 / 0 |
| Spoofs in first 20 | 181 / 320 | 218 / 320 | 13 / 2 / 1 |
| Precision at 20 | 56.56% | 68.13% | 13 / 2 / 1 |
| Recall at 20 | 21.34% | 25.71% | 13 / 2 / 1 |
| False alerts | 139 | 102 | 13 / 2 / 1 |
| Distinct episodes reached | 58 / 168 | 70 / 168 | 8 / 5 / 3 |

A higher AP did not always improve the review queue. In `39eb77b76e8a` the lifecycle model found 20 spoofs in 20 reviews. The ensemble found 13 and reached one fewer episode. Lower false alerts count as wins. Each episode counts once per file if a selected order in it has label one. The denominator includes episodes containing positives.

## Results by session

Pairs in the final three columns show lifecycle / ensemble. The 16 files contained 839,880 distinct placed orders and 848 positives.

| File ID | Orders | Positives | Episodes | Lifecycle AP | Mean-rank AP | Hits at 20 | False alerts | Episodes reached |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0ce48f4ece77 | 52525 | 53 | 11 | 0.371555 | 0.707053 | 13 / 18 | 7 / 2 | 5 / 5 |
| 155c4cbbbaf2 | 52309 | 53 | 10 | 0.191606 | 0.468335 | 11 / 14 | 9 / 6 | 2 / 5 |
| 28cedf85cca6 | 51610 | 53 | 10 | 0.278749 | 0.574814 | 13 / 15 | 7 / 5 | 3 / 5 |
| 39eb77b76e8a | 52666 | 53 | 10 | 0.409788 | 0.502719 | 20 / 13 | 0 / 7 | 4 / 3 |
| 49ed358c77cf | 52497 | 53 | 10 | 0.311702 | 0.401991 | 10 / 11 | 10 / 9 | 3 / 4 |
| 608567674cc0 | 52738 | 53 | 11 | 0.285484 | 0.413358 | 12 / 14 | 8 / 6 | 4 / 4 |
| 7f9a8f3c0663 | 52637 | 53 | 11 | 0.361405 | 0.488260 | 11 / 11 | 9 / 9 | 5 / 5 |
| a93d8612ba45 | 52658 | 53 | 11 | 0.352274 | 0.510241 | 9 / 10 | 11 / 10 | 3 / 4 |
| adfceca25389 | 52427 | 53 | 10 | 0.314916 | 0.466632 | 9 / 10 | 11 / 10 | 4 / 4 |
| b6c50571389e | 52528 | 53 | 11 | 0.426114 | 0.537576 | 12 / 16 | 8 / 4 | 4 / 4 |
| baf2e9dbd27d | 52083 | 53 | 10 | 0.368687 | 0.644937 | 13 / 18 | 7 / 2 | 4 / 5 |
| d274cdd9e41b | 52238 | 53 | 10 | 0.286430 | 0.453138 | 9 / 11 | 11 / 9 | 5 / 3 |
| ef9697580d0b | 53106 | 53 | 11 | 0.587299 | 0.745547 | 17 / 17 | 3 / 3 | 5 / 4 |
| fc24400c3a72 | 52475 | 53 | 11 | 0.215264 | 0.515112 | 6 / 15 | 14 / 5 | 2 / 6 |
| fee91cc3c681 | 52697 | 53 | 11 | 0.232932 | 0.496455 | 9 / 15 | 11 / 5 | 3 / 4 |
| ffb25fd96784 | 52686 | 53 | 10 | 0.267033 | 0.443150 | 7 / 10 | 13 / 10 | 2 / 5 |

## Protocol

Both configurations were fixed before the [single reserve run](../research/reserve_study.py). Both used all four development groups, 700, 939, GSK and LLOY. The lifecycle comparison fitted the first file by lexical ID from each group, four files total. The deployed model used three groups and remained unchanged.

The five [timing and shape](sequence-study.md) members each took a different consecutive triple of files from every group, 12 per fit. Within each fit, every file received equal training weight. Each order received the average of its five within-session ranks, using midranks for ties. AP groups equal scores. The queue breaks ties by first placement sequence. Reserve labels entered evaluation only after all predictions were fixed. No tuning followed.

The recorded command was `uv run --offline --locked python research/reserve_study.py` with the complete reserve under `data/reserve/features`, the readiness marker and matching training metadata. It took 12.75 seconds locally. The run wrote no predictions or weights. HKEX 388 is now an evaluated holdout. Further choices informed by these results would need independent validation.
