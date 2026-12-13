# Order timing across all four development groups

**Test whether a nearby order also leaves at nearly the same time.** Many orders disappear during a market move. Two orders that both arrive and leave together, a few levels apart, are rarer. This improves the lifecycle baseline on 62 of 64 files with all eligible training seeds. The smaller training folds scored higher overall. The five-model ensemble below improves mean AP and top-20 hits on all four development groups relative to the single-seed lifecycle reference.

## Grouped comparison

Each fold holds out every seed of one symbol and calibration date. The four development symbols are 700, 939, GSK and LLOY. All variants score all 5,348,997 placed keys across 64 files, including 5,360 positives. AP is averaged over files, treating ties as one threshold. Review counts use the first 20 per file, breaking ties by initial placement sequence. Only labels equal to one count. HKEX 388 remains reserved.

| Seeds per other symbol | Feature set | Mean AP | Hits / 1,280 | False alerts with replacements |
|---:|---|---:|---:|---:|
| 3 | Lifecycle | .227366 | 618 | 332 |
| 3 | Lifecycle + timing | .378193 | 706 | 87 |
| 3 | Timing + shape | .391985 | 713 | 106 |
| 3 | Timing + shape, equal session weights | .419438 | 814 | 142 |
| 16 | Lifecycle | .211440 | 521 | 406 |
| 16 | Lifecycle + timing | .337037 | 553 | 132 |
| 16 | Timing + shape | .314998 | 558 | 164 |
| 16 | Timing + shape, equal session weights | .229358 | 347 | 109 |

| Held group | Lifecycle, 16 seeds | With timing, 16 seeds | Weighted combined, 3 seeds |
|---|---:|---:|---:|
| 700 | .338219 / 181 | .416975 / 163 | .472670 / 245 |
| 939 | .264126 / 167 | .558045 / 214 | .478361 / 204 |
| GSK | .241137 / 173 | .355421 / 171 | .478028 / 226 |
| LLOY | .002277 / 0 | .017708 / 5 | .248695 / 139 |

Values in the second table are mean AP and hits in 320 reviews. The full timing model improves AP in every group but loses top-20 hits on 700 and GSK. LLOY remains a serious failure with all training seeds. Equal session weighting helped the smaller fit and hurt the larger fit. More examples from the same three calibration days do not add new market regimes.

## What the learner sees

The [study](../research/sequence_study.py) compares each placed order with up to eight earlier and eight later distinct orders by first placement. This takes a fixed number of passes through a session. On the same side, restrict initial prices to one through four ticks apart. For orders that both end in cancellation, take the larger absolute time gap between their two first placements and their two terminal cancellations. Minimise this value across eligible neighbours. This requires the same neighbour at both ends. Replacements stay inside a single order. The two resting intervals need not overlap.

Timing also measures nearest entry, nearest terminal cancellation, same-size entry, the corresponding opposite-side endpoint gap without a tick restriction, similar lifetime within ten seconds of entry, and how many peers match within 100 ms at both ends. Missing matches remain unknown. Shape adds signed price movement and size ratio between first and last placements, final spell span, and within-session size and distance percentiles. Every variant includes the lifecycle features. Equal weights give each training session the same total contribution to log loss, keeping overall mean weight one.

The endpoint test alone would deliver many false alarms. Within 1 ms there were just two positives and zero negatives. At 10 ms there were 1,280 positives and 4,672 negatives. At 100 ms there were 2,952 positives and 120,971 negatives. Neither repeated placement nor synchrony proves common ownership. A direct loop over 1,208 sampled orders including file boundaries matched the vectorised minimum gap and 100 ms count.

## Reproduce and challenge

Run from the project root with the 64 development files and the locked environment. Training takes the first requested number of file IDs in lexical order per eligible group. No feature uses labels, episode IDs, group names or order IDs as predictors. The same 65-step histogram tree settings and seed 42 apply throughout. Evaluation uses labels only after feature extraction. No model or submission is written.

```sh
uv run --offline --locked python research/sequence_study.py --days 16 --fit-days 3
uv run --offline --locked python research/sequence_study.py --days 16 --fit-days 3 --equal-days
uv run --offline --locked python research/sequence_study.py --days 16
uv run --offline --locked python research/sequence_study.py --days 16 --equal-days
```

The full unweighted run took 61.8 seconds and peaked at 3.22 GiB locally under concurrent load. These are development comparisons on four calibration groups, with model choices informed by earlier pilot results. Before selecting weights, review the disjoint fits below and test shallower trees or stronger regularisation on all seeds. Reserve a separate group for one final estimate.

## Disjoint seed test

Run `uv run --offline --locked python research/sequence_study.py --days 16 --seed-study` to repeat this comparison. Each block gives the zero-based positions of three files in the sorted file IDs of **each** training group. Every model trains on three other symbols and evaluates all 16 sessions of the omitted symbol. Training folds for the five weighted timing and shape models are disjoint within a held group. The sixteenth seed remains available for testing and never enters those fits.

The lifecycle reference uses the first file per other symbol. It reproduces the packaged training split on GSK and refits for the other held groups to prevent overlap. The ensemble gives each model equal weight, averaging per-file ranks with midranks for ties. The same first-placement tie break applies after aggregation. Independent checks against SciPy matched on 99 generated panels with ties.

| Training block | Mean AP | Precision at 20 | Hits / 1,280 | Weakest group and AP | AP wins over reference |
|---|---:|---:|---:|---|---:|
| Lifecycle, first file | .241836 | 58.20% | 745 | LLOY .175179 | — |
| 0–2 | .419438 | 63.59% | 814 | LLOY .248695 | 57/64 |
| 3–5 | .427986 | 62.19% | 796 | 700 .348345 | 61/64 |
| 6–8 | .476128 | 66.56% | 852 | GSK .411243 | 64/64 |
| 9–11 | .399218 | 56.33% | 721 | LLOY .202090 | 57/64 |
| 12–14 | .354588 | 49.14% | 629 | LLOY .127282 | 52/64 |
| Mean rank | .440916 | 66.80% | 855 | LLOY .293789 | 60/64 |

| Held group | Lifecycle AP / hits | Mean-rank AP / hits |
|---|---:|---:|
| 700 | .277485 / 214 | .483108 / 231 |
| 939 | .302736 / 178 | .513159 / 212 |
| GSK | .211945 / 207 | .473609 / 236 |
| LLOY | .175179 / 146 | .293789 / 176 |

The ensemble found 110 more positives within the fixed review budget. All five fits beat the lifecycle reference on mean AP, but two produced fewer top-20 hits. LLOY was particularly sensitive to the training subset, from .127282 to .519710 AP. Picking block 6–8 after seeing these scores would bias the estimate. The ensemble avoids selecting a seed block on the evaluation files and gave the highest top-20 count. The five fits share the same test data and underlying calibration groups. The separate reserve remains important. This complete study took 42.36 seconds and peaked at 2.48 GiB locally.
