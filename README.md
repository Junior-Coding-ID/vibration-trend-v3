[![Bounty](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/competitions/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![Rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/Junior-Coding-ID/vibration-trend-v3/rank.svg)](https://make.fun/competitions/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![Reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/Junior-Coding-ID/vibration-trend-v3/reward.svg)](https://make.fun/competitions/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

# Vibration Trend Classification and Onset Estimation — v3

Deterministic Python 3.13 stdlib-only classifier for the
[Vibration Trend Classification and Onset Estimation](https://make.fun/competitions/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
bounty on make.fun. This is the v3 challenger to the submitted v2
(`vibration-trend-v2`): rewritten from scratch, 17% smaller, and
measurably better than v2 on a 150-case holdout fuzz suite (99/150 vs
95/150, onset MAE 2.52 vs 2.56 days; confirmed on a second seed, 98 vs
95) while still passing all 8 public dev examples (100/100).

`main.py` reads one JSON line (`{"timestamps": [...], "values": [...]}`)
from each `.in` file in `MAKEFUN_INPUT_DIR` (default `/input`) and writes
one JSON line (`{"label": ..., "onset_time": ...}`) per matching `.out`
file in `MAKEFUN_OUTPUT_DIR` (default `/output`).

Labels: `sustained_rise` | `step_stable` | `spike_recovery` |
`no_change` | `insufficient_data`.

## Method (original design, written fresh)

1. **Adaptive floor split** — the largest bimodal gap of log values
   separates the near-zero floor from the active cluster, so a slow
   low-amplitude rise keeps its early readings.
2. **Hinge L1 rise onset** — a two-segment hinge fit on log values finds
   the rise onset; a walk-back scan is rejected (it regressed dev-4).
3. **BIC-style model comparison** — only ever promotes step to rise
   (behind a big-enough gate) and vetoes marginal splits; it never
   vetoes a rise found by the threshold logic.
4. **Rule C as a hard prior** — a clear departure only at the very tail
   (2–5 elevated readings) is `insufficient_data` whatever its shape,
   checked against the local pre-tail level, not the global median.
5. **Grid spike hunt** — 2000 time-even scan points so a 3-day spike in
   a 3650-day series survives; restart transients are masked before
   the split search and judged from raw values, not P80.
