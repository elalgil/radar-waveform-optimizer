# E21a report: baseline profile of the default per input type (`experiments/e21a_baseline_profile.py`)

Machine: `WIN-I5-120U` (Windows-11-10.0.26200-SP0). Default = run_regime(start_cap=None) (D21 on D19); W0b = the same call again (A/A). gap = (f - LB) / max(|f|, 0.01), LB = the dual bound at W0's x; seed spread = (max - min f over seeds and arms) / max(|median f|, 0.01).

Sanity A_1: ok; late runs 0; errors 0.


## short run (T = 5 s)

| type | label (W0) | median regret vs best known | median seed spread | A/A mean | median dual gap (upper bound) | certified | default's path | left after main (median) | f (median) |
|---|---|---|---|---|---|---|---|---|---|
| T1 barrage | barrage/iteration-limited | +8.42% | +1.75% | +0.77% | +83.37% | 0/4 | starts+auto | -0.00 s | 0.013339 |
| T2 partial-band | partial-band/converging, partial-band/iteration-limited | +23.40% | +3.62% | -0.49% | +70.31% | 0/4 | starts+auto | 0.30 s | 0.007031 |
| T3 spot | spot/iteration-limited | +4.97% | +0.19% | +0.03% | +10.02% | 0/4 | starts+auto | -0.00 s | 0.001069 |
| T4 pulsed | pulsed/converging, pulsed/iteration-limited | +8.42% | +3.82% | -0.01% | +85.52% | 0/4 | starts+auto | 0.55 s | 0.027187 |
| T5 swept | swept/converging | +3.39% | +2.68% | -0.85% | +69.59% | 0/4 | starts+auto | 0.69 s | 0.032032 |
| T6 dominant | dominant/iteration-limited | +58.17% | +4.30% | -0.07% | +90.25% | 0/4 | starts+auto | -0.00 s | 0.013117 |
| T7 mixed | mixed/converging, mixed/iteration-limited | +12.01% | +4.21% | +2.04% | +100.00% | 0/4 | starts+auto | 0.48 s | 0.022087 |

## long run (T = 20 s)

| type | label (W0) | median regret vs best known | median seed spread | A/A mean | median dual gap (upper bound) | certified | default's path | left after main (median) | f (median) |
|---|---|---|---|---|---|---|---|---|---|
| T1 barrage | barrage/converging | +3.87% | +3.66% | -0.39% | +82.65% | 0/4 | relax_spec | 8.45 s | 0.012779 |
| T2 partial-band | partial-band/converging | +6.76% | +6.86% | +1.43% | +54.50% | 0/4 | relax_spec | 9.47 s | 0.005450 |
| T3 spot | spot/iteration-limited | +2.37% | +0.28% | +0.03% | +7.42% | 0/4 | starts+auto | -0.00 s | 0.000809 |
| T4 pulsed | pulsed/converging | +2.56% | +1.05% | -0.22% | +84.94% | 0/4 | relax_spec | 10.54 s | 0.025689 |
| T5 swept | swept/converging | +1.84% | +2.05% | +0.30% | +69.00% | 0/4 | relax_spec | 10.79 s | 0.031636 |
| T6 dominant | dominant/iteration-limited | +49.96% | +1.53% | +0.03% | +89.64% | 0/4 | starts+auto | -0.00 s | 0.012215 |
| T7 mixed | mixed/converging | +1.07% | +1.93% | -0.91% | +100.00% | 0/4 | relax_spec | 9.88 s | 0.019936 |

## Selection (rule fixed before the run)

* T1 barrage: **goes on to E21b** (room to improve)
* T2 partial-band: **goes on to E21b** (room to improve)
* T3 spot: **goes on to E21b** (room to improve)
* T4 pulsed: **goes on to E21b** (room to improve)
* T5 swept: **goes on to E21b** (room to improve)
* T6 dominant: **goes on to E21b** (room to improve)
* T7 mixed: **goes on to E21b** (room to improve)
