# E23 report: threshold sensitivity of the input-type switch (`experiments/e23_thresholds.py`)

Machine: `WIN-I5-120U`. g = (f_D21 - f_path) / max(|f_D21|, 0.01): the gain of forcing the D22 path (tone + quiet-path starts) over D21, whatever the label. Late runs 0, errors 0.

Validity: A/A mean +0.01% over 80 points (sd 3.59%, bound 0.81%) -> valid

Current thresholds: n_eff < 50 (dominant), spread_f < 0.6 (spot). Caps (public instances stay on the default): n_eff <= 300, spread_f <= 0.85.


## dominance gradient (moves n_eff)


### short run (T = 5 s)

| level | strong share | median n_eff | labels | mean g (SE) | instances | A/A | verdict |
|---|---|---|---|---|---|---|---|
| 0 | 0.05 | 548 | barrage | -14.53% (13.96) | -38.43%, +9.36% | -0.01% | no clear effect |
| 1 | 0.15 | 101 | barrage | -11.55% (1.31) | -9.32%, -13.78% | +3.81% | harmful |
| 2 | 0.30 | 25.7 | dominant | +24.25% (5.35) | +15.78%, +32.73% | +0.62% | beneficial |
| 3 | 0.45 | 8.54 | dominant | +15.24% (1.46) | +13.86%, +16.62% | +0.40% | beneficial |
| 4 | 0.65 | 7.71 | dominant | +24.17% (3.57) | +18.58%, +29.76% | -5.79% | beneficial |

Beneficial run from the far end: levels [4, 3, 2]; proposed threshold n_eff < 51

### long run (T = 20 s)

| level | strong share | median n_eff | labels | mean g (SE) | instances | A/A | verdict |
|---|---|---|---|---|---|---|---|
| 0 | 0.05 | 548 | barrage | -2.42% (3.38) | -5.59%, +0.74% | -1.48% | no clear effect |
| 1 | 0.15 | 101 | barrage | -21.51% (13.78) | -5.70%, -37.32% | +1.36% | no clear effect |
| 2 | 0.30 | 25.7 | dominant | +28.52% (4.99) | +19.99%, +37.04% | +0.13% | beneficial |
| 3 | 0.45 | 8.54 | dominant | +2.84% (1.70) | +1.49%, +4.20% | +0.62% | no clear effect |
| 4 | 0.65 | 7.71 | dominant | +20.25% (4.57) | +12.64%, +27.87% | -0.02% | beneficial |

Beneficial run from the far end: levels [4]; proposed threshold n_eff < 8.11

## concentration gradient (moves spread_f)


### short run (T = 5 s)

| level | band width | median spread_f | labels | mean g (SE) | instances | A/A | verdict |
|---|---|---|---|---|---|---|---|
| 0 | 0.75 | 0.926 | partial-band | -22.69% (15.25) | -49.07%, +3.69% | -0.38% | no clear effect |
| 1 | 0.50 | 0.833 | partial-band | +3.11% (0.44) | +2.77%, +3.46% | +0.89% | beneficial |
| 2 | 0.35 | 0.75 | partial-band | -0.26% (0.07) | -0.24%, -0.27% | -0.13% | no clear effect |
| 3 | 0.20 | 0.619 | partial-band | -0.00% (0.01) | +0.00%, -0.01% | +0.00% | no clear effect |
| 4 | 0.10 | 0.467 | spot | -0.00% (0.00) | -0.00%, +0.00% | -0.00% | no clear effect |

No beneficial level from the far end: no threshold on this gradient (short)

### long run (T = 20 s)

| level | band width | median spread_f | labels | mean g (SE) | instances | A/A | verdict |
|---|---|---|---|---|---|---|---|
| 0 | 0.75 | 0.926 | partial-band | -23.12% (16.11) | -50.98%, +4.74% | +0.54% | no clear effect |
| 1 | 0.50 | 0.833 | partial-band | +1.42% (0.20) | +1.15%, +1.70% | -0.30% | beneficial |
| 2 | 0.35 | 0.75 | partial-band | -0.11% (0.07) | +0.00%, -0.22% | -0.12% | no clear effect |
| 3 | 0.20 | 0.619 | partial-band | -0.00% (0.00) | -0.00%, -0.00% | -0.00% | no clear effect |
| 4 | 0.10 | 0.467 | spot | -0.00% (0.00) | -0.00%, -0.00% | -0.00% | no clear effect |

No beneficial level from the far end: no threshold on this gradient (long)

## Proposal (rule fixed before the run)

* n_eff: proposed threshold < 8.11 (today 50): a change; needs confirmation on a fresh set (E24) before adoption.
* spread_f: no threshold supported in both runs; keep today's 0.6.

E23 changes no default.
