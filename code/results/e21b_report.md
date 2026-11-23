# E21b report: alternative paths per input type (`experiments/e21b_paths.py`)

Machine: `WIN-I5-120U`. g = (f_W0 - f_arm) / max(|f_W0|, 0.01) on each arm's affected points; regret = (f - best known) / max(|best|, 0.01), best known over E21a and E21b. Late runs 0, errors 0.

Validity: A/A mean -0.16% over 32 points (sd 2.29%, bound max(0.5%, 2 SE) = 0.82%) -> valid


## short run (T = 5 s)

| type | W0 regret | A/A (worst point) | W2 | W4 | W5 | W6 | W7 |
|---|---|---|---|---|---|---|---|
| T1 barrage | +9.03% | -0.01% (-0.06%) | n/a (0 affected) | -1.42% (SE 0.86, n 4, worst -3.50%) | -0.75% (SE 1.12, n 4, worst -3.52%) | n/a (0 affected) | -0.32% (SE 1.78, n 4, worst -3.27%) |
| T2 partial-band | +23.37% | -1.47% (-10.21%) | +2.65% (SE 2.27, n 3, worst -1.77%) | -5.98% (SE 24.43, n 4, worst -48.96%) | -3.52% (SE 1.97, n 4, worst -7.54%) | n/a (1 affected) | +0.57% (SE 2.83, n 4, worst -6.35%) |
| T3 spot | +5.67% | +0.17% (+0.09%) | n/a (0 affected) | **+4.14% (SE 1.33, n 4, worst +1.79%) CANDIDATE** | **+0.56% (SE 0.22, n 4, worst +0.07%) CANDIDATE** | n/a (0 affected) | +0.08% (SE 0.31, n 4, worst -0.39%) |
| T6 dominant | +59.63% | +0.92% (+0.41%) | n/a (0 affected) | **+31.30% (SE 1.61, n 4, worst +27.23%) CANDIDATE** | -1.55% (SE 1.69, n 4, worst -6.14%) | n/a (0 affected) | -0.98% (SE 0.93, n 4, worst -3.20%) |

## long run (T = 20 s)

| type | W0 regret | A/A (worst point) | W2 | W4 | W5 | W6 | W7 |
|---|---|---|---|---|---|---|---|
| T1 barrage | +4.48% | +0.33% (+0.00%) | -3.47% (SE 0.28, n 4, worst -4.26%) | +0.76% (SE 0.57, n 4, worst -0.94%) | +0.34% (SE 0.83, n 4, worst -1.79%) | +0.10% (SE 0.22, n 4, worst -0.48%) | -0.01% (SE 0.01, n 4, worst -0.02%) |
| T2 partial-band | +14.04% | +0.00% (+0.00%) | -8.84% (SE 2.99, n 4, worst -16.62%) | +11.35% (SE 5.99, n 4, worst +0.00%) | **+3.79% (SE 0.84, n 4, worst +1.39%) CANDIDATE** | +0.34% (SE 1.65, n 4, worst -3.93%) | +0.04% (SE 0.44, n 4, worst -1.00%) |
| T3 spot | +2.85% | +0.01% (-0.27%) | n/a (0 affected) | **+2.28% (SE 0.81, n 4, worst +0.84%) CANDIDATE** | +0.26% (SE 0.09, n 4, worst +0.00%) | n/a (0 affected) | -0.07% (SE 0.09, n 4, worst -0.25%) |
| T6 dominant | +49.05% | -1.22% (-2.30%) | n/a (0 affected) | **+31.18% (SE 0.74, n 4, worst +29.67%) CANDIDATE** | -0.72% (SE 0.85, n 4, worst -2.32%) | n/a (0 affected) | -0.91% (SE 0.93, n 4, worst -3.44%) |

## Candidates (rule fixed before the run)

* T3 spot, W4, short run: mean g +4.14%
* T3 spot, W5, short run: mean g +0.56%
* T6 dominant, W4, short run: mean g +31.30%
* T2 partial-band, W5, long run: mean g +3.79%
* T3 spot, W4, long run: mean g +2.28%
* T6 dominant, W4, long run: mean g +31.18%

E21b changes no default. Candidates go to E22 (fresh instances, feature-based switch, public instances unchanged).
