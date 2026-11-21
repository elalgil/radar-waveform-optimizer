# E16 report: cheaper relax and round (macOS-26.6.2-arm64-arm-64bit-Mach-O)

relax_fast = {'start': 'spec', 'max_evals': 200, 'per_relax': 1} (from the pilot). relax_rand = E12's setting {'rank': 2, 'double': False, 'rho': 0.7}. 51 decision points, 17 instances. Paired gain over starts = (f_starts - f_arm) / f_starts.

## R = 2 s (51 points; 35 of them had >= 2 s idle in their own 20 s run)

| arm | gain over f* | paired gain over starts | W/T/L | instances better/worse | worst instance | held-out only | public only | late | rule (a,b,c,d) |
|---|---|---|---|---|---|---|---|---|---|
| starts | +0.72% | (reference) | | | | | | 0 | |
| relax_rand | +1.82% | +1.08% | 17/30/4 | 8/3 | C_3 -1.80% | +0.79% | +1.34% | 0 | ✓ ✗ ✗ ✓ |
| relax_fast | +2.11% | +1.38% | 21/26/4 | 8/2 | C_3 -0.26% | +0.81% | +1.88% | 0 | ✓ ✗ ✓ ✓ |

| instance | relax_rand | relax_fast | fast - rand |
|---|---|---|---|
| B_1 | +1.95% | +2.05% | +0.10% |
| B_2 | -0.39% | +0.22% | +0.61% |
| B_3 | +0.61% | +0.43% | -0.19% |
| C_1 | +6.10% | +7.88% | +1.78% |
| C_2 | +5.60% | +6.57% | +0.98% |
| C_3 | -1.80% | -0.26% | +1.53% |
| D_1 | +0.00% | +0.00% | +0.00% |
| D_2 | +0.00% | +0.00% | +0.00% |
| D_3 | +0.00% | +0.00% | +0.00% |
| H1 | +1.13% | +1.17% | +0.04% |
| H2 | +1.43% | +2.48% | +1.05% |
| H3 | +2.81% | +2.86% | +0.05% |
| H4 | +0.00% | +0.00% | +0.00% |
| H5 | +0.00% | +0.00% | +0.00% |
| H6 | +0.93% | +0.00% | -0.93% |
| H7 | -0.00% | -0.00% | +0.00% |
| H8 | +0.00% | +0.00% | +0.00% |

## R = 3 s (51 points; 34 of them had >= 3 s idle in their own 20 s run)

| arm | gain over f* | paired gain over starts | W/T/L | instances better/worse | worst instance | held-out only | public only | late | rule (a,b,c,d) |
|---|---|---|---|---|---|---|---|---|---|
| starts | +1.07% | (reference) | | | | | | 0 | |
| relax_rand | +2.25% | +1.17% | 25/24/2 | 8/3 | C_3 -2.22% | +0.82% | +1.48% | 0 | ✓ ✗ ✗ ✓ |
| relax_fast | +2.64% | +1.59% | 25/22/4 | 12/1 | H7 -0.00% | +1.25% | +1.89% | 0 | ✓ ✓ ✓ ✓ |

| instance | relax_rand | relax_fast | fast - rand |
|---|---|---|---|
| B_1 | +2.46% | +1.64% | -0.82% |
| B_2 | +1.53% | +1.14% | -0.39% |
| B_3 | -0.07% | +0.01% | +0.08% |
| C_1 | +6.48% | +8.17% | +1.69% |
| C_2 | +5.13% | +4.35% | -0.78% |
| C_3 | -2.22% | +1.68% | +3.90% |
| D_1 | +0.00% | +0.00% | +0.00% |
| D_2 | +0.00% | +0.00% | +0.00% |
| D_3 | +0.00% | +0.00% | +0.00% |
| H1 | +0.73% | +1.00% | +0.27% |
| H2 | +0.66% | +1.03% | +0.37% |
| H3 | +1.25% | +3.08% | +1.83% |
| H4 | +0.00% | +0.28% | +0.28% |
| H5 | +0.00% | +3.50% | +3.50% |
| H6 | +3.92% | +1.11% | -2.81% |
| H7 | -0.00% | -0.00% | +0.00% |
| H8 | +0.00% | +0.00% | +0.00% |

## R = 6 s (51 points; 30 of them had >= 6 s idle in their own 20 s run)

| arm | gain over f* | paired gain over starts | W/T/L | instances better/worse | worst instance | held-out only | public only | late | rule (a,b,c,d) |
|---|---|---|---|---|---|---|---|---|---|
| starts | +1.51% | (reference) | | | | | | 0 | |
| relax_rand | +3.09% | +1.58% | 24/20/7 | 9/5 | H4 -0.57% | +1.49% | +1.65% | 0 | ✓ ✗ ✓ ✓ |
| relax_fast | +3.93% | +2.45% | 32/13/6 | 14/1 | H7 -0.00% | +1.99% | +2.87% | 0 | ✓ ✓ ✓ ✓ |

| instance | relax_rand | relax_fast | fast - rand |
|---|---|---|---|
| B_1 | +1.31% | +1.17% | -0.13% |
| B_2 | +2.98% | +2.06% | -0.91% |
| B_3 | +2.37% | +2.16% | -0.21% |
| C_1 | +6.68% | +10.01% | +3.33% |
| C_2 | +2.26% | +7.65% | +5.39% |
| C_3 | -0.57% | +1.20% | +1.77% |
| D_1 | +0.00% | +0.92% | +0.92% |
| D_2 | -0.17% | +0.37% | +0.54% |
| D_3 | +0.00% | +0.25% | +0.25% |
| H1 | +2.54% | +1.53% | -1.01% |
| H2 | +3.58% | +1.51% | -2.06% |
| H3 | -0.26% | +0.38% | +0.63% |
| H4 | -0.57% | +0.96% | +1.53% |
| H5 | +0.18% | +11.56% | +11.38% |
| H6 | +6.47% | +0.00% | -6.47% |
| H7 | -0.00% | -0.00% | +0.00% |
| H8 | +0.00% | +0.00% | +0.00% |

## Decision (rule fixed before the duel)

* relax_fast qualifies at: 3 s, 6 s
* **Use relax_fast when time left >= R* = 3 s; starts otherwise (a proposal for the team).**
