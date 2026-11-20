
short run: 35 of 36 frozen points had no idle time (R < 0.5 s) and are excluded: B_1, B_2, B_3, C_1, C_2, C_3, D_1, D_2, D_3

### short run: 1 frozen points, time left R = 0.5 s on average (min 0.5, max 0.5)

| strategy | gain over f* | paired gain over starts | wins/ties/losses vs starts (points) | instances better/worse vs starts | sign test p | B | C | D | attempts | first improvement |
|---|---|---|---|---|---|---|---|---|---|---|
| none | -0.00% | -9.15% | 0/0/1 | 0/1 | 1.000 | - | -0.00% | - | 0.0 | - |
| starts | 8.38% | +0.00% | 0/1/0 | 0/0 | 1.000 | - | 8.38% | - | 1.0 | 0.5 s (1 pts) |
| perturb | 0.27% | -8.85% | 0/0/1 | 0/1 | 1.000 | - | 0.27% | - | 1.0 | 0.5 s (1 pts) |
| rank2 | -0.00% | -9.15% | 0/0/1 | 0/1 | 1.000 | - | -0.00% | - | 0.0 | - |
| guided | 0.26% | -8.86% | 0/0/1 | 0/1 | 1.000 | - | 0.26% | - | 1.0 | 0.5 s (1 pts) |
| window | -0.00% | -9.15% | 0/0/1 | 0/1 | 1.000 | - | -0.00% | - | 1.0 | - |
| rank2_starts | 8.13% | -0.28% | 0/0/1 | 0/1 | 1.000 | - | 8.13% | - | 1.0 | 0.5 s (1 pts) |

Decision rule (>= 0.5% over starts and better on >= 1/1 instances with idle time, the 7-of-9 proportion): no strategy replaces starts in the short run.

long run: 12 of 36 frozen points had no idle time (R < 0.5 s) and are excluded: D_1, D_2, D_3

### long run: 24 frozen points, time left R = 7.2 s on average (min 2.8, max 10.1)

| strategy | gain over f* | paired gain over starts | wins/ties/losses vs starts (points) | instances better/worse vs starts | sign test p | B | C | D | attempts | first improvement |
|---|---|---|---|---|---|---|---|---|---|---|
| none | -0.00% | -3.38% | 0/12/12 | 0/5 | 0.062 | -0.00% | -0.00% | - | 0.0 | - |
| starts | 3.04% | +0.00% | 0/24/0 | 0/0 | 1.000 | 0.70% | 5.38% | - | 2.0 | 4.7 s (12 pts) |
| perturb | 1.42% | -1.92% | 12/1/11 | 3/3 | 1.000 | 0.97% | 1.86% | - | 2.7 | 4.7 s (22 pts) |
| rank2 | -0.00% | -3.38% | 0/12/12 | 0/6 | 0.031 | -0.00% | -0.00% | - | 3.1 | 6.0 s (19 pts) |
| guided | 0.89% | -2.46% | 10/3/11 | 3/3 | 1.000 | 0.63% | 1.14% | - | 2.0 | 5.7 s (18 pts) |
| window | 0.14% | -3.24% | 1/12/11 | 0/5 | 0.062 | -0.00% | 0.28% | - | 4.8 | 9.0 s (1 pts) |
| rank2_starts | 2.87% | -0.19% | 0/18/6 | 0/6 | 0.031 | 0.68% | 5.06% | - | 3.1 | 3.3 s (22 pts) |

Decision rule (>= 0.5% over starts and better on >= 5/6 instances with idle time, the 7-of-9 proportion): no strategy replaces starts in the long run.
