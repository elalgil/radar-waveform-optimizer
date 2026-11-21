# E15 report: window LNS (macOS-26.6.2-arm64-arm-64bit-Mach-O)

## Window-certificate scan (seed 0 stuck points, long run)

Share of 20 random contiguous windows whose sub-problem certificate has a negative eigenvalue (0/20 = x* is the proven global optimum of every such window). In brackets: the guided window (the m samples with the most negative-eigenspace energy) - n = negative, 0 = PSD.

| instance | N | lambda_min(S) | #neg | top-10% energy | m=64 | m=128 | m=256 | m=512 | m=768 | m=1024 | m=1536 | m=2048 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B_1 | 2048 | -0.0522 | 297 | 23% | 0/20 (0) | 0/20 (0) | 0/20 (0) | 0/20 (0) | 1/20 (0) | 20/20 (n) | 20/20 (n) | - |
| B_2 | 2048 | -0.0477 | 294 | 23% | 0/20 (0) | 0/20 (0) | 0/20 (0) | 0/20 (0) | 0/20 (0) | 20/20 (n) | 20/20 (n) | - |
| B_3 | 2048 | -0.0509 | 291 | 23% | 0/20 (0) | 0/20 (0) | 0/20 (0) | 0/20 (0) | 1/20 (0) | 20/20 (n) | 20/20 (n) | - |
| C_1 | 2048 | -0.0575 | 283 | 24% | 0/20 (0) | 0/20 (0) | 0/20 (0) | 0/20 (0) | 1/20 (n) | 20/20 (n) | 20/20 (n) | - |
| C_2 | 2048 | -0.0570 | 274 | 25% | 0/20 (0) | 0/20 (0) | 0/20 (0) | 0/20 (0) | 0/20 (0) | 20/20 (n) | 20/20 (n) | - |
| C_3 | 2048 | -0.0549 | 280 | 24% | 0/20 (0) | 0/20 (0) | 0/20 (0) | 0/20 (0) | 1/20 (n) | 20/20 (n) | 20/20 (n) | - |
| D_1 | 4096 | -0.0472 | 598 | 22% | 0/20 (0) | 0/20 (0) | 0/20 (0) | 0/20 (0) | 0/20 (0) | 0/20 (0) | 1/20 (0) | 20/20 (n) |
| D_2 | 4096 | -0.0523 | 584 | 23% | 0/20 (0) | 0/20 (0) | 0/20 (0) | 0/20 (0) | 0/20 (0) | 0/20 (0) | 0/20 (0) | 20/20 (n) |
| D_3 | 4096 | -0.0484 | 592 | 23% | 0/20 (0) | 0/20 (0) | 0/20 (0) | 0/20 (0) | 0/20 (0) | 0/20 (0) | 0/20 (0) | 20/20 (n) |

## Duel at R = 6 s (fresh clock, same x*, 1 thread)

| instance | starts | lns_small (m=128) | lns_half (m=N/2) | windows accepted (small / half) |
|---|---|---|---|---|
| B_1 | +3.55% | +0.00% | +0.00% | 0/29 / 0/6 |
| B_2 | +2.47% | +0.00% | +0.00% | 0/29 / 0/6 |
| B_3 | +1.06% | +0.00% | +0.00% | 0/29 / 0/6 |
| C_1 | +3.09% | +0.00% | +0.00% | 0/29 / 0/6 |
| C_2 | +8.11% | +0.00% | +0.00% | 0/29 / 0/6 |
| C_3 | +5.25% | +0.00% | +0.00% | 0/29 / 0/6 |
| D_1 | +0.95% | +0.00% | +0.00% | 0/29 / 0/4 |
| D_2 | +0.00% | +0.00% | +0.00% | 0/29 / 0/4 |
| D_3 | +1.74% | +0.00% | +0.00% | 0/29 / 0/4 |

## Decision (rule fixed before the full run)

* Small windows (m <= N/4): **closed** - no negative sub-certificate on any instance.
* Wins over starts (of 9 instances; tie = 1e-4): lns_small 0, lns_half 0. A full duel is warranted only with >= 5 of 9.
