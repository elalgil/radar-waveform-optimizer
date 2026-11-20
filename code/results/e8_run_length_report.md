Dropped (returned late): D_1.npz long lbfgs / path / 0.35 491s
Returned early (time left unused): 33 runs, e.g. B_1.npz short lbfgs / tone / 0.35 4.0s; B_1.npz long lbfgs / chirp / 0.35 6.7s; B_1.npz long lbfgs / chirp / 0.35 6.1s; B_1.npz long lbfgs / spectral / 0.35 12.1s; B_1.npz long lbfgs / spectral / 0.35 9.2s; B_1.npz long lbfgs / tone / 0.35 4.0s

### short run (5 s)

| combination | B_1 | C_1 | D_1 | mean regret | mean rank | max repeat spread |
|---|---|---|---|---|---|---|
| lbfgs / spectral / 0.35 | 0.01388 | 0.01356 | 0.01386 | 2.4% | 3.3 | 3.2% |
| lbfgs / path / 0.35 | 0.01419 | 0.01468 | 0.01301 | 3.7% | 3.7 | 1.1% |
| lbfgs / portfolio / 0.35 | 0.01439 | 0.01402 | 0.01357 | 4.0% | 4.7 | 7.2% |
| lbfgs / portfolio / 0.15 | 0.01428 | 0.01468 | 0.01326 | 4.6% | 4.3 | 1.4% |
| lbfgs / chirp / 0.35 | 0.01382 | 0.01459 | 0.01383 | 4.7% | 3.3 | 3.1% |
| lbfgs / spectral / 0.15 | 0.01391 | 0.01488 | 0.01370 | 5.3% | 5.0 | 5.6% |
| lbfgs / tone / 0.35 | 0.01438 | 0.01528 | 0.01299 | 5.6% | 5.7 | 2.0% |
| cd_lbfgs / spectral / 0.35 | 0.01413 | 0.01474 | 0.01620 | 11.9% | 6.3 | 7.9% |
| cd_lbfgs / portfolio / 0.35 | 0.01488 | 0.01519 | 0.01589 | 14.0% | 8.3 | 3.1% |
| cd / spectral / 0.35 | 0.01561 | 0.01607 | 0.02035 | 29.4% | 11.3 | 8.3% |
| cd / tone / 0.35 | 0.01748 | 0.01757 | 0.01804 | 31.6% | 11.3 | 6.2% |
| cd / path / 0.35 | 0.01760 | 0.01807 | 0.01873 | 35.0% | 13.0 | 8.9% |
| cd / portfolio / 0.35 | 0.01856 | 0.01789 | 0.01979 | 39.5% | 13.3 | 11.4% |
| cd / chirp / 0.35 | 0.01733 | 0.01891 | 0.02005 | 39.7% | 13.3 | 4.9% |
| gd / spectral / 0.35 | 0.01714 | 0.01775 | 0.02388 | 46.2% | 12.7 | 7.1% |
| gd / chirp / 0.35 | 0.02043 | 0.02084 | 0.02651 | 68.5% | 16.0 | 8.9% |

### long run (20 s)

| combination | B_1 | C_1 | D_1 | mean regret | mean rank | max repeat spread |
|---|---|---|---|---|---|---|
| lbfgs / spectral / 0.35 | 0.01334 | 0.01218 | 0.01190 | 0.9% | 1.7 | 2.7% |
| lbfgs / spectral / 0.15 | 0.01322 | 0.01223 | 0.01196 | 0.9% | 3.3 | 15.4% |
| lbfgs / portfolio / 0.15 | 0.01374 | 0.01197 | 0.01191 | 1.3% | 2.7 | 11.0% |
| lbfgs / portfolio / 0.35 | 0.01374 | 0.01218 | 0.01212 | 2.5% | 4.3 | 2.7% |
| cd_lbfgs / spectral / 0.35 | 0.01364 | 0.01223 | 0.01220 | 2.6% | 5.3 | 3.1% |
| cd_lbfgs / portfolio / 0.35 | 0.01415 | 0.01223 | 0.01276 | 5.5% | 7.0 | 0.3% |
| lbfgs / chirp / 0.35 | 0.01351 | 0.01436 | 0.01225 | 8.4% | 7.0 | 0.0% |
| lbfgs / path / 0.35 | 0.01374 | 0.01468 | 0.01198 | 9.1% | 7.0 | 0.0% |
| cd / spectral / 0.35 | 0.01447 | 0.01295 | 0.01353 | 10.5% | 9.0 | 3.9% |
| lbfgs / tone / 0.35 | 0.01438 | 0.01528 | 0.01197 | 12.3% | 8.3 | 1.4% |
| cd / portfolio / 0.35 | 0.01565 | 0.01303 | 0.01489 | 17.4% | 12.0 | 4.4% |
| gd / spectral / 0.35 | 0.01498 | 0.01342 | 0.01518 | 17.6% | 11.3 | 3.1% |
| cd / path / 0.35 | 0.01534 | 0.01598 | 0.01422 | 23.0% | 12.7 | 4.2% |
| cd / tone / 0.35 | 0.01534 | 0.01577 | 0.01483 | 24.2% | 12.7 | 3.2% |
| cd / chirp / 0.35 | 0.01547 | 0.01592 | 0.01546 | 26.6% | 14.3 | 3.4% |
| gd / chirp / 0.35 | 0.01651 | 0.01759 | 0.01813 | 41.4% | 16.0 | 0.8% |

### Short vs long

* best short: **lbfgs / spectral / 0.35**; the best long-run combination (lbfgs / spectral / 0.35) (the same combination) would be 0.0% worse here (cross regret).
* best long: **lbfgs / spectral / 0.35**; the best short-run combination (lbfgs / spectral / 0.35) (the same combination) would be 0.0% worse here (cross regret).
* Branch on max_time only if these cross regrets clearly exceed the repeat spread.
