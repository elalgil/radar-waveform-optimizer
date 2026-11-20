# E10 report (macOS-26.6.2-arm64-arm-64bit-Mach-O, Fri Nov 20 16:36:15 2026)

Late runs: none. Runs with an exception: none.

## short run (5 s)

Mean f over repeats; in brackets the change against the default (negative = better); spread = (max - min) / mean over the repeats.

| instance | v01_lbfgs_spec | v01_spec_f64 | v01_spec_f64_starts | v01_spec_f64_perturb | default spread |
|---|---|---|---|---|---|
| B_1.npz | 0.013113 | 0.013215 (+0.78%) | 0.013078 (-0.26%) | 0.013081 (-0.25%) | 5.0% |
| B_2.npz | 0.013443 | 0.013439 (-0.03%) | 0.013271 (-1.28%) | 0.013367 (-0.56%) | 1.8% |
| B_3.npz | 0.013506 | 0.013503 (-0.02%) | 0.013432 (-0.55%) | 0.013503 (-0.02%) | 3.8% |
| C_1.npz | 0.012011 | 0.011889 (-1.02%) | 0.011529 (-4.01%) | 0.011860 (-1.26%) | 2.6% |
| C_2.npz | 0.009887 | 0.009072 (-8.24%) | 0.009000 (-8.97%) | 0.009575 (-3.15%) | 20.1% |
| C_3.npz | 0.009432 | 0.009356 (-0.81%) | 0.009356 (-0.81%) | 0.009356 (-0.81%) | 14.8% |
| D_1.npz | 0.011797 | 0.011712 (-0.73%) | 0.011600 (-1.68%) | 0.011811 (+0.12%) | 2.3% |
| D_2.npz | 0.012421 | 0.012209 (-1.70%) | 0.012138 (-2.27%) | 0.012149 (-2.19%) | 3.9% |
| D_3.npz | 0.012091 | 0.012049 (-0.35%) | 0.012220 (+1.06%) | 0.012157 (+0.55%) | 0.9% |

| configuration | mean change vs default | better / tie / worse (instances) |
|---|---|---|
| v01_spec_f64 | -1.35% | 8 / 0 / 1 |
| v01_spec_f64_starts | -2.09% | 8 / 0 / 1 |
| v01_spec_f64_perturb | -0.84% | 7 / 0 / 2 |

Return times and exploration (mean over instances of each type):

| type | configuration | time | complex64 stall at | explore runs |
|---|---|---|---|---|
| B | v01_lbfgs_spec | 3.3 s | - | 0.0 |
| B | v01_spec_f64 | 4.2 s | 2.8 s (9/9) | 0.0 |
| B | v01_spec_f64_starts | 4.5 s | 2.9 s (9/9) | 0.3 |
| B | v01_spec_f64_perturb | 4.5 s | 2.9 s (9/9) | 0.4 |
| C | v01_lbfgs_spec | 2.8 s | - | 0.0 |
| C | v01_spec_f64 | 4.2 s | 2.5 s (9/9) | 0.0 |
| C | v01_spec_f64_starts | 4.5 s | 2.6 s (9/9) | 0.6 |
| C | v01_spec_f64_perturb | 4.5 s | 2.6 s (9/9) | 0.7 |
| D | v01_lbfgs_spec | 4.5 s | - | 0.0 |
| D | v01_spec_f64 | 4.5 s | - | 0.0 |
| D | v01_spec_f64_starts | 4.5 s | - | 0.0 |
| D | v01_spec_f64_perturb | 4.5 s | - | 0.0 |

## long run (20 s)

Mean f over repeats; in brackets the change against the default (negative = better); spread = (max - min) / mean over the repeats.

| instance | v01_lbfgs_spec | v01_spec_f64 | v01_spec_f64_starts | v01_spec_f64_perturb | default spread |
|---|---|---|---|---|---|
| B_1.npz | 0.013524 | 0.013154 (-2.74%) | 0.013106 (-3.09%) | 0.012996 (-3.90%) | 2.5% |
| B_2.npz | 0.013316 | 0.013227 (-0.67%) | 0.013051 (-1.99%) | 0.013099 (-1.63%) | 1.7% |
| B_3.npz | 0.013482 | 0.013394 (-0.65%) | 0.013114 (-2.73%) | 0.013065 (-3.09%) | 3.5% |
| C_1.npz | 0.011916 | 0.011868 (-0.40%) | 0.011113 (-6.74%) | 0.011441 (-3.98%) | 6.2% |
| C_2.npz | 0.009205 | 0.009061 (-1.57%) | 0.008625 (-6.30%) | 0.008713 (-5.35%) | 11.9% |
| C_3.npz | 0.009705 | 0.009705 (-0.00%) | 0.008878 (-8.53%) | 0.009082 (-6.42%) | 12.7% |
| D_1.npz | 0.011353 | 0.011276 (-0.68%) | 0.011285 (-0.61%) | 0.011290 (-0.56%) | 1.3% |
| D_2.npz | 0.011672 | 0.011649 (-0.19%) | 0.011629 (-0.37%) | 0.011598 (-0.64%) | 2.5% |
| D_3.npz | 0.011753 | 0.011697 (-0.47%) | 0.011710 (-0.36%) | 0.011710 (-0.37%) | 4.2% |

| configuration | mean change vs default | better / tie / worse (instances) |
|---|---|---|
| v01_spec_f64 | -0.82% | 8 / 1 / 0 |
| v01_spec_f64_starts | -3.41% | 9 / 0 / 0 |
| v01_spec_f64_perturb | -2.88% | 9 / 0 / 0 |

Return times and exploration (mean over instances of each type):

| type | configuration | time | complex64 stall at | explore runs |
|---|---|---|---|---|
| B | v01_lbfgs_spec | 7.0 s | - | 0.0 |
| B | v01_spec_f64 | 8.9 s | 6.6 s (9/9) | 0.0 |
| B | v01_spec_f64_starts | 18.0 s | 6.7 s (9/9) | 3.6 |
| B | v01_spec_f64_perturb | 17.9 s | 6.5 s (9/9) | 5.2 |
| C | v01_lbfgs_spec | 6.6 s | - | 0.0 |
| C | v01_spec_f64 | 7.7 s | 6.3 s (9/9) | 0.0 |
| C | v01_spec_f64_starts | 18.0 s | 6.2 s (9/9) | 4.6 |
| C | v01_spec_f64_perturb | 18.0 s | 6.2 s (9/9) | 7.1 |
| D | v01_lbfgs_spec | 12.4 s | - | 0.0 |
| D | v01_spec_f64 | 17.8 s | 11.1 s (9/9) | 0.0 |
| D | v01_spec_f64_starts | 18.0 s | 11.5 s (9/9) | 0.3 |
| D | v01_spec_f64_perturb | 18.0 s | 11.3 s (9/9) | 0.4 |
