# E22 report: the regime switch on fresh instances (`experiments/e22_regime_switch.py`)

Machine: `WIN-I5-120U`. Switch: `{'dominant': {'inits': ('spectral', 'tone', 'path')}, 'spot': {'inits': ('spectral', 'tone', 'path')}}`. g = (f_def - f_map) / max(|f_def|, 0.01); a = the same for def2 (A/A). Late runs 0, errors 0.

Public safety check: {'A_1': 'solved-wanted', 'A_2': 'solved-wanted', 'A_3': 'solved-wanted', 'B_1': 'barrage', 'B_2': 'barrage', 'B_3': 'barrage', 'C_1': 'barrage', 'C_2': 'barrage', 'C_3': 'barrage', 'D_1': 'barrage', 'D_2': 'barrage', 'D_3': 'barrage'} -> **safe**: the switch never fires on a public instance

Validity: A/A mean -0.30% over 32 points (sd 2.78%, bound 1.00%) -> valid


## short run (T = 5 s): 16 switched points

mean g +9.52% (2 SE 6.71%); instances better/tied/worse 8/0/0; worst T6 N2048 k2 +0.82% (bound -4.64%); N = 4096 mean +10.53%. Rule: a ✓ b ✓ c ✓ d ✓ e ✓

| instance | label | mean g (switch) | A/A | main start with the switch |
|---|---|---|---|---|
| T3 N2048 k2 | spot | +2.48% | -0.10% | path |
| T3 N2048 k3 | spot | +5.47% | +0.13% | path |
| T3 N2048 k4 | spot | +1.55% | +0.17% | path |
| T6 N2048 k2 | spot | +0.82% | -3.61% | path |
| T6 N2048 k3 | dominant | +5.09% | -1.85% | path |
| T6 N2048 k4 | dominant | +39.66% | -4.64% | path |
| T6 N4096 k6 | dominant | +1.21% | +5.33% | path |
| T6 N4096 k7 | dominant | +19.86% | +1.29% | path |

## long run (T = 20 s): 16 switched points

mean g +6.09% (2 SE 6.08%); instances better/tied/worse 6/0/2; worst T6 N2048 k2 -1.93% (bound -2.39%); N = 4096 mean +1.03%. Rule: a ✓ b ✓ c ✓ d ✓ e ✓

| instance | label | mean g (switch) | A/A | main start with the switch |
|---|---|---|---|---|
| T3 N2048 k2 | spot | +1.36% | -0.15% | path |
| T3 N2048 k3 | spot | +2.70% | -0.46% | path |
| T3 N2048 k4 | spot | +0.88% | -0.13% | path |
| T6 N2048 k2 | spot | -1.93% | -0.40% | path |
| T6 N2048 k3 | dominant | +7.95% | -2.39% | path |
| T6 N2048 k4 | dominant | +35.68% | -1.64% | path |
| T6 N4096 k6 | dominant | -1.89% | +4.06% | path |
| T6 N4096 k7 | dominant | +3.95% | -0.39% | path |

## Decision (rule fixed before the run)

**The switch passes in both runs: new decision D22, the v0.1.1 default becomes run_regime(regime_map=REGIME_MAP_E22); next, the official grader on all 12 public instances.**
