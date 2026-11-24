"""Model v0.1.1: the production line (Track A of docs/research_status_review_21_11_2026.md). Default: D22 on D21 on D19 (adopted after E22): dominant / spot inputs -> tone + quiet-path starts.

Versioning (D20): v0.1.1 started as an exact copy of code/model_v0_2 at commit a075300, with the package name and
the configuration prefix renamed (model_v0_2 -> model_v0_1_1, v02_* -> v011_*). Why a copy of v0.2 and not of v0.1:
the chosen base, D19 (`regime.run_regime`), is built on v0.2's after-convergence strategies (`after.py`), and the
evidence for it (E13, E14) was measured on exactly this code. Shipping the same code keeps that evidence valid.
model_v0_1 and model_v0_2 stay as they are; v0.2 remains the rank-2 research line (Track B, v0.2.1).

Default (grading wrapper `solver_v011.py`): `regime.run_regime(start_cap=None, after="d21")`, i.e.
  spectral start (0.35 of the budget, LOBPCG) -> L-BFGS complex64 -> complex128 on stall -> stop, then
  regime.choose_after decides from the time left and the measured time of that main solve:
  * >= 100 more local solves fit (small N): D19 = L-BFGS from the spectral runners-up, tone and path ("starts",
    D17), then "auto" (SDR multistart there);
  * else >= 3 s left: relax_spec until the deadline (D21, E16: rank-2 relaxation warm-started from the spectral
    candidates, 200 block products, rounding, one polish per round);
  * else: D19 (starts, then perturbation).
History: default on 2026-11-23, reverted when E18 failed (same-code noise), adopted again after the noise-aware
E18b passed (same day). solver_v011_regime.py keeps D19 alone.

Changes made only in v0.1.1 (each one listed in README.md):
  regime.sdr_multistart  O7: accepts a polished rounding on its exact objective, not on L-BFGS's possibly
                         complex64 value (the same fix as after._Tracker)
  regime.choose_after    D21: the after-convergence plan (relax_spec in the leftover time), used by
                         run_regime(after="d21"), the default since E18b
  after, escape, lns     brought up to model_v0_2 after E15/E16 (relax_spec, the max_evals cap, window LNS);
                         names changed only, old strategies unchanged

Modules (inherited from v0.2, unchanged apart from the renames)
---------------------------------------------------------------
regime       D19 + D21: instance features, the after-convergence plan (choose_after), SDR multistart
after        after-convergence strategies (starts, perturb, relax_spec of E16, and the research strategies of
             E11/E12/E15)
escape       escape directions and the rank-r relaxation (relax_spec uses solve_rank_lbfgs and rounding)
inits        starting points: quiet tone, quiet path / DP, the portfolio; the spectral start is reused from
             improved_baseline.init_spectral (LOBPCG, D5/D10)
local_lbfgs  L-BFGS on the phases, with the complex128 continuation (E9) and the O7 incumbent fix
local_cd     coordinate descent; local_mm  Gershgorin MM; pipeline  the v0.1 configurations; utils  helpers

Course references (Project_handout.md) and where they are used
--------------------------------------------------------------
* Soltanalian & Stoica, IEEE TSP 2014: PMLI (the power baseline) and its MM view -> local_mm, local_cd; their
  Theorem 2 (unimodular vector in the extreme eigenspace) -> the spectral start in inits.
* Aubry, De Maio, Piezzo, Farina, IEEE TAES 2014: keeping the code's energy out of occupied bands -> the idea
  behind the quiet tone / quiet path starts in inits (the construction is our own).
* De Maio, De Nicola, Huang, Zhang, Farina, IEEE TSP 2008: SDP relaxation + rounding -> regime.sdr_multistart
  (Burer-Monteiro factor + Gaussian rounding, polished by L-BFGS), used only when many solves fit.
L-BFGS (local_lbfgs) is not from these papers: it is the standard quasi-Newton method, through scipy.

The modules import `core` and `baselines` from the parent folder `code/`, which must be on sys.path (bench.py and
the solver_*.py wrappers take care of that). See README.md.
"""
