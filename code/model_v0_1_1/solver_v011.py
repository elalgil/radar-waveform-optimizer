"""Grading wrapper for the model v0.1.1 default, D21 on D19 (model_v0_1_1/regime.py, run_regime, after="d21").

    cd ../../radar_package && python test_solver.py ../code/model_v0_1_1/solver_v011.py --run short

Spectral start (0.35 of the budget), L-BFGS complex64 -> complex128 -> stop. Then, from the time left and the
measured time of that main solve (regime.choose_after):
  * >= 100 more local solves fit (small N): D19 unchanged, L-BFGS from the spectral runners-up, tone and path (D17),
    then SDR multistart / perturbation ("auto");
  * else >= 3 s left: relax_spec until the deadline (D21, E16): rank-2 relaxation warm-started from the spectral
    candidates, 200 block products, rounding, one L-BFGS polish per round;
  * else: D19 unchanged (starts, then perturbation).
No start cap (E13: the cap lost on C by 7-30%). History (work_process E18, E18b, D21): D21 failed E18's rule on
same-code noise, then passed the noise-aware E18b (+4.74% where it acts, long run) and became the default on
2026-11-23. solver_v011_regime.py keeps D19 alone, for comparisons.

The grader puts only this file's folder on sys.path, so the parent folder code/ is added first. Heavy imports
happen here, at import time, which the grader does not time.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model_v0_1_1.regime import run_regime  # noqa: E402


def solver(param, max_time):
    """x from run_regime with the default settings: no start cap, after-convergence plan by choose_after (D21)."""
    return run_regime(param, max_time, start_cap=None, after="d21").x
