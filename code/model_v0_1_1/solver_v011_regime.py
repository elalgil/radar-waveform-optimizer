"""Grading wrapper for the regime-aware solver of E13 (model_v0_1_1/regime.py; the default is solver_v011.py, same algorithm).

    cd ../../radar_package && python test_solver.py ../code/model_v0_1_1/solver_v011_regime.py --run short

D17's pipeline (spectral start with 0.35 of the budget, L-BFGS complex64 -> complex128, L-BFGS from the spectral
runners-up, tone and path), plus "auto" exploration once that list is used up: SDR multistart when >= 100 more
local solves fit (small N), perturbation otherwise. No start cap (E13: the cap lost on C by 7-30%).

The grader puts only this file's folder on sys.path, so the parent folder code/ is added first. Heavy imports
happen here, at import time, which the grader does not time.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model_v0_1_1.regime import run_regime  # noqa: E402


def solver(param, max_time):
    """x from run_regime with the E13 settings = D19 (no start cap, after = starts then auto; not D21)."""
    return run_regime(param, max_time, start_cap=None, after=("starts", "auto")).x
