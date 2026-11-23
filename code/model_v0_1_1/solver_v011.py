"""Grading wrapper for the model v0.1.1 default, D19 (model_v0_1_1/regime.py, run_regime with start_cap=None).

    cd ../../radar_package && python test_solver.py ../code/model_v0_1_1/solver_v011.py --run short

Spectral start (0.35 of the budget), L-BFGS complex64 -> complex128 -> stop, then L-BFGS from the spectral
runners-up, tone and path (D17), then "auto" exploration once that list is used up: SDR multistart when >= 100 more
local solves fit (small N), perturbation otherwise. No start cap (E13: the cap lost on C by 7-30%).

D21 (relax_spec in the leftover time, run_regime(after="d21")) was this wrapper's default on 2026-11-23 until E18
failed its pre-registered rule; the wrapper went back to D19, as that rule said (work_process E18, D21).

The grader puts only this file's folder on sys.path, so the parent folder code/ is added first. Heavy imports
happen here, at import time, which the grader does not time.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model_v0_1_1.regime import run_regime  # noqa: E402


def solver(param, max_time):
    """x from run_regime with the D19 settings (no start cap, after = starts then auto)."""
    return run_regime(param, max_time, start_cap=None, after=("starts", "auto")).x
