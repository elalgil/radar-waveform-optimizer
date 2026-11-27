"""Submission entry point: the solver graded by `python test_solver.py solver.py` inside `radar_package/`.

It runs the current default, model v0.1.1 = D22 (input-type switch) on D21 (relax_spec in the leftover time) on
D19 (spectral start + L-BFGS, then starts / SDR multistart), exactly as `model_v0_1_1/solver_v011.py` does. That
file is the one every experiment and grader check since E22 ran (`code/results/v011_d22_grader_check.log`), so
this wrapper calls the same function with the same arguments and adds no logic of its own.

Why a separate file: the handout wants `solver.py` at the top of the submission, next to the files it imports.
The submission is the contents of `code/` (NOTES.md, "Layout"), so this file sits in `code/`, beside `core.py`,
`baselines.py`, `improved_baseline/` and `model_v0_1_1/`. The grader puts this file's folder on sys.path; the
insert below makes the same imports work when the file is run from anywhere else.

Heavy imports (NumPy, SciPy, the solver modules) happen here, at import time, which the grader does not time.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from model_v0_1_1.regime import REGIME_MAP_E22, run_regime  # noqa: E402


def solver(param, max_time):
    """Return x (complex, length N) for one instance within 0.9 * max_time.

    param: the instance from `problem.load`; max_time: the run's limit in seconds (5 or 20 in grading).
    Same call as `model_v0_1_1/solver_v011.py`: no start cap (E13), after-convergence plan by choose_after (D21),
    input-type switch REGIME_MAP_E22 (D22). run_regime keeps the best feasible point and returns it on any error.
    """
    return run_regime(param, max_time, start_cap=None, after="d21", regime_map=REGIME_MAP_E22).x
