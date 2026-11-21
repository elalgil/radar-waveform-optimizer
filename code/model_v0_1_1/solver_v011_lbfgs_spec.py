"""Grading wrapper for model v0.1 configuration v011_lbfgs_spec, the v0.1 default (D15; see pipeline.py, CONFIGS).

    cd ../../radar_package && python test_solver.py ../code/model_v0_1_1/solver_v011_lbfgs_spec.py --run short

The grader puts only this file's folder on sys.path, so the parent folder code/ (core, baselines,
improved_baseline, model_v0_1_1) is added first. Heavy imports (NumPy, SciPy) happen here, at import time, which
the grader does not time.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model_v0_1_1.pipeline import solver_v011_lbfgs_spec as solver  # noqa: E402,F401
