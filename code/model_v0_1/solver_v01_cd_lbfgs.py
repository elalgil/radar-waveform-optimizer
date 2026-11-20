"""Grading wrapper for model v0.1 configuration v01_cd_lbfgs (see pipeline.py, CONFIGS).

    cd ../../radar_package && python test_solver.py ../code/model_v0_1/solver_v01_cd_lbfgs.py --run short

The grader puts only this file's folder on sys.path, so the parent folder code/ (core, baselines,
improved_baseline, model_v0_1) is added first. Heavy imports (NumPy, SciPy) happen here, at import time, which
the grader does not time.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model_v0_1.pipeline import solver_v01_cd_lbfgs as solver  # noqa: E402,F401
