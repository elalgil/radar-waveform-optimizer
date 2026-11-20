"""Grading wrapper: the workflow chosen by max_time (model_v0_2/workflows.py, D16).

    cd ../../radar_package && python test_solver.py ../code/model_v0_2/solver_v02_timed.py

max_time <= 10 s -> short workflow, otherwise long workflow. Both are spectral start + L-BFGS for now (D15). The
grader puts only this file's folder on sys.path, so the parent folder code/ is added first.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model_v0_2.workflows import solver  # noqa: E402,F401
