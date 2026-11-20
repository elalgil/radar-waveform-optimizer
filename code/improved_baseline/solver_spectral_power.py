"""Grading wrapper: spectral start + power baseline (see solvers.py).

    cd ../../radar_package && python test_solver.py ../code/improved_baseline/solver_spectral_power.py --run short

The grader puts only this file's folder on sys.path, so we add the parent folder code/ (for core, baselines and
the improved_baseline package) before importing.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from improved_baseline.solvers import solver_spectral_power as solver  # noqa: E402,F401
