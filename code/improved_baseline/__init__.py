"""Stage 1 of the improvement plan (see PLAN.md): better starting points for the baseline local solvers.

Modules: init_spectral (bottom eigenvectors), init_sdr (low-rank SDP + Gaussian randomization),
solvers (start -> baseline local solver), utils (block helpers). The modules import `core` and `baselines`
from the parent folder `code/`, which must be on sys.path (bench.py and the solver_*.py wrappers ensure it).
"""
