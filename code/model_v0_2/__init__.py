"""Model v0.2: model v0.1 plus escapes from local minima (docs/local_minima_research.md, experiment E11).

Versioning (D18): v0.2 started as an exact copy of code/model_v0_1 at git tag `model-v0.1`, with the package name
and the configuration prefix renamed (v01_* -> v02_*). model_v0_1 stays frozen, so every v0.1 result can be
reproduced and v0.1 can be submitted again if needed. Changes made only in v0.2:
  escape       the rank-2 lift escape (Boumal's Riemannian-staircase step), the certificate-guided kick and the
               random-window kick, all starting from a stuck point
  after        after-convergence strategies: what to do with the time left once L-BFGS is stuck (E11)

Modules inherited from v0.1 (unchanged apart from the renames)
--------------------------------------------------------------
inits        starting points: quiet tone (summary 5.2), quiet path / DP (5.3), the portfolio (5.4); the
             minimal-eigenvector start (5.1) is reused from improved_baseline.init_spectral (LOBPCG, D5/D10)
local_cd     cyclic coordinate descent with exact per-coordinate minimization (summary 6)
local_mm     Gershgorin-weighted MM (summary 6)
local_lbfgs  L-BFGS on the phases (summary 6)
pipeline     portfolio -> (explore) -> local -> (polish), named configurations incl. the summary's section 7
utils        SubClock (a time budget inside the solver's clock), merging Best trackers, complex64 helpers

Course references (Project_handout.md) and where they are used
--------------------------------------------------------------
* Soltanalian & Stoica, IEEE TSP 2014: PMLI (the power baseline) and its MM view -> local_mm, local_cd; their
  Theorem 2 (unimodular vector in the extreme eigenspace) -> the spectral start in inits.
* Aubry, De Maio, Piezzo, Farina, IEEE TAES 2014: keeping the code's energy out of occupied bands -> the idea
  behind the quiet tone / quiet path starts in inits (the construction is our own).
* De Maio, De Nicola, Huang, Zhang, Farina, IEEE TSP 2008 (with Aubry 2014): SDP relaxation + rounding. Used in
  stage 1 (improved_baseline/init_sdr.py) and dropped (D9); not used here.
L-BFGS (local_lbfgs) is not from these papers: it is the standard quasi-Newton method, through scipy.

Like improved_baseline, the modules import `core` and `baselines` from the parent folder `code/`, which must be
on sys.path (bench.py and the solver_*.py wrappers take care of that). See README.md.
"""
