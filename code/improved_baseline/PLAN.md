# Plan: improving the baselines

The objective is f(x) = x^H A x / N with every |x_n| = 1. The run budget is a 4.5 s safe limit for the short
run (5 s) and 18 s for the long run (20 s), on one core. We score by beating the other groups and the baselines.

## Where the baselines stand (measured, one BLAS thread)

| | gradient descent (GD) 5 s | power 5 s | GD 20 s | power 20 s | lower bound λ_min |
|---|---|---|---|---|---|
| A_1 | −3.6501 | −3.6501 | −3.6501 | −3.6501 | −3.728 |
| B_1 | 0.0252 | 0.0303 | 0.0192 | 0.0217 | 0.0022 |
| C_1 | 0.0251 | 0.0277 | 0.0188 | 0.0194 | −0.0043 |
| D_1 | 0.0354 | 0.0411 | 0.0208 | 0.0293 | 0.0019 |

(The full table, from the official grader, is in `code/results/baseline_values_grader.json`; the analysis is in `docs/BASELINE_REVIEW.md`.)

**Diagnosis.**
* On B, C and D the baselines are **limited by speed**. They are still improving after 60 s.
* The power iteration is projected gradient with the step fixed at 1/λ_max. That step is 100–1000× too small
  in the directions that still matter.
* On A both baselines converge in under a second to the same **local minimum**.
* The chirp x0 is no better than random phases on B, C and D (f ≈ 1).

## Stages

Each stage keeps everything from the previous one. A stage counts as a win only if it beats the previous stage
on the public instances in **both** the short and the long run.

### Stage 1: better starting points (this folder, now)
The local solvers are unchanged (`baselines.run_gd`, `baselines.run_power`). Only the starting point changes.

* **1a. Spectral start** (`init_spectral.py`).
  * f ≥ λ_min, with equality only in the bottom eigenspace. Soltanalian & Stoica (2014, Thm. 2) state that a
    unimodular vector in the extreme eigenspace is globally optimal.
  * So we start from phase(v), where v is one of the bottom eigenvectors of A.
  * v is computed with LOBPCG on a time budget. A dense `eigh` is used only when it fits: about 3.5 s at
    N = 2048 and about 42 s at N = 4096.
* **1b. Low-rank SDP relaxation + Gaussian randomization** (`init_sdr.py`). This is the De Maio et al. 2008 /
  Aubry et al. 2014 approach, made affordable for large N.
  * Solve min tr(A V V^H)/N over V ∈ C^{N×r} with unit-norm rows (Burer–Monteiro) using Riemannian gradient
    descent.
  * Round by x = phase(V g) with g ~ CN(0, I_r), and keep the best of m draws.
* The time split is set by `init_frac`, the fraction of the budget spent on the starting point (default 0.3).

**Experiments for stage 1** (to run next; record everything in NOTES.md):
* **E1. Quality and cost of each start.** Measure f(start) and the time spent on the start, for every instance.
  Methods: chirp, spectral (LOBPCG, dense), SDR with r ∈ {2, 4, 8, 16}.
* **E2. End to end.** Final f for {chirp, spectral, sdr} × {gd, power} in the short and long runs, against the
  baselines in `values.json`.
* **E3. Sensitivity.** Vary `init_frac` ∈ {0.1, 0.2, 0.3, 0.5}, the number of eigenvectors k, the number of
  roundings m, and the LOBPCG iteration count. Run on B_1 and D_1 first, since D is the tightest case.
* **E4. Type A.** Check whether a better start escapes the local minimum at −3.650 (bound −3.728). Use many
  spectral and rounding candidates, since one matvec costs microseconds there.
* **Diagnostic.** Report the Burer–Monteiro value F(V) as an estimate of the SDP lower bound. It shows how much
  room is left above the bound.

### Stage 2: a faster local solver (expected to be the largest gain on B, C and D)
* Use an adaptive step instead of 1/λ_max: a Barzilai–Borwein step on θ with a non-monotone line search, and
  keep the best point.
* Try nonlinear conjugate gradient or L-BFGS on θ, with an Armijo/Wolfe line search.
* Accelerated MM: the power step phase(x − A x/λ) with λ < λ_max, plus momentum and a monotonicity safeguard.
* Measure **value per matvec**, not per iteration.

### Stage 3: cheaper arithmetic
* Do the matvecs in complex64 (about 2× faster), then polish in complex128 at the end.
* Batch the work: A @ X for several vectors at once (block matvecs are faster per column).

### Stage 4: small N (type A and similar)
* Batched multi-start from spectral, rounding and wanted-signal starts (phase(s_j)).
* For N = 64, a full-rank Burer–Monteiro (r ≈ √N or more) solves the SDP itself.

### Stage 5: final solver
* Choose the method from N, J, the spectrum and the measured matvec time, never from `param.kind`. 4 of the
  hidden instances mix types.
* Safety: return by 0.9·max_time, fall back to the best point so far on any exception, and check the time on D
  (the largest N).
* Write a single `solver.py` and keep NOTES.md and the slides in sync.

## Files in this folder
| file | contents |
|---|---|
| `PLAN.md` | this plan |
| `README.md` | how the code is organised and how to run it |
| `init_spectral.py` | stage 1a: bottom eigenvectors (LOBPCG / dense), phase candidates |
| `init_sdr.py` | stage 1b: Burer–Monteiro low-rank SDP + Gaussian randomization |
| `solvers.py` | start → baseline local solver, in `bench.py` form (`run_*` → `core.Best`) and grading form (`solver_*`) |
| `solver_*.py` | one-line grading wrappers for `radar_package/test_solver.py` |
