# improved_baseline: stage 1, better starting points

The baseline local solvers (`code/baselines.py`) are unchanged. Only the point they start from changes.
`PLAN.md` describes the full improvement plan and the experiments of this stage.

## The two starting points

| | idea | cost | source |
|---|---|---|---|
| **spectral** (`init_spectral.py`) | phase(v) for v among the bottom eigenvectors of A. Since f ≥ λ_min, the optimum lives near the bottom eigenspace. | LOBPCG on a time budget, about 0.4 s on N = 2048. A dense `eigh` is used only if it fits. | Soltanalian & Stoica 2014, Thm. 2 |
| **sdr** (`init_sdr.py`) | Low-rank SDP relaxation min tr(A V V^H)/N with unit-norm rows (Burer–Monteiro), solved by Riemannian GD. Then round by x = phase(V g) with g ~ CN(0, I). | One block product A @ V per iteration, plus one block product for m roundings. | De Maio et al. 2008; Aubry et al. 2014 |

Both evaluate all their candidates with **one** block product, and always include the chirp x0 as a safety net.
So the chosen start is never worse than x0.

## Code layout
```
improved_baseline/
  PLAN.md             improvement plan (stages 1-5) and the experiments for stage 1
  utils.py            block helpers: column_objectives, rownorm, random_complex, time_block_product
  init_spectral.py    bottom_eigvecs (dense / LOBPCG), spectral_start
  init_sdr.py         solve_burer_monteiro, gaussian_rounding, sdr_start
  solvers.py          run_init_local(param, max_time, init, local, init_frac, seed, init_kw)
                      run_{spectral,sdr}_{gd,power} -> core.Best   (for bench.py)
                      solver_{spectral,sdr}_{gd,power} -> x        (grading interface)
  solver_*.py         grading wrappers (add code/ to sys.path, then import the solver)
```
Every function documents its parameters, what it returns, and why it is designed that way.

## Running
From `code/`:
```
python bench.py --solvers gd spec_gd sdr_gd --only B_1.npz --runs short
python bench.py --solvers gd power spec_gd spec_power sdr_gd sdr_power     # all instances, both runs
python plot_bench.py
```
`bench.py` now also stores `info` for each run: the start's diagnostics (eigensolver used, Ritz values,
f of every candidate, Burer–Monteiro value, time spent on the start).

Official check, from `radar_package/`:
```
python test_solver.py ../code/improved_baseline/solver_spectral_gd.py --run short
```

## Parameters to tune (experiment E3 in PLAN.md)
* `solvers.INIT_FRAC` (0.35, D12; was 0.3): the share of the time budget given to the start.
* spectral: `k` (4) bottom eigenvectors, `n_mix` (8) random combinations, `block` (LOBPCG block size), `method`
  ("auto", "dense" or "lobpcg").
* sdr: `r` (8) rank, `m` (32) roundings, `round_frac` (0.15).
* Pass these as `run_init_local(param, T, init="sdr", init_kw={"r": 16, "m": 64})`.
