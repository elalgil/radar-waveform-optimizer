# NOTES: Radar waveform design (Topic 2)

Running log of decisions, experiments, results and failures. It's the basis for the slides and the interview.

## Layout
```
Midterm Project/
  radar_package/        course package (NOT submitted). problem.py, test_solver.py, public/*.npz
  code/                 everything we submit (solver + experiments)
    core.py             Clock (0.9*max_time deadline), Best (best-so-far + history), phase(), f, gradient
    baselines.py        baseline 1 (GD on phases + Armijo), baseline 2 (power-method MM)
    baseline_gd.py      grading-interface wrappers: python test_solver.py ../code/baseline_gd.py
    baseline_power.py
    bench.py            runs solvers in-process on 1 thread, saves objective-vs-time histories
    plot_bench.py       objective gap vs time plots (one figure per run)
    experiments/        one-off measurement scripts
    results/            json logs + png plots
```
How to run (from `code/`):
```
python3 experiments/instance_stats.py           # spectrum, matvec timings  -> results/instance_stats.json
python3 bench.py --solvers gd power             # -> results/bench.json
python3 plot_bench.py                           # -> results/objective_vs_time_{short,long}.png
cd ../radar_package && python3 test_solver.py ../code/baseline_power.py --run short   # official check
```

## Environment
- Dev machine: Apple M4, Python 3.14.4, NumPy 2.4.6 (Accelerate BLAS), SciPy 1.17.1, PyTorch 2.12.0 available, no Numba.
- The grader's CPU is unknown. The handout quotes 20 ms for one N=4096 matvec, and we see about 5 ms for N=2048 (so roughly 20 ms for 4096). Timings look comparable, but **always keep a margin**.

## Facts from reading the package (2026-11-20)
- Timing starts at the `solver()` call. **Importing `solver.py` is not timed** and happens before the instance is known, so instance-independent setup (e.g. JIT compilation) is free.
- A run counts only if elapsed ≤ max_time, and grace only applies to killing the process. Our deadline: 0.9·max_time.
- Scoring: % of other solvers matched or beaten, with ties at a relative 1e-4. So a tiny improvement over another group counts fully, and a tiny loss counts as zero.
- 4 hidden instances "combine types", so decide from N, J and the spectrum, never from `param.kind`.
- `A` is dense N×N complex128 (268 MB for N=4096). K≈2N, so `C (C^H x)` is slower than `A @ x`.

## Instance statistics (experiments/instance_stats.py, 1 thread)
_(filled in below once the run finishes)_

## Baselines
Both start from `param.x0`, use complex128, and keep the best point.
1. **GD on phases**: θ ← θ − t·∇f(θ) with ∇_θ f = (2/N) Im(conj(x) ⊙ Ax). Armijo backtracking (c1 = 1e-4, halve). The step is carried over between iterations and first doubled, so most iterations cost 1–2 matvecs.
2. **Power-method MM**: x ← phase((λ_max I − A)x), with λ_max from `eigsh` (counted in the time). One matvec per iteration, monotone.

Bench gotcha found: the first solver call inside `bench.py` imported SciPy inside the timed window, which put GD at 5.42 s on A_1. Fixed by importing the solver modules before timing, as the grader does.

## Results: baselines
_(filled in below)_

## Ideas queue
- Faster local engine: coordinate descent (exact per-coordinate minimisation), Riemannian CG/L-BFGS, accelerated MM.
- complex64 iterations (matvec about 2× faster), float64 polish.
- Time-frequency starting point built from the interference parameters (DP/Viterbi path through free TF cells).
- Low-rank SDP (Burer–Monteiro, r≈4–8, batched matvec) + randomized rounding; full SDP for N=64.
- Type C/A: starting points from the phase of the wanted signals s_j.

## What didn't work
_(nothing yet)_
