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

## Instance statistics (experiments/instance_stats.py, 1 thread, 2026-11-20)
| inst | N | K | J | λmin | λmax | % eig < 1e-2 | f(x0) | load s | eigsh λmax s | full eigh s | matvec c128 / c64 ms | A@X (8 cols) ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A_1 | 64 | 16 | 1 | -3.7278 | 27.8 | 75.0 | 0.598 | 0 | 0.00 | 0.0 | ~0.003 | ~0.01 |
| A_2 | 64 | 16 | 1 | -3.9758 | 24.7 | 75.0 | 0.913 | 0 | 0.00 | 0.0 | ~0.003 | ~0.01 |
| A_3 | 64 | 16 | 1 | -3.9259 | 19.4 | 76.6 | 0.785 | 0 | 0.00 | 0.0 | ~0.003 | ~0.01 |
| B_1 | 2048 | 4096 | 0 | +0.0022 | 14.0 | 9.5 | 0.995 | 4 | 0.17 | 6.0 | 3.9 / 2.2 | 12.8 |
| B_2 | 2048 | 4096 | 0 | +0.0022 | 13.0 | 9.3 | 1.015 | 4 | 0.26 | 7.5 | 5.3 / 2.5 | 13.6 |
| B_3 | 2048 | 4096 | 0 | +0.0023 | 12.6 | 9.2 | 0.978 | 6 | 0.23 | 6.8 | 5.3 / 2.2 | 14.2 |
| C_1 | 2048 | 4096 | 16 | -0.0043 | 10.1 | 8.7 | 1.023 | 6 | 0.30 | 7.5 | 4.9 / 2.8 | 14.5 |
| C_2 | 2048 | 4096 | 16 | -0.0072 | 11.4 | 10.1 | 0.996 | 7 | 0.24 | 7.3 | 5.1 / 2.5 | 15.0 |
| C_3 | 2048 | 4096 | 16 | -0.0055 | 10.7 | 10.2 | 0.990 | 6 | 0.36 | 7.7 | 5.0 / 2.7 | 14.3 |
| D_1 | 4096 | 8192 | 0 | +0.0019 | 13.2 | 11.6 | 0.988 | 45 | 0.81 | 58.1 | 18.0 / 9.5 | 53.7 |
| D_2 | 4096 | 8192 | 0 | +0.0017 | 13.6 | 11.0 | 0.993 | 26 | 0.96 | 49.1 | 8.5 / 9.3 | 59.2 |
| D_3 | 4096 | 8192 | 0 | +0.0018 | 12.6 | 11.0 | 0.992 | 28 | 1.42 | 56.9 | 7.8 / 2.6 | 57.7 |

Observations:
- **K = 2N exactly** for B/C/D (4096 / 8192 sources). A has 16 sources + 1 wanted signal, so A has rank ≤ 17. 75% of its
  eigenvalues are 0, and there is one big negative eigenvalue of about −3.7…−4 (the wanted chirp).
- **B/C/D: λmin ≈ 0.002 > 0** (B, D). There is no exact null space, but ~10% of the eigenvalues are below 0.01: a
  "quiet subspace" of dimension ~200–450. A unimodular x can't live entirely in it.
- **C behaves like B, not like A.** 16 wanted signals only push λmin to about −0.005, and the baselines end at f ≈ +0.02.
  The wanted signals are weak compared with the interference.
- λmax ≈ 10–14 vs. mean eigenvalue 1, so the MM majorizer λmax·I is loose (condition-like ratio λmax/λ_small ≈ 10³–10⁴).
  That explains the slow power method.
- Costs: `eigsh` for λmax is 0.2–0.3 s (N=2048) and 0.8–1.4 s (N=4096), i.e. **up to 28% of the 5 s run on D**.
  A full `eigh` is 7 s (2048) / 55 s (4096), so it's out of the question at N=4096 and borderline in the 20 s run at N=2048.
- Matvec timings are **noisy** on this laptop (D: complex64 2.6–9.5 ms). complex64 is roughly 2× faster than complex128.
  A@X with 8 columns costs about 3× a single matvec (N=2048/4096), so batching 8 vectors is about 2.7× cheaper per vector.
- Loading D takes 26–45 s (not timed, but it makes experiments slow; reuse loaded instances).

## Baselines
Both start from `param.x0`, use complex128, and keep the best point.
1. **GD on phases**: θ ← θ − t·∇f(θ) with ∇_θ f = (2/N) Im(conj(x) ⊙ Ax). Armijo backtracking (c1 = 1e-4, halve). The step is carried over between iterations and first doubled, so most iterations cost 1–2 matvecs.
2. **Power-method MM**: x ← phase((λ_max I − A)x), with λ_max from `eigsh` (counted in the time). One matvec per iteration, monotone.

Bench gotcha found (2026-11-20): the first solver call inside `bench.py` imported SciPy inside the timed window, which put GD at 5.42 s on A_1. Fixed by importing the solver modules before timing, as the grader does.

## Results: baselines (bench.py, 2026-11-20, from x0)
| inst | λmin (bound) | GD 5s | power 5s | GD 20s | power 20s | GD accepted iters 5s/20s | power iters 5s/20s |
|---|---|---|---|---|---|---|---|
| A_1 | -3.7278 | -3.65010 | -3.65010 | -3.65010 | -3.65010 | 135k/537k | 252k/1.16M |
| A_2 | -3.9758 | -3.97132 | -3.97132 | -3.97132 | -3.97132 | 182k/841k | 363k/1.29M |
| A_3 | -3.9259 | -3.86436 | -3.86436 | -3.86436 | -3.86436 | 145k/799k | 233k/1.47M |
| B_1 | +0.0022 | +0.02572 | +0.03456 | +0.01988 | +0.02376 | 335/1233 | 561/2389 |
| B_2 | +0.0022 | +0.02469 | +0.03186 | +0.01888 | +0.01987 | 347/1421 | 640/3545 |
| B_3 | +0.0023 | +0.02537 | +0.03252 | +0.01826 | +0.02224 | 345/1569 | 646/2960 |
| C_1 | -0.0043 | +0.02744 | +0.03181 | +0.01941 | +0.02131 | 309/1564 | 643/3232 |
| C_2 | -0.0072 | +0.02183 | +0.02761 | +0.01712 | +0.01932 | 430/1546 | 817/3176 |
| C_3 | -0.0055 | +0.02438 | +0.02992 | +0.01843 | +0.01921 | 362/1459 | 681/2955 |
| D_1 | +0.0019 | +0.03823 | +0.05462 | +0.02220 | +0.02778 | 96/426 | 169/802 |
| D_2 | +0.0017 | +0.03640 | +0.05435 | +0.02308 | +0.02968 | 112/419 | 171/712 |
| D_3 | +0.0018 | +0.03587 | +0.05445 | +0.02265 | +0.02800 | 103/424 | 155/777 |

Plots: `code/results/objective_vs_time_{short,long}.png` (gap f − λmin, log scale).

Findings:
1. **Type A is solved in milliseconds by both baselines, and both give the identical value** (to 8 digits). Both go
   from x0 to the same local minimum. The remaining gap to λmin (0.08 / 0.004 / 0.06) is either a nonconvexity gap or
   a worse local min. Next: many random restarts and the SDP (exact for N=64) to find out. On A the whole competition is
   about global optimality: every group will hit some local min instantly.
2. **On B/C/D nothing has converged after 20 s.** Both curves are still going down, and the final values are about 10× the
   λmin bound. These instances are **iteration-limited**: whoever makes each matvec more useful wins.
3. **GD beats the power method everywhere on B/C/D**, by 20–35% at 5 s and 5–25% at 20 s, even though the power method does about
   2× more iterations per second. The fixed MM step 1/λmax is far too conservative (λmax ≈ 13 vs. the useful curvature ~0.01–1).
   The power method also pays for `eigsh` up front: on D the first ~1–1.5 s produce nothing (flat start of the orange curve).
4. Timing noise matters: on B_1 short, the official `test_solver.py` gave GD 0.02321 / power 0.03338, against
   0.02572 / 0.03456 in bench.py on a busier machine. When everything is iteration-limited, ±10% machine speed is visible in the
   value. **Compare solvers in the same session, back to back.**

Official check (`radar_package/test_solver.py`, short run): both wrappers return "ok" at 4.50 s; peak memory 236–260 MB on A
(that's mostly Python+NumPy+SciPy) and 411 MB on B_1 (A itself is 67 MB, C is 134 MB).

## Results: stage 1 starting points (E2, bench.py, 2026-11-20, Windows laptop)
`python bench.py --solvers gd power spec_gd spec_power sdr_gd sdr_power --out results/bench_stage1.json`
(init_frac 0.3). **Machine conditions:** E1 and E3 ran at the same time until the middle of D_2. D_3 is the only
fully clean instance. See work_process.md E2 for the re-runs.

Final f, with the best of each row in bold. The A rows are identical for every solver (the A optimum, D6) and are left out.

| inst | run | gd | power | spec_gd | spec_power | sdr_gd | sdr_power | spec_gd vs gd |
|---|---|---|---|---|---|---|---|---|
| B_1 | short | 0.0326 | 0.0368 | **0.0204** | 0.0244 | 0.0300 | 0.0376 | +37% |
| B_1 | long | 0.0211 | 0.0264 | **0.0158** | 0.0166 | 0.0187 | 0.0244 | +25% |
| B_2 | short | 0.0288 | 0.0366 | **0.0235** | 0.0284 | 0.0306 | 0.0467 | +19% |
| B_2 | long | 0.0213 | 0.0234 | **0.0145** | 0.0209 | 0.0195 | 0.0199 | +32% |
| B_3 | short | 0.0231 | 0.0291 | **0.0179** | 0.0199 | 0.0249 | 0.0302 | +22% |
| B_3 | long | 0.0180 | 0.0217 | **0.0150** | 0.0161 | 0.0191 | 0.0199 | +17% |
| C_1 | short | 0.0245 | 0.0293 | **0.0160** | 0.0198 | 0.0232 | 0.0272 | +35% |
| C_1 | long | 0.0189 | 0.0206 | **0.0131** | 0.0152 | 0.0187 | 0.0200 | +31% |
| C_2 | short | 0.0334 | 0.0354 | **0.0158** | 0.0160 | 0.0223 | 0.0281 | +53% |
| C_2 | long | 0.0163 | 0.0183 | **0.0097** | 0.0128 | 0.0157 | 0.0176 | +40% |
| C_3 | short | 0.0221 | 0.0261 | **0.0117** | 0.0137 | 0.0306 | 0.0434 | +47% |
| C_3 | long | 0.0220 | 0.0253 | **0.0129** | 0.0130 | 0.0189 | 0.0161 | +41% |
| D_1 | short | 0.0271 | 0.0374 | **0.0222** | 0.0266 | 0.0294 | 0.0383 | +18% |
| D_1 | long | **0.0186** | 0.0394 | 0.0212 † | 0.0203 | 0.0192 | 0.0218 | −14% † |
| D_2 | short | **0.0391** | 0.1129 † | 0.0498 † | 0.0935 † | 0.0576 † | 0.1243 † | −28% † |
| D_2 | long | 0.0301 | 0.0279 | **0.0149** | 0.0171 | 0.0197 | 0.0229 | +50% |
| D_3 | short | 0.0281 | 0.0380 | **0.0232** | 0.0282 | 0.0292 | 0.0391 | +17% |
| D_3 | long | 0.0189 | 0.0226 | **0.0151** | 0.0168 | 0.0193 | 0.0220 | +20% |

† These runs were starved by contention: spec_gd did 151 evaluations on D_1 long (vs 633 on D_3 long), and the
D_2 short runs did 16–95. They were re-run back to back with nothing else running:

| inst | run | gd | spec_gd | file |
|---|---|---|---|---|
| D_1 | short | 0.0274 | **0.0220** | `results/bench_stage1_D_idle.log` |
| D_1 | long | 0.0185 | **0.0149** | `results/bench_stage1_D_idle.log` |
| D_2 | short | 0.0299 | **0.0228** | `results/bench_stage1_D_idle.log` |
| D_2 | long, pair 1 | 0.0234 | **0.0184** | `results/bench_stage1_D2_rerun.log` |
| D_2 | long, pair 2 | 0.0273 | **0.0214** | `results/bench_stage1_D2_rerun.log` |

(An earlier D_2 long spec_gd in `bench_stage1_D_idle.log`, 0.0222 with 163 evaluations, hit a slowdown in which
the machine was about 4× slower for the whole run: LOBPCG did 34 iterations instead of ~110 in the same budget. In
the re-run, GD itself did only 241–400 evaluations against ~690–820 earlier.)

Findings:
1. **Spectral + GD wins every B/C/D instance in both runs** once the starved runs are replaced: 18 of 18,
   by +17% to +53% over GD from x0. The gain is largest on C (+31–53%).
2. The start helps the power method too (spec_power beats power everywhere), but GD stays ahead of the power
   method with every start.
3. **The SDR start does not pay off end to end.** sdr_gd beats gd on most rows, but it loses to spec_gd on all of
   them. It costs the same 30% of the budget, its rounded points (f ≈ 0.13–0.20) are not better starting
   points for GD than phase(v) (≈ 0.20), and on D its Burer–Monteiro solve gets only 7–20 iterations.
4. **Machine speed on this laptop varies 2–4× over minutes** (other processes, power state). The same solver on
   the same instance did 241 to 826 evaluations in 18 s. Only back-to-back pairs are evidence.

## Results: stage 1 sensitivity (E3, experiments/stage1_init.py e3, 2026-11-20)
Spectral + GD, final f, as a function of init_frac. **B_1 and C_1 ran at the same time as E2; D_1 ran at the
same time as E2's D_1/D_2.** Noise is ±10% or more.

| init_frac | B_1 short | B_1 long | C_1 short | C_1 long | D_1 short | D_1 long |
|---|---|---|---|---|---|---|
| 0.05 | 0.0296 | 0.0201 | 0.0241 | 0.0154 | 0.0338 | 0.0214 |
| 0.1 | 0.0271 | 0.0169 | 0.0220 | 0.0147 | 0.0319 | 0.0179 |
| 0.2 | 0.0249 | 0.0158 | 0.0195 | 0.0136 | 0.0286 | **0.0166** |
| 0.3 | **0.0228** | 0.0158 | **0.0160** | 0.0135 | 0.0270 | 0.0209 ‡ |
| 0.5 | 0.0239 | **0.0150** | 0.0171 | **0.0131** | **0.0250** | 0.0214 |
| 0.1, LOBPCG forced | 0.0314 | 0.0152 | 0.0211 | 0.0131 | 0.0327 | 0.0220 |
| 0.3, LOBPCG forced | 0.0261 | 0.0155 | 0.0172 | 0.0143 | 0.0254 | 0.0186 |
| SDR + GD, r = 4 | 0.0360 | 0.0175 | 0.0332 | 0.0178 | 0.0360 | 0.0329 |
| SDR + GD, r = 16 | 0.0328 | 0.0184 | 0.0274 | 0.0180 | 0.0349 | 0.0323 |

‡ The start took 7.15 s against a 5.4 s budget (open issue O1).

Findings: init_frac ≤ 0.1 is clearly too little. In the short run 0.3–0.5 is best; in the long run 0.2–0.5 is
flat within the noise. The "dense" choice at frac 0.5 in the long run (exact eigenvectors, ~3.6–4.3 s) is no
better than LOBPCG. SDR + GD loses at both ranks.

## Ideas queue
- Faster local engine: coordinate descent (exact per-coordinate minimisation), Riemannian CG/L-BFGS, accelerated MM.
- complex64 iterations (matvec about 2× faster), float64 polish.
- Time-frequency starting point built from the interference parameters (DP/Viterbi path through free TF cells).
- Low-rank SDP (Burer–Monteiro, r≈4–8, batched matvec) + randomized rounding; full SDP for N=64.
- Type C/A: starting points from the phase of the wanted signals s_j.

## What didn't work
- `eigsh(A, which="SA")` and shift-invert `eigsh(sigma=-1)` for λmin at N=4096: both ran > 10 min (clustered small
  eigenvalues; shift-invert does a sparse LU of a dense matrix). For offline stats we use a full `eigvalsh` (~55 s).
  Inside a solver, λmin isn't affordable at N=4096. We'll need a cheap lower bound or none at all.
- **SDR start (low-rank Burer–Monteiro + Gaussian randomization) as a starting point for GD** (E1–E3,
  2026-11-20). It gives the lowest f(start) at r = 2 (≈ 0.13), but end to end it loses to the spectral start on
  every B/C/D row at the same 30% budget, and at r = 4 and r = 16. On D only 4–20 Burer–Monteiro iterations
  fit. It is still useful offline, as an estimate of the SDP bound.
