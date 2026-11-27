# NOTES: Radar waveform design (Topic 2)

Lab notebook: environment, facts, statistics and large result tables. Decisions and the experiment log live in
`work_process.md` (see AGENTS.md). It's the basis for the slides and the interview.

## Layout
```
Midterm Project/
  radar_package/        course package (NOT submitted). problem.py, test_solver.py, public/*.npz
  code/                 everything we submit (solver + experiments)
    core.py             Clock (0.9*max_time deadline), Best (best-so-far + history), phase(), f, gradient
    baselines.py        baseline 1 (GD on phases + Armijo), baseline 2 (power-method MM); both complex64
    baseline_gd.py      grading-interface wrappers: python test_solver.py ../code/baseline_gd.py
    baseline_power.py
    bench.py            runs solvers in-process on 1 thread, saves objective-vs-time histories
    plot_bench.py       objective gap vs time plots (one figure per run)
    make_values.py      results/bench.json -> results/values.json (the --compare file of test_solver.py)
    improved_baseline/  stage 1 (teammate): spectral / SDR starting points + baseline local solvers (see its README, PLAN)
    experiments/        instance_stats.py, check_gradient.py, check_power_monotone.py, stage1_init.py, o1_lobpcg_timing.py
    results/            json logs + png plots
```
How to run (from `code/`):
```
python3 experiments/instance_stats.py           # spectrum, matvec timings  -> results/instance_stats.json
python3 bench.py --solvers gd power             # -> results/bench.json
python3 plot_bench.py                           # -> results/objective_vs_time_{short,long}.png
python3 make_values.py                          # -> results/values.json (rerun after every bench run)
cd ../radar_package && python3 test_solver.py ../code/baseline_power.py --compare ../code/results/values.json
```

## Environment

### Machines (registry; AGENTS.md §3 "Machine of every result")
Every result names one of these IDs. Set `RADAR_MACHINE` to your ID, and `code/machine.py` then writes it into the
results (`python code/machine.py` prints what it detects). Add a row before running anything on a new machine.

| ID | used by | hardware | OS | Python / NumPy / SciPy | notes |
|---|---|---|---|---|---|
| `M4` | eytanezer (all of their committed experiments); leeronmohaban (E9b) | Apple M4 | macOS 26 (arm64) | 3.14.4 / 2.4.6 (Accelerate BLAS) / 1.17.1 | the faster machine: more idle time after L-BFGS stalls (E9, E10). PyTorch 2.12.0 available, no Numba. Kept awake with `caffeinate -i`. |
| `WIN-I5-120U` | elalgil (all of their committed experiments) | Intel Core 5 120U laptop (10 cores / 12 threads), 15.7 GB RAM | Windows 11 Home | 3.12.3 / 2.5.5 / 1.18.1 (`radar_package/.venv` one level above the repo) | slower: no idle time in the short run or on D (E11). Speed drifts 2–4× under load (E2b, E6b), and standby inflates timings (E8). Close heavy apps and keep it awake. |
| `M4PRO` | eytanezer (second Mac, from 2026-11-27) | Apple M4 Pro (14 cores: 10 performance + 4 efficiency), 48 GB RAM | macOS 26.6.2 (arm64) | 3.14.10 (Homebrew) / 2.4.6 (Accelerate BLAS) / 1.17.1 (`.venv` one level above the repo) | not the same machine as `M4`: never compare its numbers with `M4` results. Same NumPy/SciPy as `M4`. pyenv could not build CPython 3.14.4 here (macOS 27 SDK on macOS 26), hence Homebrew's 3.14.10. Speed not yet measured. Keep it awake with `caffeinate -i`. |

Comparing results across machines: only compare a before/after or A/B pair that ran **on the same machine**,
preferably back to back in one session. A difference between machines is a machine effect, not an improvement. A
claim that should hold on the grader (CPU unknown) needs a check on both machines, or at least on the slower one.

- (Older line, kept:) Dev machine: Apple M4, Python 3.14.4, NumPy 2.4.6 (Accelerate BLAS), SciPy 1.17.1, PyTorch 2.12.0 available, no Numba.
- The grader's CPU is unknown. The ~20 ms per N=4096 matvec in our project summary (`radar_project.md`, "Measured on one core") is **not from the course handout**. It was an estimate from a quick test with a random matrix. Our own measurement on the real instances is 8–18 ms in complex128 and 3–10 ms in complex64 for N=4096 (noisy; see the table below). We don't know the grading machine's speed, so **always keep a margin**.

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


## Synthetic instances: why we generate them (slide material, 2026-11-23)
**Purpose.** The grade comes from 24 *hidden* instances (5 per type A–D and 4 that mix types,
`radar_project.md`), but we only have 12 public ones (3 per type) and **no mixed instance at all**. Any choice we
tune on the 12 public instances can be overfitted to them. We therefore generate our own instances, with the
package's own `problem.Instance(arrays, meta)` (the package is not modified), for three jobs:
1. **Held-out test.** A decision must also hold on instances that were never used to develop or tune it. Every
   decision rule since E12 has a part that must pass on the synthetic instances on their own (rule (d)).
2. **Coverage of what the hidden set may contain.** Mixed types, sizes and numbers of wanted signals we have not
   seen (N = 64–4096, J = 0–16, wanted signals weak, intermediate or strong).
3. **Mechanism checks.** Instances built to exercise one switch of the solver: e.g. medium N (512–1024), where
   D21's "≥ 100 solves fit" test changes plan, or N = 4096 with wanted signals, where no relax polish fits (E20).

**The sets** (each built for one experiment, then reused only as "seen" data):

| set | generator | what | built for | used in |
|---|---|---|---|---|
| H1–H8 | `experiments/make_heldout.py` (fresh draws of the `problem.py` form, ranges bracketing the public B/C/D) | B-, C-, D-like new draws; C + D (H5); unseen N = 3072 (H6); A + B (H7); few strong interferers (H8) | E12 | E12, E16, E17, E18, E20 (seen) |
| AB, AC, BA, CD | `experiments/mixed_instances.make_mixed` (public ingredients resampled and rescaled to a new N) | mixed types at N = 64, 2048, 4096 | E13 | E13, E19 |
| H01–H12 | `mixed_instances.HELDOUT` | 12 new mixes, N = 64–2048, other source instances | E14 | E14, **E18 (D21's held-out set)**, E20 (H10, H11) |
| F1–F6 | `experiments/e19_wanted_starts.py` `FRESH` (seeds 101–106) | wanted signals weak / intermediate (N b² = 0.5) / strong, N = 256–4096 | E19 | E19 (held-out) |
| G1, G2 | `experiments/e20_relax_upgrades.py` `G_SET` (seeds 200–201) | N = 4096, D-like and C + D | E20 | E20 (held-out) |

**Rules we follow with them.**
* The decision rule, including its synthetic part, is written in `work_process.md` before the run.
* A fresh set is never used while developing the method it judges (development uses a few named instances only).
* Once a set has served a decision it counts as *seen*; the next decision gets a new fresh set (H1–H8 → H01–H12 →
  F1–F6, G1–G2).
* Every experiment since E12 reports public and synthetic results separately (`--data public|synthetic|all`).

**Evidence that it mattered** (examples for the slides):
* **E12:** on public data alone relax-and-round qualified from 6 s of leftover time (+2.0%); with the synthetic
  instances it needed 10 s. The team kept D17. The synthetic set changed the decision.
* **E13/E14 → D19:** the biggest loss of the old default (13–20%) was on small-N crowded *mixed* instances, which
  do not exist in the public set (its only N = 64 type, A, is solved to optimality). SDR multistart fixes it, and
  E14's fresh H01–H12 confirmed it.
* **E16:** H6 (N = 3072, unseen N) is the one instance where relax_rand clearly beat relax_spec, a limit of D21.
* **E18:** H01–H12 test D21 at sizes E16 never ran (N = 64–1024).

**Limits** (say them in the interview):
* The parameter ranges come from the public instances, so "held out" means *not tuned on*, not *independent of*.
  The hidden generator is unknown.
* Instances with f ≈ 0 (H5, H05, H8) make relative gains meaningless, so gains use a floor: g = Δf / max(|f|, 1e-3).
* They cost run time, but without them some experiments could not decide anything (E19 would have only C_1–C_3
  with wanted signals).


## Input types: what the interference is made of (2026-11-23, elalgil; plan in `docs/E21_regime_detection_plan.md`)
**Why it matters.** The solver already adapts by *time* (D19, D21). To adapt by the *input* we need to know what kinds
of interference exist and which ones our instances cover. The solver may measure this: the source parameters
`param.freq, tau, width, chirp, amp` (and `s_*`) are part of the documented grading interface (`radar_project.md`),
like `param.A`. `param.kind` stays forbidden: it is a label, and the 4 mixed hidden instances have no meaningful one.

**How it was measured** (from the `.npz` source parameters, no solver run; energy of source i ≈ a_i²·min(L_i, N)):
* tones / mid / bursts: share of energy with L ≥ N/4 (long, narrowband), 16 < L < N/4, L ≤ 16 (short, wideband);
* chirped: share of energy with |β|·min(L, N) > 0.05 (cycles swept during the burst);
* spectral spread: normalized entropy of the energy over 64 frequency bins (1 = spread over the whole band);
* effective sources: participation ratio (Σe)² / Σe², as a share of K (low = a few sources hold the energy).

| instance(s) | N | K | energy tones / mid / bursts | chirped | spectral spread | effective sources | wanted N·b² |
|---|---|---|---|---|---|---|---|
| A_1, A_2 | 64 | 16 | 90–92% / 0% / 8–10% | 7–13% | 0.38 | 0.20 K | 4 |
| B_1, B_2 | 2048 | 4096 | 95–96% / 4–5% / 0% | 12–13% | 0.99 | 0.16 K | 0 |
| C_1, C_2 | 2048 | 4096 | 95–96% / 4% / 0% | 13% | 0.99 | — | 0.035 |
| D_1, D_2 | 4096 | 8192 | 96% / 4% / 0% | 13% | 0.99 | 0.16 K | 0 |
| H1 (synthetic, `make_heldout.py`) | 2048 | 4096 | 85% / 15% / 0% | 74% | 0.99 | 0.11 K | 0 |
| H6 | 3072 | 6144 | 85% / 15% / 0% | 77% | 0.99 | 0.09 K | — |
| H8 (few strong interferers) | 2048 | 512 | 86% / 14% / 0% | 81% | 0.88 | 0.11 K | 0 |

**Findings.**
* **Every B/C/D-sized instance we have, public or synthetic, is tone-dominated and full-band** (85–96% of the energy
  in long tones, spectral spread 0.88–0.99). Short bursts carry ~0% of the energy, although the project description
  lists "long tones, short bursts, chirps" as B's sources: they are present but weak.
* The public B, C and D differ only in N and in the wanted signals; their interference composition is the same.
* Our synthetic H sets differ from the public ones in one way: much more chirped energy (74–81% vs 13%). Otherwise
  they resemble them, so they are not a new type (team decision 2026-11-23: no H sets in E21/E22 runs).
* Only A (N = 64) has concentrated interference (spectral spread 0.38): its few sources leave most of the band free,
  which is why its SDP is tight and every method reaches the certified optimum (D6).
* **So no decision so far was tested on burst-dominated, partial-band, spot-like or dominant-emitter inputs.** If
  hidden instances sit there, we do not know how the solver does.

**Real interference types (radar / RFI literature) and where they sit in this model.**

| class | real-world sources | in this model (τ, L, f, β, a, K) | covered by our instances? |
|---|---|---|---|
| Narrowband / CW interference (the most common RFI in SAR) | communication carriers, CW emitters | long L, fixed f | yes, as part of barrage |
| Spot jamming | jammer on one frequency | a few strong long tones in a narrow band | only A (N = 64) |
| Barrage jamming / broadband noise | wideband jammers, dense spectrum | many sources over the whole band | **yes: public B/C/D, H sets** |
| Partial-band, crowded with gaps | spectrum sharing; reserved bands (Aubry, De Maio et al. 2014) | full-band tones except free gaps | no |
| Pulsed / bursty | other pulsed radars, TDMA bursts | short L (4–32), many τ | no (bursts carry ~0% energy) |
| Frequency hopping | hopping radios / radars | short bursts at random f | no |
| Swept / chirp (LFM) | sweep jamming, FMCW "crossing" interferers, LFM radars | large \|β\|·L | partly (H sets: 74–81% chirped) |
| Dominant emitters | a few strong sources over a weak background | high dynamic range, few effective sources | only H8, mildly |

Sources: Aubry, De Maio, Piezzo, Farina, IEEE TAES 50(2), 2014 (course reference; spectrally crowded design);
Farina, NATO STO EN-SET-216-03 (cognitive radar waveform design); spot / sweep / barrage jamming
(https://en.wikipedia.org/wiki/Radar_jamming_and_deception); SAR RFI types, narrowband CW and chirp- /
sinusoidal-modulated wideband (MDPI Remote Sensing 16(6):1013, https://mdpi.com/2072-4292/16/6/1013; DIFNet,
https://arxiv.org/pdf/2403.02894); pulsed LFM RFI (https://arxiv.org/pdf/2509.08693); FMCW crossing / parallel
chirp interferers (TI SWRA662, https://ti.com/lit/pdf/SWRA662).

**Expected structure per type, and the path that could fit it (hypotheses, to test in E21a/E21b):**
* spot, dominant emitters: large quiet subspace, SDP close to tight → probably already near-optimal (like A);
* partial-band: structured quiet subspace (the gaps) → SDR multistart or time-frequency path starts;
* pulsed / hopping: interference local in time → x*'s non-optimality may be local → window LNS (closed by E15 only for
  tone-dominated inputs);
* swept: quiet regions along time-frequency diagonals → quiet-path (DP) starts;
* barrage: the current default (D21); `fit` at 6 s left (E20 per-type view).

**Next:** E21a (baseline profile) runs the current default on generated instances of each type and measures its gap
to the dual lower bound, to see where it is already near-optimal and where a special path could help. Any special
path must switch on only for a label no public instance gets, so the public results stay identical by construction.

## Baselines
Both start from `param.x0` and keep the best point. **Since v2 (2026-11-20) both iterate in complex64**: `A.astype(complex64)`
is made inside the timed call (~0.1 s at N=4096), the phases θ of GD stay in float64, and x and Ax are in complex64. The grader
re-evaluates the returned x in float64.
1. **GD on phases**: θ ← θ − t·∇f(θ) with ∇_θ f = (2/N) Im(conj(x) ⊙ Ax). Armijo backtracking (c1 = 1e-4, halve). The step is carried over between iterations and first doubled, so most iterations cost 1–2 matvecs.
2. **Power-method MM**: x ← phase((λ I − A)x), one matvec per iteration.
   - v2 fairness fix: λ = 1.01 × `eigsh(A, which="LA", tol=1e-3)` (`baselines.lam_max_upper`). Lanczos approaches λmax
     from below, and any λ ≥ λmax keeps λI − A PSD, so the MM step stays monotone. The default tol (machine precision)
     cost 0.8–1.4 s on D. Now it's 0.22 s on D_1 (vs 0.95 s exact), 0.06 s on B_1/C_1 (vs 0.20/0.24 s).
   - v2 bug fix: v1 offered x to `Best` *before* each update, so the last iterate was never recorded. Now the final x is
     evaluated (one extra matvec) and offered too.

### Checks (2026-11-20, Apple M4; work_process V1/V2)
- **Gradient** (`experiments/check_gradient.py`, A_1, central differences h=1e-6, at x0 + 5 random points): max relative
  error (max_n |g_n − fd_n| / max_n |fd_n|) is **1.2e-9 in complex128** and **2.1e-7 in complex64** (the baselines' precision,
  i.e. float32 rounding). The formula is correct.
- **λ estimate and monotonicity** (`experiments/check_power_monotone.py`, every iterate re-evaluated in float64 with the
  original A):

  | inst | λmax exact (time) | 1.01 × loose (time) | ≥ λmax? | iterates | f first → last | increases |
  |---|---|---|---|---|---|---|
  | A_1 | 27.7619 (0.00 s) | 28.0395 (0.01 s) | yes | 301 | 0.598 → −3.650098 | 90, max +2.1e-7 (rel 6e-8) |
  | A_2 | 24.7182 (0.00 s) | 24.9654 (0.00 s) | yes | 301 | 0.913 → −3.971316 | 106, max +1.5e-7 (rel 4e-8) |
  | B_1 | 13.9532 (0.20 s) | 14.0927 (0.06 s) | yes | 301 | 0.995 → 0.044334 | 0 |
  | C_1 | 10.0768 (0.24 s) | 10.1776 (0.06 s) | yes | 301 | 1.023 → 0.042712 | 0 |
  | D_1 | 13.2036 (0.95 s) | 13.3357 (0.22 s) | yes | 201 | 0.988 → 0.050429 | 0 |

  On A, the "increases" come only after convergence (f is constant to about 7 digits). They're float32 rounding of the iterate
  wobbling around the fixed point, at the 1e-7 level, far below the grader's 1e-4 tie tolerance. That isn't an MM failure: in exact
  arithmetic the step is monotone. On B/C/D (not converged, large decreases per step) there are zero increases.

Bench gotcha found (2026-11-20): the first solver call inside `bench.py` imported SciPy inside the timed window, which put GD at 5.42 s on A_1. Fixed by importing the solver modules before timing, as the grader does.

## Results: baselines v2 (bench.py, complex64 + power fixes, 2026-11-20, from x0, Apple M4; work_process D11/B1)
| inst | λmin (bound) | GD 5s | power 5s | GD 20s | power 20s | GD accepted iters 5s/20s | power iters 5s/20s |
|---|---|---|---|---|---|---|---|
| A_1 | -3.7278 | -3.65010 | -3.65010 | -3.65010 | -3.65010 | 128k/554k | 270k/1206k |
| A_2 | -3.9758 | -3.97132 | -3.97132 | -3.97132 | -3.97132 | 138k/613k | 278k/1238k |
| A_3 | -3.9259 | -3.86436 | -3.86436 | -3.86436 | -3.86436 | 144k/956k | 436k/1905k |
| B_1 | +0.0022 | +0.02203 | +0.02920 | +0.01695 | +0.01859 | 688/2963 | 992/8065 |
| B_2 | +0.0022 | +0.01912 | +0.02308 | +0.01599 | +0.01668 | 1233/5438 | 1830/10346 |
| B_3 | +0.0023 | +0.01889 | +0.02308 | +0.01650 | +0.01756 | 1285/5062 | 2469/9485 |
| C_1 | -0.0043 | +0.02141 | +0.02301 | +0.01714 | +0.01816 | 819/4738 | 2265/9966 |
| C_2 | -0.0072 | +0.01803 | +0.02059 | +0.01465 | +0.01585 | 1162/4570 | 2357/10061 |
| C_3 | -0.0055 | +0.01855 | +0.01938 | +0.01569 | +0.01609 | 1362/5758 | 2875/11473 |
| D_1 | +0.0019 | +0.02670 | +0.03444 | +0.01906 | +0.02042 | 225/738 | 464/2152 |
| D_2 | +0.0017 | +0.02308 | +0.02952 | +0.01723 | +0.02015 | 420/1497 | 731/2845 |
| D_3 | +0.0018 | +0.02198 | +0.02870 | +0.01801 | +0.02078 | 478/1064 | 729/2274 |

Plots: `code/results/objective_vs_time_{short,long}.png` (gap f − λmin, log scale). The v1 versions are kept as `*_v1_complex128.png`,
the raw data as `results/bench_v1_complex128.json`. `results/values.json` (from `make_values.py`) holds these v2 values.

**v1 → v2 change** (f relative to v1, B/C/D): GD −14…−39% at 5 s and −10…−25% at 20 s; power −16…−47% at 5 s and −15…−32% at 20 s.
The biggest gains are on D, where the power method also gets back ~0.7–1.2 s of `eigsh` time. Iterations per second went up
2–3.5×, which is more than complex64 alone (~2×) explains. v1 and v2 ran at different times, and the machine speed drifts
(the teammate measured 2–4× swings over minutes, work_process E2b), so the v1→v2 gain is not a clean measurement of complex64.
Comparisons are only valid within one session (see finding 4).
*Correction (2026-11-20):* an earlier version said that the v1 run "shared the machine with the stats job". That was wrong: the
stats job and the v1 bench ran one after the other. Only the first A-only smoke test overlapped with a stats job.

Findings (still valid with v2):
1. **Type A is solved in milliseconds by both baselines, and both give the same value** (identical to 7 digits; the 8th differs only
   from float32). Both go from x0 to the same local minimum. The remaining gap to λmin (0.08 / 0.004 / 0.06) is either a
   nonconvexity gap or a worse local min. **Resolved (work_process E4/D6):** 1010 starts and a dual
   certificate show that this point is the *global* optimum on A_1–A_3. The gap to λmin is the looseness of the eigenvalue bound. Every
   group will tie on A.
2. **On B/C/D nothing has converged after 20 s.** The curves are still going down, and the final values are 7–10× the λmin
   bound. These instances are **iteration-limited**: whoever makes each matvec more useful wins.
3. **GD still beats the fair power method on every B/C/D instance**, by 4–25% at 5 s and 2–15% at 20 s, even though the power
   method does about 2× more iterations. The MM step 1/λ with λ ≈ λmax ≈ 13 is far too conservative compared with the curvature
   that matters (~0.01–1). The gap shrank compared with v1, so part of v1's GD advantage was the `eigsh` cost.
4. Timing noise matters. When everything is iteration-limited, ±10–30% machine speed shows up directly in the value.
   **Compare solvers in the same session, back to back.**
5. GD occasionally returns at 4.55–4.60 s (target 4.50). The last Armijo trial starts just before the deadline. That's harmless (the grader limit is 5 s),
   but our own solver should budget the last iteration.

<details><summary>v1 results (complex128, default-tol eigsh, last power iterate not recorded): superseded</summary>

| inst | GD 5s | power 5s | GD 20s | power 20s |
|---|---|---|---|---|
| A_1 | -3.65010 | -3.65010 | -3.65010 | -3.65010 |
| A_2 | -3.97132 | -3.97132 | -3.97132 | -3.97132 |
| A_3 | -3.86436 | -3.86436 | -3.86436 | -3.86436 |
| B_1 | +0.02572 | +0.03456 | +0.01988 | +0.02376 |
| B_2 | +0.02469 | +0.03186 | +0.01888 | +0.01987 |
| B_3 | +0.02537 | +0.03252 | +0.01826 | +0.02224 |
| C_1 | +0.02744 | +0.03181 | +0.01941 | +0.02131 |
| C_2 | +0.02183 | +0.02761 | +0.01712 | +0.01932 |
| C_3 | +0.02438 | +0.02992 | +0.01843 | +0.01921 |
| D_1 | +0.03823 | +0.05462 | +0.02220 | +0.02778 |
| D_2 | +0.03640 | +0.05435 | +0.02308 | +0.02968 |
| D_3 | +0.03587 | +0.05445 | +0.02265 | +0.02800 |
</details>

## Official runs (`radar_package/test_solver.py`, v2 baselines, 2026-11-20, Apple M4; work_process G1)
Logs: `code/results/official_{gd,power}.log` (plain) and `official_{gd,power}_compare.log` (`--compare results/values.json`).
- **All 96 runs are "ok"**: 2 solvers × 12 instances × 2 runs × 2 invocations. Return times are 4.50–4.57 s (short) and
  18.00–18.07 s (long), against limits of 5 / 20 s.
- **Peak memory** (as reported, the child's lifetime peak RSS): A 237–412 MB (mostly the Python/NumPy/SciPy footprint;
  power-long is the largest because `Best.hist` grows to over 1M entries), B/C 442–444 MB, **D 1335 MB in both short and long**.
  A direct check (`ru_maxrss` after each phase, D_1) shows 54 MB after imports, **1334 MB right after `problem.load`**, and no
  increase after `run_power` or `run_gd` (5 s each). So the D peak is set by loading the instance (A complex128 268 MB +
  C 537 MB + temporaries while A is built), not by the solver. Our complex64 copy of A (134 MB) fits under that peak.
- `--compare` points against `values.json` (= bench v2 gd + power): GD 75.0 / 75.0 (short / long), power 41.7 / 41.7. On A everything
  ties (100), since all values agree far inside the 1e-4 tolerance.
- **Official vs. bench.py** (B–D; same code, run back to back): the median |difference| is 3% (GD) / 4% (power), but single runs differ
  by up to ~20%, in both directions. Differences over 10% in at least one of the two official invocations:

  | solver | inst | run | bench | official | official (--compare) |
  |---|---|---|---|---|---|
  | gd | B_1 | short | 0.02203 | 0.02001 (−9%) | 0.01966 (−11%) |
  | gd | C_1 | short | 0.02141 | 0.01925 (−10%) | 0.02030 (−5%) |
  | gd | D_2 | short | 0.02308 | 0.02581 (+12%) | 0.02523 (+9%) |
  | gd | D_2 | long | 0.01723 | 0.02026 (+18%) | 0.01822 (+6%) |
  | gd | D_3 | short | 0.02198 | 0.02516 (+14%) | 0.02521 (+15%) |
  | power | B_1 | short | 0.02920 | 0.02452 (−16%) | 0.02275 (−22%) |
  | power | C_3 | short | 0.01938 | 0.02265 (+17%) | 0.02304 (+19%) |
  | power | D_1 | short | 0.03444 | 0.03411 (−1%) | 0.02953 (−14%) |
  | power | D_2 | short | 0.02952 | 0.03172 (+7%) | 0.03570 (+21%) |
  | power | D_3 | short | 0.02870 | 0.03180 (+11%) | 0.02763 (−4%) |

  The algorithms are deterministic (fixed start x0), so the spread comes only from how many iterations fit in the time
  (laptop load, thermal state, OneDrive sync). It's largest in the short runs and on D, where few iterations are done.
  **Consequence:** a single run can't separate two solvers that are within ~10–20% of each other. For decisions we compare
  back to back in one session, ideally with repeats, or compare at a fixed number of matvecs.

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

## Results: model v0.1 (E7, bench.py, 2026-11-20, Windows laptop under memory pressure)
Mean (repeat 1 / repeat 2; repeat 2 ran the solvers in reverse order). Best mean of each row in bold. No run was late.

| inst | run | gd | spec_gd | v01_lbfgs | v01_summary | v01_cd_lbfgs | v01_cd | v01_gd |
|---|---|---|---|---|---|---|---|---|
| B_1 | short | 0.02104 (0.02099/0.02108) | 0.01705 (0.01682/0.01727) | 0.01435 (0.01432/0.01438) | **0.01419 (0.01418/0.01419)** | 0.01489 (0.01462/0.01516) | 0.01807 (0.01756/0.01857) | 0.01873 (0.01614/0.02132) |
| B_1 | long | 0.01646 (0.01630/0.01662) | 0.01429 (0.01431/0.01426) | 0.01374 (0.01374/0.01374) | **0.01359 (0.01344/0.01374)** | 0.01386 (0.01380/0.01392) | 0.01562 (0.01560/0.01565) | 0.01749 (0.01744/0.01754) |
| C_1 | short | 0.02091 (0.02080/0.02102) | 0.01767 (0.01808/0.01727) | **0.01384 (0.01351/0.01416)** | 0.01433 (0.01451/0.01414) | 0.01503 (0.01407/0.01599) | 0.01739 (0.01887/0.01592) | 0.01807 (0.01801/0.01814) |
| C_1 | long | 0.01767 (0.01768/0.01767) | 0.01267 (0.01267/0.01267) | **0.01202 (0.01202/0.01202)** | 0.01215 (0.01205/0.01225) | 0.01221 (0.01221/0.01222) | 0.01275 (0.01294/0.01256) | 0.01326 (0.01326/0.01326) |
| D_1 | short | 0.02656 (0.02733/0.02579) | 0.02627 (0.02650/0.02604) | **0.01381 (0.01393/0.01368)** | 0.01691 (0.01733/0.01649) | 0.01608 (0.01598/0.01617) | 0.01945 (0.01938/0.01951) | 0.02380 (0.02375/0.02384) |
| D_1 | long | 0.01789 (0.01784/0.01793) | 0.01484 (0.01481/0.01488) | **0.01216 (0.01217/0.01215)** | 0.01222 (0.01227/0.01217) | 0.01261 (0.01259/0.01262) | 0.01427 (0.01414/0.01440) | 0.01694 (0.01630/0.01759) |

GD evaluation counts (health check), repeat 1 / repeat 2: B_1 short 937/916, C_1 short 956/903, D_1 short 211/250,
D_1 long 965/942. Decision: D14 (default v01_lbfgs).

## Results: short vs long run (E8, 2026-11-20)
The full report, with 16 combinations, the f per instance, regret, rank and repeat spread for both runs, is in
`code/results/e8_run_length_report.md` (regenerate it with `python experiments/e8_run_length.py report`).
Summary in work_process.md E8.
* Same winner in both runs: spectral start + L-BFGS, init_frac 0.35 (D15).
* L-BFGS returns early in the long run on N = 2048 (O6).

## Results: O6 diagnosis (E9, 2026-11-20, Apple M4, idle, caffeinate)
Default `v01_lbfgs_spec`, max_time 20, then 5 s continuations from the returned x*. Gain = relative decrease of
the float64 f.

| inst / seed | returned | f* | gain complex128 | gain complex64 |
|---|---|---|---|---|
| B_1 / 0 | 6.40 s | 0.0134967 | 1.08e-2 | 2.6e-9 |
| B_1 / 1 | 8.31 s | 0.0134329 | 2.20e-3 | −3.7e-9 |
| C_1 / 0 | 7.15 s | 0.0121833 | 3.0e-5 | 1.5e-6 |
| C_1 / 1 | 6.89 s | 0.0119291 | 8.2e-6 | 1.2e-7 |

Stop cause: float32 f stops decreasing (scipy's ftol test with ftol = 0), then 20 one-iteration restarts.
complex128 L-BFGS itself stops after 1.4–3.0 s at ‖g‖ ≈ 2e-10. Per-call logs in `code/results/o6_diagnose.log`.

### Independent check with the Hessian (E9b, Apple M4, idle)
Same setup, 8 s continuations. The details are in `docs/O6_LBFGS_STALL_DIAGNOSIS.md`, and the logs in
`code/results/o6_hessian_check.log`.

| inst / seed | returned | f* | θ-Hessian λ_min / λ_max | gain, complex128 (L-BFGS = CD) |
|---|---|---|---|---|
| B_1 / 0 | 6.1 s | 0.0129469 | 6.4e-7 / 7.5e-3 | 1.3e-5 |
| C_1 / 0 | 6.0 s | 0.0116133 | 1.5e-6 / 5.9e-3 | 1.0e-5 |
| B_1 / 1 | 6.4 s | 0.0132591 | 5.1e-7 / 7.5e-3 | 1.6e-5 |
| C_1 / 1 | 5.9 s | 0.0115222 | 2.4e-7 / 5.8e-3 | 2.6e-5 |

* The θ-Hessian is positive definite, so x* is a flat local minimum, not a saddle point.
* Here complex128 gains almost nothing, against 0.2–1.1% on B_1 in E9: the gain depends on the basin.
* One memory-reset restart gained 2.3% (B_1 / 1).
* The spectral start used ~5.1 s of the long run, against a ~1.5–2 s plateau (E5).

## Results: leftover time (E10, 2026-11-20, Apple M4, idle, caffeinate)
Late runs: none. Runs with an exception: none.

### short run (5 s)

Mean f over repeats; in brackets the change against the default (negative = better); spread = (max - min) / mean over the repeats.

| instance | v01_lbfgs_spec | v01_spec_f64 | v01_spec_f64_starts | v01_spec_f64_perturb | default spread |
|---|---|---|---|---|---|
| B_1.npz | 0.013113 | 0.013215 (+0.78%) | 0.013078 (-0.26%) | 0.013081 (-0.25%) | 5.0% |
| B_2.npz | 0.013443 | 0.013439 (-0.03%) | 0.013271 (-1.28%) | 0.013367 (-0.56%) | 1.8% |
| B_3.npz | 0.013506 | 0.013503 (-0.02%) | 0.013432 (-0.55%) | 0.013503 (-0.02%) | 3.8% |
| C_1.npz | 0.012011 | 0.011889 (-1.02%) | 0.011529 (-4.01%) | 0.011860 (-1.26%) | 2.6% |
| C_2.npz | 0.009887 | 0.009072 (-8.24%) | 0.009000 (-8.97%) | 0.009575 (-3.15%) | 20.1% |
| C_3.npz | 0.009432 | 0.009356 (-0.81%) | 0.009356 (-0.81%) | 0.009356 (-0.81%) | 14.8% |
| D_1.npz | 0.011797 | 0.011712 (-0.73%) | 0.011600 (-1.68%) | 0.011811 (+0.12%) | 2.3% |
| D_2.npz | 0.012421 | 0.012209 (-1.70%) | 0.012138 (-2.27%) | 0.012149 (-2.19%) | 3.9% |
| D_3.npz | 0.012091 | 0.012049 (-0.35%) | 0.012220 (+1.06%) | 0.012157 (+0.55%) | 0.9% |

| configuration | mean change vs default | better / tie / worse (instances) |
|---|---|---|
| v01_spec_f64 | -1.35% | 8 / 0 / 1 |
| v01_spec_f64_starts | -2.09% | 8 / 0 / 1 |
| v01_spec_f64_perturb | -0.84% | 7 / 0 / 2 |

Return times and exploration (mean over instances of each type):

| type | configuration | time | complex64 stall at | explore runs |
|---|---|---|---|---|
| B | v01_lbfgs_spec | 3.3 s | - | 0.0 |
| B | v01_spec_f64 | 4.2 s | 2.8 s (9/9) | 0.0 |
| B | v01_spec_f64_starts | 4.5 s | 2.9 s (9/9) | 0.3 |
| B | v01_spec_f64_perturb | 4.5 s | 2.9 s (9/9) | 0.4 |
| C | v01_lbfgs_spec | 2.8 s | - | 0.0 |
| C | v01_spec_f64 | 4.2 s | 2.5 s (9/9) | 0.0 |
| C | v01_spec_f64_starts | 4.5 s | 2.6 s (9/9) | 0.6 |
| C | v01_spec_f64_perturb | 4.5 s | 2.6 s (9/9) | 0.7 |
| D | v01_lbfgs_spec | 4.5 s | - | 0.0 |
| D | v01_spec_f64 | 4.5 s | - | 0.0 |
| D | v01_spec_f64_starts | 4.5 s | - | 0.0 |
| D | v01_spec_f64_perturb | 4.5 s | - | 0.0 |

### long run (20 s)

Mean f over repeats; in brackets the change against the default (negative = better); spread = (max - min) / mean over the repeats.

| instance | v01_lbfgs_spec | v01_spec_f64 | v01_spec_f64_starts | v01_spec_f64_perturb | default spread |
|---|---|---|---|---|---|
| B_1.npz | 0.013524 | 0.013154 (-2.74%) | 0.013106 (-3.09%) | 0.012996 (-3.90%) | 2.5% |
| B_2.npz | 0.013316 | 0.013227 (-0.67%) | 0.013051 (-1.99%) | 0.013099 (-1.63%) | 1.7% |
| B_3.npz | 0.013482 | 0.013394 (-0.65%) | 0.013114 (-2.73%) | 0.013065 (-3.09%) | 3.5% |
| C_1.npz | 0.011916 | 0.011868 (-0.40%) | 0.011113 (-6.74%) | 0.011441 (-3.98%) | 6.2% |
| C_2.npz | 0.009205 | 0.009061 (-1.57%) | 0.008625 (-6.30%) | 0.008713 (-5.35%) | 11.9% |
| C_3.npz | 0.009705 | 0.009705 (-0.00%) | 0.008878 (-8.53%) | 0.009082 (-6.42%) | 12.7% |
| D_1.npz | 0.011353 | 0.011276 (-0.68%) | 0.011285 (-0.61%) | 0.011290 (-0.56%) | 1.3% |
| D_2.npz | 0.011672 | 0.011649 (-0.19%) | 0.011629 (-0.37%) | 0.011598 (-0.64%) | 2.5% |
| D_3.npz | 0.011753 | 0.011697 (-0.47%) | 0.011710 (-0.36%) | 0.011710 (-0.37%) | 4.2% |

| configuration | mean change vs default | better / tie / worse (instances) |
|---|---|---|
| v01_spec_f64 | -0.82% | 8 / 1 / 0 |
| v01_spec_f64_starts | -3.41% | 9 / 0 / 0 |
| v01_spec_f64_perturb | -2.88% | 9 / 0 / 0 |

Return times and exploration (mean over instances of each type):

| type | configuration | time | complex64 stall at | explore runs |
|---|---|---|---|---|
| B | v01_lbfgs_spec | 7.0 s | - | 0.0 |
| B | v01_spec_f64 | 8.9 s | 6.6 s (9/9) | 0.0 |
| B | v01_spec_f64_starts | 18.0 s | 6.7 s (9/9) | 3.6 |
| B | v01_spec_f64_perturb | 17.9 s | 6.5 s (9/9) | 5.2 |
| C | v01_lbfgs_spec | 6.6 s | - | 0.0 |
| C | v01_spec_f64 | 7.7 s | 6.3 s (9/9) | 0.0 |
| C | v01_spec_f64_starts | 18.0 s | 6.2 s (9/9) | 4.6 |
| C | v01_spec_f64_perturb | 18.0 s | 6.2 s (9/9) | 7.1 |
| D | v01_lbfgs_spec | 12.4 s | - | 0.0 |
| D | v01_spec_f64 | 17.8 s | 11.1 s (9/9) | 0.0 |
| D | v01_spec_f64_starts | 18.0 s | 11.5 s (9/9) | 0.3 |
| D | v01_spec_f64_perturb | 18.0 s | 11.3 s (9/9) | 0.4 |

## Results: regimes and synthetic mixed instances (E13, 2026-11-20, Apple M4, idle, caffeinate)
Configurations: d15 = v02_lbfgs_spec (default), d17 = v02_spec_f64_starts (proposed), reg = regime.run_regime (d17 + SDR multistart / perturb once the starts list is used up), reg_cap = reg with the spectral start capped at 200 block products. Mixes from `experiments/mixed_instances.py`: AB/AB1 N=64 crowded (seeds 0/1), AC N=64 crowded + strong wanted, BA N=2048 crowded + strong wanted, CD N=4096 crowded + 16 weak wanted. At N >= 2048 reg never reached its new stage, so reg vs d17 there is seed noise. Analysis: work_process.md E13.

Late runs: 0. Rows: 240.

### short run (5 s)

Mean f over repeats; in brackets the change against d15 (negative = better); spread of d15 = (max - min) / |mean|.

| instance | d15 | d17 | reg | reg_cap | d15 spread |
|---|---|---|---|---|---|
| A_1 | -3.650098 | -3.650098 (+0.00%) | -3.650098 (-0.00%) | -3.650098 (-0.00%) | 0.0% |
| AB | 0.014513 | 0.012648 (-12.85%) | 0.012595 (-13.22%) | 0.012595 (-13.22%) | 0.0% |
| AB1 | 0.021554 | 0.018121 (-15.93%) | 0.017290 (-19.78%) | 0.017290 (-19.78%) | 0.0% |
| AC | -3.307366 | -3.307366 (+0.00%) | -3.307366 (+0.00%) | -3.307366 (+0.00%) | 0.0% |
| B_1 | 0.013141 | 0.013079 (-0.47%) | 0.013061 (-0.60%) | 0.013284 (+1.09%) | 5.0% |
| B_2 | 0.013429 | 0.013242 (-1.39%) | 0.013510 (+0.60%) | 0.013339 (-0.67%) | 2.2% |
| B_3 | 0.013524 | 0.013189 (-2.48%) | 0.013550 (+0.19%) | 0.013970 (+3.30%) | 3.8% |
| C_1 | 0.011882 | 0.011882 (-0.00%) | 0.011940 (+0.49%) | 0.013711 (+15.40%) | 0.9% |
| C_2 | 0.010142 | 0.008352 (-17.65%) | 0.008820 (-13.03%) | 0.012594 (+24.18%) | 3.8% |
| C_3 | 0.009273 | 0.009079 (-2.09%) | 0.008790 (-5.21%) | 0.010549 (+13.76%) | 2.3% |
| BA | -3.437850 | -3.437850 (-0.00%) | -3.437850 (-0.00%) | -3.437850 (-0.00%) | 0.0% |
| D_1 | 0.012525 | 0.012324 (-1.61%) | 0.012224 (-2.40%) | 0.012276 (-1.98%) | 2.1% |
| D_2 | 0.012479 | 0.012742 (+2.11%) | 0.012588 (+0.88%) | 0.012508 (+0.23%) | 0.8% |
| D_3 | 0.012433 | 0.012519 (+0.70%) | 0.012712 (+2.25%) | 0.012848 (+3.34%) | 0.8% |
| CD | -0.002499 | -0.002999 (-19.98%) | -0.002027 (+18.88%) | -0.002408 (+3.64%) | 1.6% |

| configuration | mean change vs d15, public B/C/D | mean change vs d15, mixes | better / tie / worse (all, tie = within 0.01%) |
|---|---|---|---|
| d17 | -2.54% | -9.75% | 9 / 4 / 2 |
| reg | -1.87% | -2.82% | 6 / 3 / 6 |
| reg_cap | +6.52% | -5.87% | 4 / 3 / 8 |

### long run (20 s)

Mean f over repeats; in brackets the change against d15 (negative = better); spread of d15 = (max - min) / |mean|.

| instance | d15 | d17 | reg | reg_cap | d15 spread |
|---|---|---|---|---|---|
| A_1 | -3.650098 | -3.650098 (+0.00%) | -3.650098 (-0.00%) | -3.650098 (-0.00%) | 0.0% |
| AB | 0.014513 | 0.012648 (-12.85%) | 0.012595 (-13.22%) | 0.012595 (-13.22%) | 0.0% |
| AB1 | 0.021554 | 0.018121 (-15.93%) | 0.017290 (-19.78%) | 0.017290 (-19.78%) | 0.0% |
| AC | -3.307366 | -3.307366 (+0.00%) | -3.307366 (+0.00%) | -3.307366 (+0.00%) | 0.0% |
| B_1 | 0.013241 | 0.013009 (-1.75%) | 0.012698 (-4.10%) | 0.013376 (+1.02%) | 0.2% |
| B_2 | 0.013348 | 0.012948 (-3.00%) | 0.013150 (-1.49%) | 0.013698 (+2.62%) | 4.1% |
| B_3 | 0.013510 | 0.013133 (-2.80%) | 0.013233 (-2.06%) | 0.013430 (-0.59%) | 3.5% |
| C_1 | 0.012497 | 0.011100 (-11.18%) | 0.011061 (-11.50%) | 0.013418 (+7.37%) | 7.5% |
| C_2 | 0.009080 | 0.008664 (-4.58%) | 0.008706 (-4.12%) | 0.011119 (+22.46%) | 7.7% |
| C_3 | 0.008887 | 0.009055 (+1.88%) | 0.009033 (+1.64%) | 0.011538 (+29.82%) | 3.2% |
| BA | -3.437850 | -3.437850 (-0.00%) | -3.437850 (-0.00%) | -3.437850 (-0.00%) | 0.0% |
| D_1 | 0.011381 | 0.011340 (-0.36%) | 0.011388 (+0.07%) | 0.011472 (+0.80%) | 2.8% |
| D_2 | 0.011802 | 0.011749 (-0.45%) | 0.011903 (+0.86%) | 0.012066 (+2.23%) | 2.8% |
| D_3 | 0.011707 | 0.011681 (-0.22%) | 0.011999 (+2.49%) | 0.012053 (+2.96%) | 1.2% |
| CD | -0.004945 | -0.004943 (+0.05%) | -0.004848 (+1.96%) | -0.004841 (+2.11%) | 5.8% |

| configuration | mean change vs d15, public B/C/D | mean change vs d15, mixes | better / tie / worse (all, tie = within 0.01%) |
|---|---|---|---|
| d17 | -2.50% | -5.74% | 10 / 3 / 2 |
| reg | -2.02% | -6.21% | 7 / 3 / 5 |
| reg_cap | +7.63% | -6.18% | 3 / 3 / 9 |

## Results: held-out check of D19 (E14, 2026-11-20, Apple M4, idle, caffeinate)
12 new synthetic instances (`mixed_instances.HELDOUT`), 3 seeds, rule fixed before the run (work_process.md E14). H05 has f ~ 1e-7 for every configuration, so its relative changes are meaningless; without it D19 is -6.1% / -6.3% vs D17 and -18% vs D15.

Rows: 216. Late: 0. Errors: 0.

### short run: d19 against d17

| instance | N | d15 | d17 | d19 | d19 vs d17 | d19 stages (seed 0) |
|---|---|---|---|---|---|---|
| H01 | 64 | 0.022928 | 0.020843 | 0.019217 | -7.80% | starts:13 sdr:368 |
| H02 | 64 | 0.023260 | 0.022962 | 0.022149 | -3.54% | starts:13 sdr:392 |
| H03 | 64 | 0.015289 | 0.010640 | 0.010231 | -3.84% | starts:13 sdr:317 |
| H04 | 64 | 0.018146 | 0.005712 | 0.005712 | +0.00% | starts:13 sdr:397 |
| H05 | 64 | 0.000000 | 0.000000 | 0.000000 | -46.79% | starts:13 sdr:596 |
| H06 | 64 | -0.054279 | -0.054279 | -0.054279 | +0.00% | starts:13 sdr:206 |
| H07 | 128 | 0.020897 | 0.020018 | 0.016974 | -15.21% | starts:13 sdr:210 |
| H08 | 256 | 0.015567 | 0.014849 | 0.013482 | -9.21% | starts:13 perturb:132 |
| H09 | 512 | 0.009471 | 0.009353 | 0.009116 | -2.53% | starts:13 perturb:33 |
| H10 | 1024 | 0.007980 | 0.007693 | 0.007690 | -0.05% | starts:8 |
| H11 | 2048 | 0.005399 | 0.005384 | 0.005365 | -0.37% |  |
| H12 | 64 | 0.002424 | 0.002038 | 0.001550 | -23.98% | starts:13 sdr:114 |

Mean change -9.44%; better / tie / worse: 10 / 2 / 0; worst +0.00%.

### long run: d19 against d17

| instance | N | d15 | d17 | d19 | d19 vs d17 | d19 stages (seed 0) |
|---|---|---|---|---|---|---|
| H01 | 64 | 0.022928 | 0.020843 | 0.019217 | -7.80% | starts:13 sdr:1794 |
| H02 | 64 | 0.023260 | 0.022962 | 0.022149 | -3.54% | starts:13 sdr:1889 |
| H03 | 64 | 0.015289 | 0.010640 | 0.010231 | -3.84% | starts:13 sdr:1524 |
| H04 | 64 | 0.018146 | 0.005712 | 0.005712 | +0.00% | starts:13 sdr:1954 |
| H05 | 64 | 0.000000 | 0.000000 | 0.000000 | -70.73% | starts:13 sdr:2549 |
| H06 | 64 | -0.054279 | -0.054279 | -0.054279 | -0.00% | starts:13 sdr:1035 |
| H07 | 128 | 0.020897 | 0.020018 | 0.016962 | -15.27% | starts:13 sdr:1037 |
| H08 | 256 | 0.015567 | 0.014849 | 0.013621 | -8.27% | starts:13 sdr:438 |
| H09 | 512 | 0.009471 | 0.009353 | 0.009344 | -0.09% | starts:13 sdr:130 |
| H10 | 1024 | 0.007980 | 0.007654 | 0.007568 | -1.12% | starts:13 perturb:18 |
| H11 | 2048 | 0.005396 | 0.005292 | 0.005274 | -0.34% | starts:2 |
| H12 | 64 | 0.002424 | 0.002038 | 0.001459 | -28.42% | starts:13 sdr:574 |

Mean change -11.62%; better / tie / worse: 10 / 2 / 0; worst +0.00%.

### short run: d19 against d15

| instance | N | d15 | d17 | d19 | d19 vs d15 | d19 stages (seed 0) |
|---|---|---|---|---|---|---|
| H01 | 64 | 0.022928 | 0.020843 | 0.019217 | -16.18% | starts:13 sdr:368 |
| H02 | 64 | 0.023260 | 0.022962 | 0.022149 | -4.77% | starts:13 sdr:392 |
| H03 | 64 | 0.015289 | 0.010640 | 0.010231 | -33.08% | starts:13 sdr:317 |
| H04 | 64 | 0.018146 | 0.005712 | 0.005712 | -68.52% | starts:13 sdr:397 |
| H05 | 64 | 0.000000 | 0.000000 | 0.000000 | -86.44% | starts:13 sdr:596 |
| H06 | 64 | -0.054279 | -0.054279 | -0.054279 | -0.00% | starts:13 sdr:206 |
| H07 | 128 | 0.020897 | 0.020018 | 0.016974 | -18.77% | starts:13 sdr:210 |
| H08 | 256 | 0.015567 | 0.014849 | 0.013482 | -13.40% | starts:13 perturb:132 |
| H09 | 512 | 0.009471 | 0.009353 | 0.009116 | -3.76% | starts:13 perturb:33 |
| H10 | 1024 | 0.007980 | 0.007693 | 0.007690 | -3.63% | starts:8 |
| H11 | 2048 | 0.005399 | 0.005384 | 0.005365 | -0.64% |  |
| H12 | 64 | 0.002424 | 0.002038 | 0.001550 | -36.06% | starts:13 sdr:114 |

Mean change -23.77%; better / tie / worse: 11 / 1 / 0; worst +0.00%.

### long run: d19 against d15

| instance | N | d15 | d17 | d19 | d19 vs d15 | d19 stages (seed 0) |
|---|---|---|---|---|---|---|
| H01 | 64 | 0.022928 | 0.020843 | 0.019217 | -16.18% | starts:13 sdr:1794 |
| H02 | 64 | 0.023260 | 0.022962 | 0.022149 | -4.77% | starts:13 sdr:1889 |
| H03 | 64 | 0.015289 | 0.010640 | 0.010231 | -33.08% | starts:13 sdr:1524 |
| H04 | 64 | 0.018146 | 0.005712 | 0.005712 | -68.52% | starts:13 sdr:1954 |
| H05 | 64 | 0.000000 | 0.000000 | 0.000000 | -92.54% | starts:13 sdr:2549 |
| H06 | 64 | -0.054279 | -0.054279 | -0.054279 | -0.00% | starts:13 sdr:1035 |
| H07 | 128 | 0.020897 | 0.020018 | 0.016962 | -18.83% | starts:13 sdr:1037 |
| H08 | 256 | 0.015567 | 0.014849 | 0.013621 | -12.51% | starts:13 sdr:438 |
| H09 | 512 | 0.009471 | 0.009353 | 0.009344 | -1.34% | starts:13 sdr:130 |
| H10 | 1024 | 0.007980 | 0.007654 | 0.007568 | -5.16% | starts:13 perturb:18 |
| H11 | 2048 | 0.005396 | 0.005292 | 0.005274 | -2.25% | starts:2 |
| H12 | 64 | 0.002424 | 0.002038 | 0.001459 | -39.80% | starts:13 sdr:574 |

Mean change -24.58%; better / tie / worse: 11 / 1 / 0; worst +0.00%.

### Decision rule (work_process.md E14)

* d19 vs d17: R1 pass, R2 pass, R3 pass, R4 pass -> **adopt**
* d19 vs d15: R1 pass, R2 pass, R3 pass -> **adopt**

## Results: L-BFGS memory (E17, 2026-11-21, WIN-I5-120U, idle, kept awake)
Full D19 runs, m ∈ {10, 20, 40, 80}, 9 public B/C/D + H1–H8, 3 seeds, both runs, 408 runs, 0 late. The summary
table is in `work_process.md` E17; the per-instance tables are in `code/results/e17_report{,_public,_synthetic}.md`.
* No m qualifies in either run; m = 10 stays. The signs flip between runs and per instance; the per-seed spread
  of g is 6–13%, larger than any mean.
* Median time per evaluation (this laptop): short 2.39 / 2.17 / 2.47 / 2.70 ms and long 2.33 / 2.50 / 2.54 /
  3.09 ms for m = 10 / 20 / 40 / 80; m = 80 makes ~16–18% fewer evaluations.

## Results: E20 per input type (exploratory view, 2026-11-23, WIN-I5-120U)
Mean gain over relax_spec on each arm's affected points, SE in brackets, points better / worse (> ±0.1%). The type
is the instance's construction (B_1–3, H1, H2 = B; C_1–3, H3 = C; D_1–3, H4, G1 = D; H5, G2 = C + D; H6 = mid N
3072, J = 8; H7 = A + B, strong chirp; H8 = B with few strong interferers). **Analysis only: the solver never sees the
type** (decisions stay by mechanism and measured features). 42 cells, so ~2 can pass 2 SE by chance: hypotheses,
not results. A/A noise per type: ≤ 0.17% in every cell.

| type | points | sweep 3 s | fit 3 s | sweep+fit 3 s | sweep 6 s | fit 6 s | sweep+fit 6 s |
|---|---|---|---|---|---|---|---|
| B (5 inst.) | 15 | −0.46% (0.33) 3/7 | not affected | −0.44% (0.33) 4/6 | −0.03% (0.46) 7/4 | **+0.64% (0.40) 4/1** (8 pts) | +0.00% (0.48) 8/4 |
| C (4 inst.) | 12 | +0.42% (0.66) 6/4 | not affected | +0.43% (0.66) 6/4 | +0.56% (0.47) 6/4 | **+0.77% (0.38) 4/0** (11 pts) | +0.60% (0.47) 6/4 |
| D (5 inst.) | 15 | +0.00% 0/0 | +0.00% 0/0 | +0.00% 0/0 | −0.02% (0.10) 2/2 | −0.04% (0.09) 1/2 | **+0.23% (0.11) 5/1** |
| C + D (H5, G2) | 6 | +0.00% 0/0 | +0.24% (0.24) 1/0 | +1.26% (1.26) 1/0 | −0.09% (0.16) 1/2 | −0.09% (0.14) 1/2 | −0.20% (0.32) 2/2 |
| mid N 3072 (H6) | 3 | +0.84% (0.97) 1/1 | **+1.42% (0.41) 3/0** | **+2.16% (1.02) 3/0** | +0.91% (0.85) 2/0 | not affected | +0.88% (0.86) 1/0 |
| A + B (H7) | 3 | tie | tie | tie | tie | tie | tie |
| B, few strong (H8) | 3 | tie | not affected | tie | tie | not affected | tie |

Reading (hypotheses for a later pre-registered test, queue item 3b):
* **fit helps B- and C-like instances at 6 s** (+0.64%, +0.77%; 8 of 9 changed points better) and H6 at 3 s, but
  **not D**, the type it was designed for: at N = 4096 one round fits either way and the polish rarely beats x*.
* **sweep is type-dependent:** it hurts B at 3 s (3 better / 7 worse) and leans positive on C and H6, all within ~1 SE.
* **Solved types tie:** A + B (strong wanted chirp) and H8.
* On this machine relax_spec runs only where ≥ 3 s are left, i.e. N ≤ 3072 (B/C-like); D never has leftover time
  (E18/E18b), so a D-only gain would not reach the score here.

## Results: E21a baseline profile of the default per input type (2026-11-23, WIN-I5-120U)
The default (D21 on D19) on each generated input type (`experiments/regime_instances.py`; T1 = public B_1, B_2),
N = 2048, 2 instances × 2 seeds, A/A arm, 60 s reference per instance (`work_process.md` E21a). Medians:

| type | label | short: regret / spread / A/A | long: regret / spread / A/A | default's path (long), time left | λ_max (k = 0) | eig < 1e-3 |
|---|---|---|---|---|---|---|
| T1 barrage (public B_1, B_2) | barrage | 8.4% / 1.8% / +0.8% | 3.9% / 3.7% / −0.4% | relax_spec, 8.5 s | 14 | 0% |
| T2 partial-band | partial-band | **23.4%** / 3.6% / −0.5% | **6.8% / 6.9%** / +1.4% | relax_spec, 9.5 s | 8.4 | 13% |
| T3 spot | spot | 5.0% / 0.2% / +0.0% | 2.4% / 0.3% / +0.0% | **iteration-limited**, 0 s | **583** | 16% |
| T4 pulsed | pulsed | 8.4% / 3.8% / −0.0% | 2.6% / 1.1% / −0.2% | relax_spec, 10.5 s | – | – |
| T5 swept | swept | 3.4% / 2.7% / −0.9% | 1.8% / 2.1% / +0.3% | relax_spec, 10.8 s | – | – |
| T6 dominant | dominant | **58.2%** / 4.3% / −0.1% | **50.0%** / 1.5% / +0.0% | **iteration-limited**, 0 s | **702** | 0% |
| T7 mixed | mixed | 12.0% / 4.2% / +2.0% | 1.1% / 1.9% / −0.9% | relax_spec, 9.9 s | – | – |

* **Strong-source types (T6 dominant, T3 spot) are ill-conditioned** (λ_max 40–50× B's) and iteration-limited at
  N = 2048: the default is up to 58% above the best known on T6. A conditioning lever (queue item 6) fits them.
* **T2 partial-band is the most multi-basin type** (spread up to 6.9%), with an exact null space from its gaps.
* T4, T5, T7 behave like B in the long run.

## Results: E21b alternative paths per input type (2026-11-24, WIN-I5-120U)
Mean gain over the default on each arm's affected points (✓ = candidate by the pre-registered rule; regret = W0's
distance to the best known f). E21a's instances, seeds 2–3; `work_process.md` E21b.

| type | run | W0 regret | A/A | W2 sdr | W4 tf starts | W5 start 0.15 | W6 relax+fit | W7 jacobi |
|---|---|---|---|---|---|---|---|---|
| T1 barrage (public B) | 5 s | 9.0% | −0.0% | n/a | −1.42% | −0.75% | n/a | −0.32% |
| T1 barrage (public B) | 20 s | 4.5% | +0.3% | −3.47% | +0.76% | +0.34% | +0.10% | −0.01% |
| T2 partial-band | 5 s | 23.4% | −1.5% | +2.65% (n 3) | −5.98% (worst −49%) | −3.52% | n/a | +0.57% |
| T2 partial-band | 20 s | 14.0% | +0.0% | −8.84% | +11.35% (SE 6.0) | **+3.79% ✓** | +0.34% | +0.04% |
| T3 spot | 5 s | 5.7% | +0.2% | n/a | **+4.14% ✓** | **+0.56% ✓** | n/a | +0.08% |
| T3 spot | 20 s | 2.8% | +0.0% | n/a | **+2.28% ✓** | +0.26% | n/a | −0.07% |
| T6 dominant | 5 s | 59.6% | +0.9% | n/a | **+31.30% ✓** | −1.55% | n/a | −0.98% |
| T6 dominant | 20 s | 49.0% | −1.2% | n/a | **+31.18% ✓** | −0.72% | n/a | −0.91% |

* **Quiet-path starts (W4) fix the strong-source types:** T6 regret 49–60% → 11–18%, T3 2.8–5.7% → 0.6–1.7%. The
  DP path through the free time-frequency cells avoids the strong tones directly. Not for public B (slightly worse
  short) or T2 (erratic): it needs the regime label.
* The Jacobi preconditioner does nothing (A's diagonal is nearly uniform; the ill-conditioning is in frequency).

## Results: E22 confirmation of the input-type switch (2026-11-24, WIN-I5-120U)
Switch "label dominant or spot → tone + quiet-path starts" vs the default, on 8 fresh instances (never used before),
default run twice as the A/A control; `work_process.md` E22, D22.

| instance (fresh) | label | 5 s: gain | 20 s: gain | A/A 5 s / 20 s |
|---|---|---|---|---|
| T3 spot N = 2048 k2 / k3 / k4 | spot | +2.48% / +5.47% / +1.55% | +1.36% / +2.70% / +0.88% | ≤ ±0.5% |
| T6 dominant N = 2048 k2 | spot | +0.82% | −1.93% | −3.61% / −0.40% |
| T6 dominant N = 2048 k3 / k4 | dominant | +5.09% / **+39.66%** | +7.95% / **+35.68%** | −1.9 to −4.6% / −1.6 to −2.4% |
| T6 dominant N = 4096 k6 / k7 | dominant | +1.21% / **+19.86%** | −1.89% / +3.95% | +5.33%, +1.29% / +4.06%, −0.39% |

Pooled: +9.52% (5 s) and +6.09% (20 s) on the switched points; both runs pass → **D22 adopted**. Public instances are
labeled barrage / solved-wanted, so the switch never fires on them.

## Results: start budget (E25, numbered E12 before the merge with upstream's E12; 2026-11-20, Apple M4, idle, caffeinate)
`v01_lbfgs_spec` (D15) with the start at 0.35, or capped at 2 / 1 / 0.5 s. 9 B/C/D, both runs, 3 repeats. Mean
grader f, with the change against 0.35 in brackets. Full report: `code/results/e12_init_budget_report.md`.

| long run | 0.35 (5.1 s) | cap 2 s | cap 1 s | cap 0.5 s | 0.35 spread |
|---|---|---|---|---|---|
| B_1 | 0.013449 | 0.013349 (−0.74%) | 0.013208 (−1.80%) | 0.013249 (−1.49%) | 3.7% |
| B_2 | 0.013485 | 0.013437 (−0.36%) | 0.013247 (−1.77%) | 0.013189 (−2.20%) | 3.2% |
| B_3 | 0.013526 | 0.013419 (−0.79%) | 0.013494 (−0.23%) | 0.013234 (−2.16%) | 1.7% |
| C_1 | 0.011836 | 0.011486 (−2.96%) | 0.011569 (−2.25%) | 0.011496 (−2.87%) | 6.5% |
| C_2 | 0.009454 | 0.008748 (−7.47%) | 0.009175 (−2.95%) | 0.009043 (−4.35%) | 13.9% |
| C_3 | 0.009607 | 0.008886 (−7.51%) | 0.009217 (−4.06%) | 0.009319 (−3.00%) | 11.8% |
| D_1 | 0.011424 | 0.011308 (−1.02%) | 0.011456 (+0.28%) | 0.011940 (+4.52%) | 5.5% |
| D_2 | 0.011801 | 0.011835 (+0.29%) | 0.011900 (+0.84%) | 0.012114 (+2.65%) | 2.8% |
| D_3 | 0.011717 | 0.011695 (−0.19%) | 0.011811 (+0.80%) | 0.012247 (+4.52%) | 2.8% |
| mean | | −2.30% | −1.24% | −0.49% | |

Short run: cap 2 s is the same as 0.35, since 1.6 s > the 1.3 s actually used. Cap 1 s is −0.54% and cap 0.5 s is
+0.43%, the latter carried by D (+3.2% to +4.3%).

* The start's f is flat in its time: 0.195–0.204 on B/C from 0.4 s to 5.1 s.
* The start's f does not predict the final f (mean Spearman −0.02).
* L-BFGS ends after ~1 s (B/C) or ~6–7 s (D) whatever the budget, so the freed time becomes idle time: 15–17 s
  of 18 s on B/C with a cap.
* The paired sign test for cap 2 is 18/9 (p ≈ 0.12), which is not significant.

## Results: E23 threshold sensitivity of the input-type switch (2026-11-27, WIN-I5-120U)
Gain of forcing the quiet-path start over D21 along two generated gradients (2 fresh instances × 2 seeds per level;
`work_process.md` E23):

| gradient level | median n_eff / spread_f | label | 5 s: gain (SE) | verdict | 20 s: gain (SE) | verdict |
|---|---|---|---|---|---|---|
| dominance L0 (strong share 5%) | n_eff 548 | barrage | −14.5% (14.0) [−38%, +9%] | no clear | −2.4% (3.4) | no clear |
| dominance L1 (15%) | n_eff 101 | barrage | **−11.6% (1.3)** | **harmful** | −21.5% (13.8) [−6%, −37%] | no clear |
| dominance L2 (30%) | n_eff 25.7 | dominant | **+24.3% (5.4)** | beneficial | **+28.5% (5.0)** | beneficial |
| dominance L3 (45%) | n_eff 8.5 | dominant | **+15.2% (1.5)** | beneficial | +2.8% (1.7) | no clear |
| dominance L4 (65%) | n_eff 7.7 | dominant | **+24.2% (3.6)** | beneficial | **+20.3% (4.6)** | beneficial |
| concentration L0 (band 0.75) | spread_f 0.93 | partial-band | −22.7% (15.3) [−49%, +4%] | no clear | −23.1% (16.1) [−51%, +5%] | no clear |
| concentration L1 (0.50) | spread_f 0.83 | partial-band | +3.1% (0.4) | beneficial | +1.4% (0.2) | beneficial |
| concentration L2 (0.35) | spread_f 0.75 | partial-band | −0.3% (0.1) | no clear | −0.1% (0.1) | no clear |
| concentration L3 (0.20) | spread_f 0.62 | partial-band | −0.0% | no clear | −0.0% | no clear |
| concentration L4 (0.10) | spread_f 0.47 | spot | −0.0% | no clear | −0.0% | no clear |

* **Dominance threshold 50 confirmed by the crossover** (between n_eff 26 and 101); the rule's 20 s proposal (8.1)
  rests on one underpowered level and was not adopted.
* **Spectral concentration alone has no effect** (both starts reach the same point); the path is risky on broad
  inputs (single instances −38% / −49%), so it must stay label-gated.

## Results: final run of the submitted solver (FR, 2026-11-27, M4PRO, idle, kept awake)
`code/solver.py` on 12 public + 71 generated instances, both runs, grader's runner (`work_process.md` FR):
166/166 `ok`, latest 4.50 s / 18.00 s, peak 1.8 GB. Full table (f short, f long, f(x0) per instance):
`code/results/final_run_report.md`. By input label (analysis view):

| label | instances | 20 s vs 5 s (mean) | 20 s ended higher |
|---|---|---|---|
| barrage | 22 | +4.49% | C_3 −0.18%, D_1 −0.47%, H09 −2.83% |
| swept | 9 | +5.73% | none |
| mixed | 2 | +9.67% | none |
| pulsed | 2 | +5.64% | none |
| partial-band | 10 | +2.99% | none |
| dominant | 19 | +1.32% | H07 −0.07% |
| spot | 11 | +0.52% | none |
| solved-wanted | 8 | +0.20% | none |

Same code and machine, two single runs of the public set the same day: differences up to 1.95% (C_3 long).

## Ideas queue
Only leads that have **not** been tested (updated 2026-11-23). Tested ones are in the table below and in
`work_process.md` §3. Track A = production line (`model_v0_1_1`), Track B = rank-2 research (`model_v0_2`),
Track C = backlog (`docs/research_status_review_21_11_2026.md` §5).

1. **D21 near its 3 s threshold** (Track B, review Track B item 3). E16 failed rule (b) at R = 2 s on ties, and in
   E18b relax_spec was worse on K2 in 2 of 3 short-run seeds with ~3.4 s left. Re-test the threshold (or the
   relaxation's share of a small budget) with a noise-aware rule.
2. **relax_spec diversity** (Track B). On H6 (N = 3072) relax_rand beat relax_spec (+6.5% vs +0.0% at 6 s, E16):
   mixing a random round in after the first spectral pairs may recover it. One instance, so test before trusting.
3. **Regime detection → a different algorithm per regime** (instructor's suggestion, 2026-11-23). **First path
   done: D22** (E21b → E22: dominant/spot inputs → quiet-path starts, adopted). Still open: (a) a lever for D's
   size-driven iteration limit; (b) per-regime values of the other global settings (E21b: start share 0.15 on
   partial-band long +3.8%, but −3.5% short); (c) other types (partial-band, pulsed) have no path yet. Identify the
   instance's type from measured features and adapt the algorithm (A is different from B/C/D). **Partly done:**
   E13 found the separating features without `param.kind` (time per local solve / N, wanted strength
   w = N·max b², rank ratio) on 10 public + 5 synthetic mixes, and E14 confirmed the result on 12 held-out
   synthetic instances; D19 (SDR multistart when ≥ 100 solves fit) and D21 (relax_spec when ≥ 3 s are left) are
   that adaptation, by measured time. **Open:** (a) the iteration-limited regime (D, N = 4096: L-BFGS never
   converges in 5 s) has no lever of its own yet: E13 found none, and items 5 and 7 are candidates there;
   (b) per-regime parameters that are still global (init_frac 0.35, the 3 s threshold, relax_spec's 200
   products, relax_spec's fit/sweep options) were never chosen per regime; E20's per-type view suggests `fit`
   for B/C-like instances at 6 s (+0.64% / +0.77%) and not for D (see "Results: E20 per input type"); (c) an explicit regime label (strong-wanted / small-N crowded /
   converging / iteration-limited) logged in every run would show which branch each hidden-like instance takes.
   Keep it continuous and measured (4 of the 24 hidden instances mix types), never `param.kind`.
4. **~~TODO E23~~ done 2026-11-27** (threshold sensitivity: n_eff 50 sits in the crossover; spread_f alone has
   no effect; see "Results: E23"). **Team decision 2026-11-27: thresholds kept, E24 not run.** Original plan,
   kept for the record: The label thresholds
   (`regime.py`: SPREAD_SPOT 0.6, N_EFF_DOMINANT 50, W_SOLVED 0.5, ...) were set from definitions and the gaps
   between known instances, not tuned (`work_process.md` §7.6). D22 depends on two of them. Plan:
   * **Step 1, no runs:** plot each switched point's gain (E21b, E22) against its n_eff and spread_f. If the gain
     fades towards the thresholds they are sensible; if it is still large at the edge they may be too strict.
   * **Step 2, experiment:** generated gradients with fresh seeds: dominance (strong-source share 10–70%, so n_eff
     from ~5 to ~600) and concentration (spot band width 0.1–0.6, so spread_f ~0.4–0.9), N = 2048 (+ 4096 if
     chosen); arms: default, default again (A/A), the D22 path forced regardless of the label; both runs. Rule to
     fix before the run: the new threshold is where the forced path's mean gain stops exceeding the A/A noise, and
     it must keep every public instance on the default (B/C/D: n_eff ≥ 650, spread_f ≥ 0.98; H: spread_f ≥ 0.88).
     About 2 gradients × 5 levels × 2 instances × 2 seeds × 2 runs × 3 arms = 240 runs, ~45 min.
   * **Step 3:** a changed threshold is a default change: confirm it on a fresh held-out set (E24) before adopting.
   * Before running, ask the team which instances to add (team rule).
5. **Batched multi-start with BLAS-3** (Track A3, review Direction 2). A @ X with 8 columns costs ~3× one matvec
   (S0), so 4–8 trajectories can descend at once: batched SQUAREM-MM (Sun, Babu & Palomar 2017), batched BB or CG,
   with the best basins finished by complex128 L-BFGS. Starts with a go/no-go micro-benchmark: batching divides the
   iterations per trajectory, so it may help B/C long and small N more than D short.
6. **Rank-1 continuation of the relaxation** (Track B, review Direction 4.2; survey idea 4). CCCP / difference of
   convex (Lecture 6): a growing rank-1-promoting penalty inside the rank-2 solve, or gradual rank reduction,
   instead of one-shot rounding (E11b: rounding a converged rank-2 point gives f 6–10× f*). More work.
7. **Second-order / preconditioned local solver** (Track C, review Direction 5). **Raised by E21a:** the
   strong-source types (T6 dominant, T3 spot) are ill-conditioned (λ_max 583–702 vs 14) and iteration-limited at
   N = 2048, the default up to 58% above the best known there; the strong sources sit on A's diagonal, which the
   diagonal preconditioner uses. Exact θ-Hessian diagonal
   H_nn = (2/N)(A_nn − Re(conj(x_n)(Ax)_n)), free once Ax is known, as a fixed rescaling of θ for L-BFGS; or
   Hessian-free trust-ncg with the E9b Hv product. Target: D short, which never converges (E17 showed the memory
   does not matter for the final basin, but D short is iteration-limited).
8. **The relaxation as a main-stage start** (`docs/local_minima_research.md` §6 follow-up). A rounded relax_spec
   point as a portfolio member of the main start, not only in the leftover time. Low priority.
9. **LOBPCG stopped on Ritz-residual convergence** (review Direction 1 variant). E13 rejected the f-plateau cap
   (f_start is a poor proxy); a subspace-convergence test is untested. Ranked last.

Not for the solver, for the slides: the dual lower bound Σy/N + λ_min(A − Diag(y)) at our best points on B/C/D
(`work_process.md` §4, item 3), which shows how far from optimal we are.

### Tested directions (removed from the queue; details in `work_process.md` §3)
| direction | experiment | outcome |
|---|---|---|
| complex64 matvecs, complex128 only for the final polish | D11; E9, E10 → D17 | positive: in the solver (complex64 → complex128 on stall) |
| L-BFGS on the phases (quasi-Newton on θ) | E7, E8 → D14, D15 | positive: the main local solver |
| Coordinate descent (exact per-coordinate minimisation) | V3, E7, E8 | negative: Python sweep overhead (9–13 ms/sweep vs 2.9 ms/matvec); CD → L-BFGS is behind pure L-BFGS |
| Gershgorin MM (diagonal majorizer) | V3, E7 | negative: ~5× slower than even the power baseline (D_n / λ_max ≈ 4.3–6.5) |
| Time-frequency starts (quiet tone, quiet path / DP through free cells) and the start portfolio | E7, E8 → D15 | negative as starts: the spectral start alone is best (portfolio 4.0% vs spectral 2.4% regret short) |
| Low-rank SDP as a *starting point* for GD | E1–E3 | negative (see below) |
| SDR multistart when many solves fit (small N) | E13, E14 | positive: part of D19 |
| Capping the spectral start at its plateau (review Direction 1) | E13 | negative (see below) |
| Kicks from x*: random perturbation, certificate-guided and window kicks, rank-2 lift | E10, E11, E11b, E12 | negative: multi-start ("starts") wins |
| Window large-neighbourhood search (survey idea 1); splicing minima in time (survey idea 2, a window move) | E15 | negative: x* is window-optimal up to N/4 (idea 2 not run, ruled out by the same certificate) |
| L-BFGS memory (maxcor m ∈ {20, 40, 80}; Track A1, review Direction 3b) | E17 | negative: noise only, m = 10 stays |
| Low-rank SDP + randomized rounding in the leftover time: E12's relax_rand, then the cheap warm-started relax_spec (survey idea 3; Track B integration) | E12, E16, E18, **E18b** | **positive: D21 is the v0.1.1 default** (+4.74% where it acts, long run, 11/2/0 instances); relax_rand superseded |
| Regime-aware adaptation from measured features (instructor's suggestion: identify the type, adapt the algorithm) | E13 (10 public + 5 synthetic mixes), E14 (12 held-out synthetic) → D19; E16/E18b → D21 | positive: the solver switches by time per solve and time left (SDR multistart at small N, relax_spec with ≥ 3 s left); no lever found for the iteration-limited regime (D). Open parts: queue item 3 |
| relax_spec upgrades: deterministic phase-sweep rounding (review Direction 4.1) and a polish-fit cap on the relaxation (Track B) | E20 | negative: no arm qualifies (fit +0.21% / +0.29%, sweep +0.01% / +0.14% at R = 3 / 6 s, A/A sd 0.13%); fit's target (N = 4096 with 3–6 s left) never occurs on this machine |
| Input-type switch: dominant / spot inputs → tone + quiet-path starts (the instructor's suggestion, first path) | E21a, E21b, **E22** | **positive: D22 adopted** (+9.5% / +6.1% on fresh switched instances; public untouched) |
| Starting points from the wanted signals, phase(S w_k) and phase(s_j*) (Track A2, review Direction 3a) | E19 | negative: ≈ A/A noise; the spectral start already covers the wanted directions |

## What didn't work
- **Wanted-signal starts** (Track A2, E19, 2026-11-23, WIN-I5-120U): phase(S w_k) and phase(s_j*) added to the spectral
  pool give +0.13% / +0.23% on affected points, the same as two identical runs (A/A). The wanted term is part of A,
  so the spectral start already points along it, and better (C_1: wanted f 0.79 vs spectral 0.20); where wanted
  signals are strong or intermediate, every arm reaches the same f anyway.
- **Window large-neighbourhood search** (E15, 2026-11-21, M4): x* is the certified optimum of every window of up
  to N/4 samples on all 9 B/C/D, so no window move can improve it; 0 windows accepted. This also argues against
  splicing minima in time windows (survey idea 2).
- **Tuning the L-BFGS memory** (E17, 2026-11-21, WIN-I5-120U): m = 20/40/80 change which local minimum the
  descent lands in, not how good it is, and cost up to ~18% of the evaluations. m = 10 stays.
- `eigsh(A, which="SA")` and shift-invert `eigsh(sigma=-1)` for λmin at N=4096: both ran > 10 min (clustered small
  eigenvalues; shift-invert does a sparse LU of a dense matrix). For offline stats we use a full `eigvalsh` (~55 s).
  Inside a solver, λmin isn't affordable at N=4096. We'll need a cheap lower bound or none at all.
- **SDR start (low-rank Burer–Monteiro + Gaussian randomization) as a starting point for GD** (E1–E3,
  2026-11-20). It gives the lowest f(start) at r = 2 (≈ 0.13), but end to end it loses to the spectral start on
  every B/C/D row at the same 30% budget, and at r = 4 and r = 16. On D only 4–20 Burer–Monteiro iterations
  fit. It is still useful offline, as an estimate of the SDP bound.
- **Capping the spectral start near its f_start plateau** (E13, 2026-11-20): 200 block products instead of 0.35 of the budget lost on 8–9 of 15 instances, by 7–30% on C. f_start had plateaued (0.21 vs 0.20), but the longer LOBPCG still gives a better subspace, and L-BFGS ends in better basins from it.
- **Perturbation (sigma = 1) as the exploration at N = 64** (E13 pilot): on mix AB seed 1 it stays at 0.018951, while fresh SDR-rounded or random starts reach 0.017290. At small N, diverse starts beat kicks.
