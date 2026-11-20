# Work process: decisions and experiments

This file records **why** we did what we did: every decision, the evidence behind it, and every experiment with
its question, setup, result and conclusion. It is the story we tell in the slides and the interview, where 80% of
the grade is understanding.

How it relates to the other documents:
* `NOTES.md` is the lab notebook: environment, package facts, full instance statistics and baseline tables.
* `work_process.md` (this file) records the decisions and the reasoning behind them, and links to the evidence.
* `code/improved_baseline/PLAN.md` holds the improvement plan (stages 1–5).
* `docs/BASELINE_REVIEW.md` is the first analysis of the baselines and of the problem's difficulties
  (a snapshot; see D6 for a correction).
* `code/results/` holds the raw logs and json from every experiment.

**Rules for updating this file**
* Add new entries at the end of each section and never rewrite history. If a later result overturns a
  decision, add a new decision that says so and mark the old one *superseded*.
* Each decision states: what we decided, why, the evidence (with file paths), and the status.
* Each experiment states: its id, the question, the setup (instances, runs, parameters, commit), the result
  (numbers), the conclusion, and where its files are.
* Note the conditions of every timing: which machine, and whether other jobs were running. Timing noise is
  ±10–30% and it is visible in the objective.

---

## 1. Problem summary (one paragraph)
minimize f(x) = x^H A x / N subject to |x_n| = 1, with A Hermitian (interference minus wanted signals).

* The constraint is nonconvex (a torus), so the problem is NP-hard in general.
* f ≥ λ_min(A) for every feasible x (eigenvalue bound). The SDP relaxation gives a tighter bound.
* The budget is a 4.5 s safe limit (short run) and 18 s (long run), on one core. Loading is not timed.
* Scoring is relative to the other groups and to the baselines, and values within 0.01% tie.
* Full statement: `radar_project.md`. Rules: `Project_handout.md`.

## 2. Decision log

### D1. Implement the two baselines faithfully, as the reference (2026-11-20, eytanezer)
* **Decision:**
  * GD on the phases with Armijo backtracking, where the step carries over between iterations and is doubled
    first.
  * The power-method MM x ← phase((λ_max I − A)x), with λ_max from `eigsh`, counted in the time.
  * Both start from x0, keep the best point, and return by 0.9·max_time.
* **Why:** every claim of "better" must be measured against these, under the same timing rules as the grader.
* **Where:** `code/baselines.py`, `code/core.py` (Clock, Best).
* **Status:** done. An independent second implementation (outside the repo) gave the same values. Its
  grader-run values are in `code/results/baseline_values_grader.json`.

### D2. Benchmark methodology (2026-11-20, eytanezer)
* **Decision:**
  * `code/bench.py` runs solvers in-process on one BLAS thread and records the history of best f against time.
  * The official `radar_package/test_solver.py` is used as the final check.
  * Solver modules are imported before timing starts, as the grader does.
* **Why:** importing SciPy inside the timed window put GD at 5.42 s on A_1, which would score 0. The histories
  are needed for the "objective vs time" plots.
* **Status:** done. Rule from this: **compare solvers in the same session, back to back** (see NOTES.md, finding 4).

### D3. Diagnosis: B/C/D are iteration-limited, and the power method is projected gradient with too short a step (2026-11-20)
* **Evidence:**
  * Neither baseline converges on B/C/D even after 60 s. The value at 60 s is ~25% below the value at 5 s.
  * phase(λx − Ax) = phase(x − Ax/λ) is a projected-gradient step with step size 1/λ_max. λ_max ≈ 10–14, while
    the curvature that matters is ~0.01–1.
  * GD beats the power method on every B/C/D instance, by 20–35% at 5 s.
  * On D only ~100 GD iterations fit in 5 s.
  * Sources: `NOTES.md` (Results: baselines), `docs/BASELINE_REVIEW.md` §3–5.
* **Decision:** the main lever is **more value per matvec**: a better start, a better local solver, cheaper
  arithmetic.
* **Status:** active, and the basis of the stage plan.

### D4. Improvement plan in stages; starting points first (2026-11-20, elalgil)
* **Decision:** follow `code/improved_baseline/PLAN.md`:
  * stage 1: starting points,
  * stage 2: a faster local solver,
  * stage 3: complex64 and batching,
  * stage 4: small N,
  * stage 5: the final adaptive solver.

  A stage counts only if it wins in both the short and the long run.
* **Why starting points first:**
  * It is cheap and independent of the local solver, so its gain carries over to every later stage.
  * The reference papers (De Maio 2008, Soltanalian & Stoica 2014, Aubry 2014) each suggest a start: the SDP
    relaxation with randomization, or an extreme eigenvector.
  * Pre-test R1 (below) showed that 5 s of GD from phase(v_min) beats 20–60 s of GD from x0.
* **Status:** stage 1 implemented in `code/improved_baseline/` (commit cecec25). Experiments mostly done.

### D5. Get the spectral start from LOBPCG on a time budget, not from a dense or shift-invert eigensolver (2026-11-20)
* **Evidence:**
  * A full `eigh` takes ~3.5–7 s at N = 2048 and ~42–58 s at N = 4096.
  * A subset `eigh` is no faster, because the reduction dominates.
  * `eigsh(which="SA")` and shift-invert both ran > 10 min at N = 4096 (NOTES.md, What didn't work).
  * LOBPCG gives f(phase(v)) = 0.225 after 20 iterations (0.36 s) on B_1, against 0.233 for the exact v_min. A
    rough eigenvector is enough for a start.
* **Decision:**
  * `init_spectral.bottom_eigvecs` uses a dense `eigh` only if N ≤ 512, or if 1.5× its estimated time fits the
    budget. Otherwise it uses LOBPCG with maxiter derived from the time of one block product.
  * The candidates (phase of each eigenvector, random mixes, x0) are evaluated with one block product.
* **Status:** active. **Known issue O1:** the LOBPCG budget is not enforced (see section 5).

### D6. Type A is already solved to global optimality; do not spend effort there (2026-11-20, from E4)
* **Evidence (E4):** on A_1, A_2 and A_3, 1010 starts (8 spectral, 500 SDR roundings, 500 random, chirp, wanted
  signal) all converge to one point. Its value equals the Burer–Monteiro SDP value at r = 16 ≥ √64:

  | instance | value | λ_min |
  |---|---|---|
  | A_1 | −3.650098 | −3.7278 |
  | A_2 | −3.971316 | −3.9758 |
  | A_3 | −3.864359 | −3.9259 |

  E1 agrees: the SDR start's rounding equals its Burer–Monteiro value, i.e. a rank-one SDP solution.
* **Conclusion:** the SDP relaxation is tight (rank one) on type A, and the baselines reach the global optimum
  in milliseconds. The gap to λ_min is the looseness of the eigenvalue bound. **Every group will tie on type A.**
* **This supersedes** `docs/BASELINE_REVIEW.md` §5, "gains on A must come from escaping local minima".
* **Consequence:**
  * Type A only needs to be correct and fast.
  * Priority goes to B/C/D.
  * Keep a cheap multi-start for small N anyway, because the 4 hidden mixed instances may not behave like A.
  * Caveat: the Burer–Monteiro value is a certified bound only if it reached the SDP optimum. That is very likely
    at r = 16, N = 64, but not proven.

### D7. Stage 1 winner: spectral start + GD; the SDR start is not worth its cost at these budgets (2026-11-20, tentative)
* **Evidence:** E1, E2 and E3, in section 3.
  * Spectral + GD beats GD from x0 on every B instance measured so far, in both runs:

    | run | spectral + GD | GD from x0 |
    |---|---|---|
    | long | 0.0145–0.0158 | 0.0180–0.0213 |
    | short | 0.0179–0.0234 | 0.0231–0.0326 |

  * The SDR start gives the best f(start) at r = 2 (~0.13 against ~0.21), but its time eats the local-solver budget.
    End to end, SDR + GD is worse than spectral + GD everywhere, and in the short run often worse than plain GD.
  * The power method stays behind GD with every start.
* **Tentative settings:** `init_frac` ≈ 0.3 in the short run, and 0.1–0.3 in the long run (flat). The noise
  level is about ±10% (E3), so differences smaller than that are not decisions yet.
* **Update (E2/E3 complete, 12:57):**
  * Confirmed on C, where spectral + GD wins every row by 31–53%.
  * On D it wins all 4 undisturbed rows: by 17–18% in the short run, and by 20–50% in the long run.
* **Status:** **adopted as the stage 1 default** (spectral + GD, init_frac 0.3). Two things remain: a clean
  re-run of the two disturbed D rows (O4), and the O1 fix.

### D8. Documentation and agent instructions (2026-11-20, elalgil)
* **Decision:**
  * Keep this file as the decision and experiment log.
  * Add `AGENTS.md`, so that every AI agent we use first reads the scope, the docs and this history.
  * Move the baseline review into the repo (`docs/`).
  * Keep the grader-run baseline values in `code/results/baseline_values_grader.json`.
* **Why:**
  * The handout requires every member to explain everything, and it requires an AI-usage slide.
  * Agents that skip the history repeat finished experiments or contradict decisions already made.

### D9. Stage 1 is frozen: spectral start (LOBPCG) + GD baseline, init_frac 0.3; the SDR start is dropped from the solver (2026-11-20, elalgil; confirms D7)
* **Evidence:**
  * E2 + E2b: spectral + GD beats GD from x0 on all 18 B/C/D (instance, run) pairs, by +17% to +53%. The two
    rows that lost in E2 were disturbed by machine load, and they win in the clean re-run (E2b, O4 resolved).
  * SDR + GD loses to spectral + GD on every row (E2), and at r = 4 and r = 16 (E3).
  * E3: init_frac ≤ 0.1 hurts. 0.3–0.5 is best in the short run, and 0.2–0.5 is flat in the long run.
* **Decision:**
  * The stage 1 solver is `improved_baseline/solver_spectral_gd.py` with `INIT_FRAC = 0.3`, unchanged.
  * The SDR start is dropped from the solver path. `init_sdr.py` stays, as an offline tool for estimating the
    SDP bound (slides) and for small-N multi-start (stage 4).
* **Why 0.3 and not 0.5:** 0.5 was slightly better in some rows, but within the noise. O1 makes long starts on D
  unpredictable (7.15 s for a 5.4 s budget).
* **Status:** active. D7 is confirmed and no longer tentative. Revisit init_frac after stage 2 and after the O1
  fix.

### D10. Enforce the LOBPCG time budget by running it in chunks (2026-11-20, elalgil; fixes O1)
* **Decision:** `init_spectral.bottom_eigvecs` calls the new `lobpcg_timed`.
  * It runs `scipy.sparse.linalg.lobpcg` in chunks. Each chunk is warm-started from the previous chunk's Ritz
    vectors, and the clock is checked between chunks.
  * The first chunk has 3 iterations and measures the time per iteration (the restart counts as one more
    iteration).
  * Each later chunk gets as many iterations as are predicted to fit in the remaining time, capped at 40. The
    estimate reacts at once to slowdowns and slowly to speedups.
  * It stops when fewer than 2 iterations would fit.
  * `spectral_start` keeps 10% of its budget for evaluating the candidates.
* **Why:**
  * SciPy's `lobpcg` has no callback and no time limit. A maxiter derived from timing one block product
    overshot by up to 80× (N = 64) and by 1.3–3.5× on D (O1), because the real per-iteration cost includes
    Rayleigh–Ritz and orthogonalization, and because machine speed varies 2–4× over minutes (E2b).
  * Chunks bound the error to one chunk's misprediction.
  * Restarting drops LOBPCG's P block, which costs a little convergence. That does not matter for a starting
    point.
* **Evidence:** E5.
* **Status:** active.

---

## 3. Experiment log

| id | question | status | files |
|---|---|---|---|
| S0 | Instance statistics: spectrum, matvec and eigensolver costs | done | `code/experiments/instance_stats.py`, `code/results/instance_stats.{json,log}`, NOTES.md |
| B0 | Baseline values and convergence (bench + official grader) | done | `code/results/bench.json`, `bench_baselines.log`, `baseline_values_grader.json`, `objective_vs_time_*.png` |
| R1 | Pre-test: which start helps the baselines? | done | `docs/BASELINE_REVIEW.md` §8 |
| E1 | Quality and cost of each start | done | `code/results/stage1_e1.{json,log}` |
| E2 | End to end: {x0, spectral, sdr} × {gd, power}, both runs | done (D rows noisy, see O4) | `code/results/bench_stage1.{json,log}` |
| E3 | Sensitivity: init_frac, eigensolver, SDR rank | done | `code/results/stage1_e3.{json,log}` |
| E4 | Type A: local minima vs the SDP value | done | `code/results/stage1_e4.{json,log}` |
| E2b | Clean re-run of the disturbed D rows: gd vs spec_gd (resolves O4) | done | `code/results/bench_stage1_D_idle.{json,log}`, `bench_stage1_D2_rerun.{json,log}`, NOTES.md |
| E5 | O1 check: time-checked LOBPCG stays within budget? | done | `code/experiments/o1_lobpcg_timing.py`, `code/results/o1_lobpcg_timing.{json,log}`, `o1_grader_check.log` |

### R1. Pre-test of starting points (2026-11-20, scratch script outside the repo)
* **Question:** does a smarter start help the baselines, and which one?
* **Setup:** B_1 and C_1. Each start was followed by 5 s of GD-BT and of power. The eigendecomposition time
  was not counted.
* **Result** (f after 5 s of GD):

  | start | B_1 | C_1 |
  |---|---|---|
  | x0 | 0.0263 | 0.0262 |
  | random phases | 0.0265 | 0.0252 |
  | **phase(v_min)** | **0.0182** | **0.0142** |
  | phase(x0 projected onto the bottom 512 eigenvectors) | 0.0243 | 0.0230 |

  GD from x0 reaches 0.0198 at 20 s and 0.0173 at 60 s.
* **Conclusion:**
  * The chirp is no better than random on B and C.
  * phase(v_min) is far better: 5 s from it beats 20 s (B_1) or 60 s (C_1) from x0.
  * This led to D4 and D5.

### E1. Start quality and cost (2026-11-20, all 12 instances)
* **Setup:** `experiments/stage1_init.py e1`. Starts:
  * chirp,
  * spectral (LOBPCG with budgets 0.4 s and 1.3 s; dense for N ≤ 2048),
  * SDR with r ∈ {2, 4, 8, 16} at 1.3 s, and r = 8 at 5.4 s.
* **Results** (f(start)):

  | instance | chirp | spectral, LOBPCG 0.4 s | spectral, dense | SDR r=2, 1.3 s | SDR r=8, 5.4 s (Burer–Monteiro value) |
  |---|---|---|---|---|---|
  | A_1 | 0.598 | −3.617 | −3.617 | −3.650 | −3.650 (−3.650) |
  | B_1 | 0.995 | 0.211 | 0.217 | 0.133 | 0.192 (0.0172) |
  | C_1 | 1.023 | 0.216 | 0.198 | 0.135 | 0.182 (0.0117) |
  | D_1 | 0.988 | 0.282 (took 1.0 s) | — | 0.226 | 0.224 (0.0543) |

* **Observations:**
  * On B and C the spectral start is about 0.20–0.22, about 5× below the chirp. LOBPCG at 0.4 s is as good as
    the exact eigenvectors.
  * The SDR start at r = 2 gives the lowest f(start), about 0.13. A higher rank gives a *worse* rounding at a
    fixed budget, because there are fewer iterations per unit of rank. On D only 4–8 Burer–Monteiro iterations
    fit in 1.3 s.
  * The Burer–Monteiro value after 5.4 s (B 0.0162–0.0172, C 0.0117–0.0129) has not converged. So it is only an
    *upper* estimate of the SDP value, i.e. of the lower bound we would like to have.
    * On B it is still above the best feasible values reached (~0.015), so it tells us nothing yet about the
      room left.
    * On C_1 it shows that the SDP value is ≤ 0.0117.
    * A converged Burer–Monteiro run (offline, long) would give the real SDP lower bound. That is worth doing
      once for the slides, to show how close we are to it.
  * **LOBPCG overshoots its budget:**
    * on A (forced LOBPCG, N = 64), a 0.4 s budget took 1.6–32 s;
    * on D, a 0.4 s budget took 1.0–1.4 s.

    This is open issue O1. On A the production path uses dense `eigh`, so it is not affected there.

### E2. End to end, stage 1 against the baselines (2026-11-20, done at 12:57)
Correction: an earlier version of this file said that E2 and E3 "stopped early at 12:47". That was a wrong
reading of the process list. E3 finished at 12:47 and E2 at 12:57, both complete.
* **Setup:** `bench.py --solvers gd power spec_gd spec_power sdr_gd sdr_power`, 12 instances × 2 runs, with
  init_frac = 0.3.
* **Caveat:** E3 ran at the same time on the same machine. GD on B_1 short did only 143 evaluations here,
  against ~335 normally, so absolute values are pessimistic. Compare within a row.
* **Results** (all 12 instances):

  | inst | run | gd | power | spec_gd | spec_power | sdr_gd | sdr_power |
  |---|---|---|---|---|---|---|---|
  | A_* | both | = | = | = | = | = | = |
  | B_1 | short | 0.0326 | 0.0368 | **0.0204** | 0.0244 | 0.0300 | 0.0376 |
  | B_1 | long | 0.0211 | 0.0264 | **0.0158** | 0.0166 | 0.0187 | 0.0244 |
  | B_2 | short | 0.0288 | 0.0366 | **0.0235** | 0.0284 | 0.0306 | 0.0467 |
  | B_2 | long | 0.0213 | 0.0234 | **0.0145** | 0.0209 | 0.0195 | 0.0199 |
  | B_3 | short | 0.0231 | 0.0291 | **0.0179** | 0.0199 | 0.0249 | 0.0302 |
  | B_3 | long | 0.0180 | 0.0217 | **0.0150** | 0.0161 | 0.0191 | 0.0199 |
  | C_1 | short | 0.0245 | 0.0293 | **0.0160** | 0.0198 | 0.0232 | 0.0272 |
  | C_1 | long | 0.0189 | 0.0206 | **0.0131** | 0.0152 | 0.0187 | 0.0200 |
  | C_2 | short | 0.0334 | 0.0354 | **0.0158** | 0.0160 | 0.0223 | 0.0281 |
  | C_2 | long | 0.0163 | 0.0183 | **0.0097** | 0.0128 | 0.0157 | 0.0176 |
  | C_3 | short | 0.0221 | 0.0261 | **0.0117** | 0.0137 | 0.0306 | 0.0434 |
  | C_3 | long | 0.0220 | 0.0253 | **0.0129** | 0.0130 | 0.0189 | 0.0161 |
  | D_1 | short | 0.0271 | 0.0374 | **0.0222** | 0.0266 | 0.0294 | 0.0383 |
  | D_1 | long † | **0.0186** | 0.0394 | 0.0212 | 0.0203 | 0.0192 | 0.0218 |
  | D_2 | short † | **0.0391** | 0.1129 | 0.0498 | 0.0935 | 0.0576 | 0.1243 |
  | D_2 | long | 0.0301 | 0.0279 | **0.0149** | 0.0171 | 0.0197 | 0.0229 |
  | D_3 | short | 0.0281 | 0.0380 | **0.0232** | 0.0282 | 0.0292 | 0.0391 |
  | D_3 | long | 0.0189 | 0.0226 | **0.0151** | 0.0168 | 0.0193 | 0.0220 |

  On A, all solvers reach the A optimum (D6).

  † **Rows disturbed by machine load**, judged by how many objective evaluations each solver managed:
  * D_1 long: spec_gd did 151 evaluations, against 809 for gd.
  * D_2 short: spec_gd did 34, against 95 for gd (normal is ~200 for D short); all six D_2 short values are
    far above the other D instances.

  The cause is not known for sure: E3 was running D_1 at the same time until 12:47, and the E2 process held
  ~1 GB. These rows cannot be used for decisions (O4).
* **Conclusion:**
  * Spectral + GD wins **all 12 B and C rows**: by 17–37% over GD from x0 on B, and by 31–53% on C. Spectral +
    power is second on every C row, so the start helps both local solvers.
  * SDR starts help a little in the long run, but they lose to spectral everywhere, and in the short run they are
    sometimes worse than no start at all (C_3: 0.0306 against 0.0221).
  * On D, spectral + GD wins all 4 undisturbed rows: by 17–18% in the short run, and by 20% (D_3) to 50% (D_2)
    in the long run. The two disturbed rows (†) go the other way and must be re-run (O4).
  * Spectral + power is 2nd on every C row and on most D rows.

### E3. Sensitivity (2026-11-20, done at 12:47; B_1, C_1, D_1)
* **Results** (spectral + GD, final f):

  | init_frac | B_1 short | B_1 long | C_1 short | C_1 long | D_1 short | D_1 long |
  |---|---|---|---|---|---|---|
  | 0.05 | 0.0296 | 0.0201 | 0.0241 | 0.0154 | 0.0338 | 0.0214 |
  | 0.1 | 0.0271 | 0.0169 | 0.0220 | 0.0147 | 0.0319 | 0.0179 |
  | 0.2 | 0.0249 | 0.0158 | 0.0195 | 0.0136 | 0.0286 | **0.0166** |
  | 0.3 | **0.0228** | 0.0158 | **0.0160** | 0.0135 | 0.0270 | 0.0209 (start took 7.15 s, budget 5.4 s; O1) |
  | 0.5 | 0.0239 | **0.0150** (dense) | 0.0171 | **0.0131** (dense) | **0.0250** | 0.0214 |

  * The grader-run baselines on D_1 (`baseline_values_grader.json`, a different session, so only indicative) are
    GD 0.0354 short and 0.0208 long. Spectral + GD on D_1 is therefore ~24–30% better in the short run (frac
    0.3–0.5) and ~20% better in the long run (frac 0.2).
  * D_1 short: a larger frac is still better at 0.5. The LOBPCG budget on D is *under*-used in the short run: frac
    0.5 allows 2.25 s, but the start finished in 1.46 s. So the maxiter estimate is too conservative there, while
    it overshoots in the long run (O1).
  * D_1 long: frac 0.3 and 0.5 got *worse* (0.0209, 0.0214) because the start overshot or used too few
    iterations. A time-checked LOBPCG (O1) should make the frac curve smooth.
  * SDR + GD on D_1: short 0.0360 (r = 4) and 0.0349 (r = 16), long 0.0329 and 0.0323. That is no better than
    the baseline.

  * Forcing LOBPCG in the long run on B_1 at frac 0.1 gave 0.0152, against 0.0169 with auto. In the short run
    auto already uses LOBPCG, so the forced rows repeat the same setting. Their spread (0.0228 against 0.0261 at
    frac 0.3) **measures the noise level, about ±10%**, which matters when reading every other row.
  * SDR + GD at r = 4 / 16: B_1 short 0.036 / 0.033, B_1 long 0.0175 / 0.0184, C_1 short 0.033 / 0.027. All are
    worse than spectral.
  * Anomaly: `sdr_gd_r4` on B_1 short reported start f = 0.80 after 2.04 s, against a budget of 1.35 s. This is
    probably CPU contention with E2 plus the same no-time-check issue. Re-run on an idle machine.
* **Conclusion:**
  * init_frac 0.3 is best or near-best in the short run on B and C, and 0.5 is best on D short.
  * In the long run 0.2–0.5 is flat on B and C, and 0.2 is best on D, where larger fractions suffered from O1.
  * Too little start time (≤ 0.1) always hurts.
  * Keep 0.3 as the default until O1 is fixed, then re-tune, possibly as a function of N.

### E4. Type A: local minima and the SDP value (2026-11-20, done)
* **Setup:** a batched power iteration from 8 spectral starts, 500 SDR roundings, 500 random starts, the chirp
  and the wanted signal, run until it stalls. The SDP value comes from Burer–Monteiro at r = 16.
* **Result:** one distinct local minimum per instance, reached by 100% of the 1010 starts. It equals the SDP
  value to 6 digits. **Conclusion: D6.**
* **Certificate (added 2026-11-20):** the caveat in D6 is closed by the standard dual certificate.
  * Take the point x and the multipliers y_n = Re(conj(x_n) (A x)_n). Then A x = Diag(y) x holds to 1e-14 (the
    KKT conditions).
  * λ_min(A − Diag(y)) = 5e-15, −9e-16 and 9e-16 on A_1, A_2 and A_3, i.e. A − Diag(y) ⪰ 0 to machine precision.
  * The dual bound Σy/N + λ_min(A − Diag(y)) equals f(x) to 9 digits.
  * So **the baseline point is certified globally optimal on A_1–A_3**, not only "equal to the Burer–Monteiro
    value".
  * The same formula, f* ≥ Σy/N + λ_min(A − Diag(y)), is a valid lower bound at *any* x on any instance. It is
    worth computing offline on B/C/D for the slides, to show how far from optimal we are.
  * Computed in a one-off script in the session, not saved in the repo. It is 10 lines and can be re-created
    from this description.

### E2b. Clean re-run of the disturbed D rows (2026-11-20, elalgil; resolves O4)
* **Question:** do the two D rows where spectral + GD lost in E2 (D_1 long, D_2 short) survive a run with
  nothing else of ours running?
* **Setup:**
  * `bench.py --solvers gd spec_gd --only D_1.npz D_2.npz --out results/bench_stage1_D_idle.json`, both runs.
  * Then `--solvers gd spec_gd gd spec_gd --only D_2.npz --runs long --out results/bench_stage1_D2_rerun.json`:
    two back-to-back pairs. The json keeps only the last pair; the log has both.
  * Windows laptop on AC power, no other experiment running. VS Code held one core busy (measured).
* **Result:**

  | run | gd | spec_gd | evaluations gd / spec_gd |
  |---|---|---|---|
  | D_1 short | 0.0274 | **0.0220** | 209 / 160 |
  | D_1 long | 0.0185 | **0.0149** | 823 / 654 |
  | D_2 short | 0.0299 | **0.0228** | 186 / 164 |
  | D_2 long, first run | 0.0205 | 0.0222 ✗ | 686 / **163** |
  | D_2 long, pair 1 | 0.0234 | **0.0184** | 400 / 222 |
  | D_2 long, pair 2 | 0.0273 | **0.0214** | 241 / 177 |

* **About the ✗ run:**
  * Its start took 3.94 s, which is normal, but LOBPCG did only 34 iterations in that time, against 105–115 in
    other D long runs.
  * GD then did 163 evaluations in 14 s, against ~650.
  * So the whole machine was ~4× slower for that run. This is a slowdown episode, not the method.
  * In the two pairs right after it, GD itself only did 241–400 evaluations (vs ~690–820 earlier), so the
    machine was still slow, but both pairs ran under the same conditions.
* **Conclusion:**
  * **O4 is resolved.** Spectral + GD beats GD from x0 in every clean comparison: D_1 by +20% in both runs,
    D_2 by +24% short and +21–22% long.
  * Together with E2, **spectral + GD wins all 18 B/C/D (instance, run) pairs.**
  * Lesson for O2/O3: on this laptop the machine speed changes 2–4× over minutes. Use evaluation counts as a
    health check on every run, and only trust back-to-back pairs.

### E5. O1 check: the time-checked LOBPCG (2026-11-20, elalgil)
* **Question:** after D10, does the spectral start respect its time budget, and is it still as good?
* **Setup:**
  * `experiments/o1_lobpcg_timing.py` on A_1 (N = 64, LOBPCG forced: the worst O1 case), B_1 and D_1.
  * `spectral_start(method="lobpcg")` with budgets of 0.4 / 1.35 / 2.25 / 5.4 s, 3 seeds each.
  * Then the full spectral + GD solver, short run.
  * Then the official grader: `test_solver.py ../code/improved_baseline/solver_spectral_gd.py --only B_1.npz
    D_1.npz`, both runs.
  * Windows laptop, nothing else of ours running. It was a fast period: D_1 loaded in 23 s.
* **Result:**

  | | budget 0.4 s | 1.35 s | 2.25 s | 5.4 s |
  |---|---|---|---|---|
  | A_1 (LOBPCG forced): time | 0.36 s | 1.22 s | 2.03 s | 4.86 s |
  | B_1: time | 0.36–0.37 s | 1.21–1.23 s | 2.02 s | 4.87–4.88 s |
  | B_1: f_start | 0.196–0.219 | 0.200–0.204 | 0.199–0.204 | 0.200–0.204 |
  | D_1: time | **0.40–0.41 s** | 1.23–1.25 s | 1.98–2.02 s | 4.86–4.89 s |
  | D_1: f_start | 0.239–0.250 | 0.210–0.215 | 0.204–0.214 | 0.207–0.212 |

  * The only ratio above 0.93 is D_1 at a 0.4 s budget (1.02), because the first chunk must run.
  * Before the fix (E1, E3): A_1 took 1.6–32 s for 0.4 s; D_1 took 1.0–1.4 s for 0.4 s and 7.15 s for 5.4 s.
  * The D_1 start at 1.35 s is *better* than before (0.210–0.215 vs 0.237 in E1). The old code under-used the
    short budget (31 iterations now, against fewer before).
  * Full solver, short run (bench-style): B_1 0.01764 (start ended at 1.21 s), D_1 0.02169 (start ended at
    1.23 s). Same as or better than E2/E2b.
  * **Official grader:** all `ok`.

    | | short | long |
    |---|---|---|
    | B_1 | 0.01761 (4.50 s) | 0.01550 (18.00 s) |
    | D_1 | 0.02173 (4.50 s) | 0.01490 (18.00 s) |

    For reference, the grader-run GD baseline (`baseline_values_grader.json`, another session) is B_1
    0.0252 / 0.0192 and D_1 0.0354 / 0.0208, short / long.
* **Conclusion:** O1 is resolved. The start now stays within its budget on every instance size, and the start
  quality is unchanged or better.
* **Files:** `code/results/o1_lobpcg_timing.{json,log}`, `code/results/o1_grader_check.log`.

---

## 4. Current state (update this section when it changes)
* **Best solver so far:** spectral start (LOBPCG) + GD baseline, with init_frac 0.3
  (`code/improved_baseline/solver_spectral_gd.py`).
  On B and C it beats GD from x0 by 17–53%, and on D by 17–50%. It wins all 18 B/C/D (instance, run) pairs
  once E2b replaced the disturbed D rows. The stage 1 default is frozen (D9).
* **Being run:** nothing. E1–E5 and E2b are complete. O1 is fixed (D10, E5).
* **Next:**
  1. Re-tune init_frac now that O1 is fixed, possibly per N (E3 hints that D short wants 0.5).
  2. Start stage 2, a faster local solver: Barzilai–Borwein or nonlinear CG / L-BFGS on θ, and accelerated MM
     (PLAN.md).
  3. Optional, for the slides: the dual lower bound Σy/N + λ_min(A − Diag(y)) at our best points on B/C/D (see
     E4, "Certificate").

## 5. Open issues
* **O1. The LOBPCG budget is not enforced** (`init_spectral.bottom_eigvecs`). maxiter is derived from the time
  of one block product, but LOBPCG's own per-iteration overhead (Rayleigh–Ritz, orthogonalization) dominates
  at small N. That gave up to 32 s instead of 0.4 s on N = 64 with LOBPCG forced, +0.6–1.0 s on D in E1, and
  7.15 s instead of 5.4 s on D_1 long in E3. On D short it *under*-uses the budget instead (1.46 s of 2.25 s).
  * In the short run on D this risks returning after max_time, which scores 0.
  * **Fix:** run LOBPCG in chunks of a few iterations, warm-started from the previous block, and check the
    clock between chunks.
  * **Resolved (2026-11-20):** implemented as `init_spectral.lobpcg_timed` (D10) and verified in E5. Time used
    is ≤ 0.93 × budget, except for one mandatory first chunk (0.41 s for a 0.4 s budget on D).
* **O2. Timing noise from parallel experiments.** E2 and E3 ran at the same time. Re-run the deciding
  comparisons on an idle machine.
* **O3. Machine differences.** One teammate develops on an Apple M4 and another on a Windows laptop. The
  grader's CPU is unknown. Keep the 0.9·max_time deadline and test D on the slowest machine we have.
* **O4. Two D rows of E2 were disturbed by machine load:** D_1 long and D_2 short (see E2, †). Re-run gd and
  spec_gd on D_1–D_3 alone on an idle machine. D loads in 30–100 s per instance, so expect about 10 minutes for
  2 solvers × 3 instances × 2 runs.
  (Corrected: an earlier version said E2 and E3 stopped early. They did not.)
  **Resolved by E2b (2026-11-20):** in a clean re-run, spectral + GD wins D_1 and D_2 in both runs.

## 6. AI tools used (for the extra slide required by the handout)
| who | tool / model | used for |
|---|---|---|
| elalgil | Claude Code (Claude Opus 5.5) | baseline review and difficulty analysis (`docs/BASELINE_REVIEW.md`), literature lookup (Soltanalian & Stoica arXiv), stage 1 code (`code/improved_baseline/`), PLAN.md, this file, AGENTS.md; stage 1 experiments E1–E4 and E2b (`code/experiments/stage1_init.py`), the dual-certificate check on type A, the results tables in NOTES.md; the O1 fix (`lobpcg_timed`, D10) and its check E5 |
| _(add yours)_ | | |
