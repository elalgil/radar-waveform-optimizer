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
* **Superseded in part by D11 (2026-11-20):** the baselines now run in complex64 and use a loose, inflated λ_max.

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

### D11. Baselines v2: complex64 arithmetic and a fair λ_max for the power method (2026-11-20, eytanezer; supersedes part of D1)
* **What changed** (`code/baselines.py`):
  * Both baselines now iterate in **complex64**. `A.astype(complex64)` is made inside the timed call (~0.1 s at
    N = 4096). GD keeps θ in float64, and x and Ax are complex64. The grader still evaluates the returned x in
    float64.
  * The power method uses λ = 1.01 × `eigsh(A, which="LA", tol=1e-3)` (`baselines.lam_max_upper`), not
    the default-tolerance `eigsh`. Lanczos estimates λ_max from below, and any λ ≥ λ_max keeps λI − A ⪰ 0, so
    the MM step stays monotone.
  * Bug fix: `run_power` used to offer x to `Best` *before* each update, so the last iterate was never recorded.
    The final x is now evaluated (one extra matvec) and offered.
* **Superseded parts of D1:** "complex128" and "λ_max from default `eigsh`". The rest of D1 stands: same
  algorithms, x0 start, best point kept, 0.9·max_time.
* **Why:**
  * The default-tolerance `eigsh` cost 0.8–1.4 s on D, up to 28% of the short run. That is a cost of our
    implementation, not of the method, and it unfairly handicapped the power baseline. With tol=1e-3 it costs
    0.22 s on D_1 (vs 0.95 s) and 0.06 s on B_1/C_1 (vs 0.20/0.24 s).
  * complex64 halves the bytes per matvec, and the loop is memory-bound (S0). This brings part of stage 3 forward
    into the baselines.
* **Evidence:** V1, V2, B1, G1 (section 3).
* **Consequences (read these before comparing anything):**
  1. **Our baselines are now stronger than a plain complex128 implementation**, which is probably what the course
     reference uses. So "beats our baseline" is a conservative claim. The slides must say which version they compare to.
  2. **The frozen stage 1 solver (D9) changed with it:** `improved_baseline/solvers.py` calls `baselines.run_gd`,
     so spectral + GD now runs its GD phase in complex64. Its evidence (E2, E2b, E5) was measured with the v1
     (complex128) baselines. This was not intended as a change to D9. **It needs a back-to-back re-check, O5.**
  3. D3's "GD beats power by 20–35% at 5 s" was measured on v1 and is partly the `eigsh` cost. On v2 (B1), GD
     beats power on every B/C/D row by 4–25% at 5 s and 2–15% at 20 s. The diagnosis in D3 stands.
  4. There are two reference files for `--compare`:
     * `code/results/values.json` holds the v2 values, from `make_values.py` on the M4.
     * `code/results/baseline_values_grader.json` holds v1-era values from an independent implementation, another session.

     Neither is portable across machines (O2, O3). Regenerate `values.json` on the machine and in the session where
     you compare.
* **Status:** active.

### D12. init_frac 0.3 → 0.35 (2026-11-20, elalgil; supersedes the init_frac part of D9)
* **Decision:** `improved_baseline/solvers.INIT_FRAC = 0.35` (was 0.3). One value for both runs and every N.
* **Evidence:**
  * **E6** (v1 GD, clean, repeats agree within 1–7%): in the short run 0.35 is best on all three instances.

    | short run | 0.15 | 0.25 | 0.35 | 0.5 | 0.65 |
    |---|---|---|---|---|---|
    | B_1 | 0.0171 | 0.0172 | 0.0170 | 0.0179 | 0.0186 |
    | C_1 | 0.0174 | 0.0152 | **0.0141** | 0.0149 | 0.0162 |
    | D_1 | 0.0253 | 0.0227 | **0.0215** | 0.0220 | 0.0227 |

  * **E6b** (v2 GD), only the rows run at normal machine speed: 0.35 is best on B_1 short (0.0154) and D_1 short
    (0.0193, against 0.0207 at 0.25).
  * The long run is flat over 0.1–0.5 in both E6 and E6b, within the noise, so it does not pull the value either
    way.
* **Why one value and not per N:**
  * E3 hinted that D short wants 0.5. With the time-checked LOBPCG (D10), E6 shows that 0.5 is worse than 0.35
    on D_1 short as well.
  * No instance size prefers a different value, so a per-N rule would only add complexity.
* **Caveats:**
  * 0.3 itself was not in the E6 short grid. The gain from 0.3 to 0.35 is expected to be small (a few %) and has
    not been measured directly.
  * Revisit after stage 2. A faster local solver changes the trade-off between start time and local time.
* **Status:** active.

### D13. Model v0.1: implement the research-summary algorithms in `code/model_v0_1/` (2026-11-20, elalgil)
* **Decision:** implement `docs/radar_waveform_research_summary.md` §5–§7 as a new package next to stage 1,
  reusing `core`, `baselines` and `improved_baseline`:
  * starts: quiet tone, quiet path (DP) and the portfolio;
  * local solvers: coordinate descent, L-BFGS and Gershgorin MM;
  * the pipeline, with six named configurations, one of them the summary's §7 exactly.
* **Adopted from the summary, with changes:**
  * The minimal-eigenvector start is the existing LOBPCG start (D5, D10), not the summary's power iteration on
    λI − A, which is too slow on our clustered spectrum.
  * The quiet path is used at every N, not only N ≤ 1024, because it costs only ~0.3–0.45 s at N ≥ 2048.
* **Not adopted:**
  * the λ_min bound via `eigsh(which="SA")`, which ran > 10 min at N = 4096 (pitfalls);
  * Burer–Monteiro as a start, already dropped in D9.
* **Why a separate package:**
  * stage 1 (D9, D12) stays frozen as the reference;
  * every v0.1 configuration can be benchmarked against it back to back (`bench.py` keys `v01_*`).
* **Why "v0_1" and not a separate GitHub repository:**
  * a Python package name cannot contain a dot;
  * a separate repository would lose the shared `core.py` and `baselines.py`.
* **Status:** implemented and checked for correctness (V3). **No v0.1 configuration is the default yet:** that
  waits for a clean back-to-back benchmark (`model_v0_1/README.md`, "Next").
  *Update: the default was chosen in D14.*

### D14. The v0.1 default is `v01_lbfgs`: portfolio of starts + L-BFGS (2026-11-20, elalgil)
* **Decision:** `model_v0_1.pipeline.DEFAULT_CONFIG = "v01_lbfgs"` (wrapper `solver_v01_lbfgs.py`). It becomes
  the best solver so far, replacing stage 1 (spectral + GD) in §4.
* **Evidence (E7, two back-to-back repeats agreeing within a few %):**

  | | GD baseline | stage 1 | v01_lbfgs | gain over GD | gain over stage 1 |
  |---|---|---|---|---|---|
  | B_1 short | 0.0210 | 0.0171 | 0.0144 | 32% | 16% |
  | B_1 long | 0.0165 | 0.0143 | 0.0137 | 17% | 4% |
  | C_1 short | 0.0209 | 0.0177 | 0.0138 | 34% | 22% |
  | C_1 long | 0.0177 | 0.0127 | 0.0120 | 32% | 5% |
  | D_1 short | 0.0266 | 0.0263 | 0.0138 | 48% | 47% |
  | D_1 long | 0.0179 | 0.0148 | 0.0122 | 32% | 18% |

  v01_lbfgs is best on 4 of the 6 rows. On B_1 the summary's §7 pipeline (`v01_summary`) is ~1% better, which is
  within the repeat spread.
* **Why v01_lbfgs and not v01_summary:**
  * They tie on B and C.
  * v01_summary loses by **22% on D_1 short** (0.0169 vs 0.0138). It spends 60% of the time exploring with
    Gershgorin MM, which is ~5× slower than even the power baseline on B/C/D (V3). On D's short run, that time
    is the whole difference.
  * v01_lbfgs is also simpler (no exploration stage), so it is easier to explain.
* **Why L-BFGS wins:**
  * The problem is badly conditioned (D3): the curvature runs from ~0.01 to ~10.
  * GD uses one scalar step for all directions. L-BFGS estimates the curvature from the last 10 gradient pairs.
  * The gain is largest where iterations are scarcest: D short, +47% over stage 1.
* **Caveats:**
  * Only B_1, C_1 and D_1 were measured; the other 6 B/C/D instances and type A were not.
  * The machine was under memory pressure: 3.8 GB free, with Chrome, VS Code and Discord running. The repeats
    and the evaluation counts were nevertheless consistent.
  * The L-BFGS memory (10) and init_frac (0.35) were not tuned for L-BFGS.
* **Status:** superseded by D15 (same main algorithm, spectral start only).

### D15. One combination for both run lengths: spectral start + L-BFGS, init_frac 0.35 (`v01_lbfgs_spec`) (2026-11-20, elalgil; supersedes D14)
* **Question (from the team):** should the solver behave differently in the 5 s and the 20 s run, with a different
  start, main algorithm or start budget?
* **Evidence (E8):** 16 combinations × both runs × B_1/C_1/D_1 × 2 repeats.
  * **Main algorithm:** L-BFGS wins in both runs. Every L-BFGS combination beats every CD and GD combination,
    and CD → L-BFGS is behind pure L-BFGS.
  * **The best combination is the same in both runs: L-BFGS + the spectral start, init_frac 0.35.** Mean regret
    is 2.4% (short) and 0.9% (long). The cross regret (the long winner in the short run, and the reverse) is 0,
    because it is the same combination. In the short run the top 7 L-BFGS combinations are within 2.4–5.6% of
    each other, which is inside the repeat spread (up to 7%).
  * **The start matters more in the long run.** There, chirp, tone and path starts fall to 8–12% regret, because
    L-BFGS stops early from them (see O6), while the spectral start stays best.
  * Against the D14 default (portfolio + L-BFGS): the spectral start alone is better in 5 of 6 rows (2.4% vs 4.0%
    short, 0.9% vs 2.5% long). The gap is within the noise but goes the same way everywhere, and the spectral
    start alone is simpler and cheaper (no tone/path computation).
  * init_frac 0.15 vs 0.35 for L-BFGS + spectral: 0.35 is slightly better in the short run (2.4% vs 5.3% regret,
    within the 5.6% spread), and they tie in the long run (0.9% vs 0.9%). Keep 0.35 (D12).
* **Decision:**
  * `model_v0_1.pipeline.DEFAULT_CONFIG = "v01_lbfgs_spec"` (wrapper `solver_v01_lbfgs_spec.py`).
  * **No branching on max_time** for the choice of start and algorithm.
  * The run-length difference that *does* matter is the time L-BFGS leaves unused in the long run (O6). That is
    where a long-run-specific behaviour should go.
* **Official grader** (`results/v01_lbfgs_spec_grader_check.log`): all `ok`. A_1 −3.650098 in both runs; B_1
  0.01432 short and 0.01320 long. The B_1 long run returned at 11.7 s (O6).
* **Status:** active.

### D16. Separate short and long workflows, chosen by max_time (2026-11-20, elalgil)
* **Decision:** `code/model_v0_1/workflows.py`.
  * `run_short` and `run_long`, dispatched by `run_by_time`: max_time ≤ 10 s → short, otherwise long.
  * Grading wrapper `solver_v01_timed.py`; bench keys `v01_timed`, `v01_short` and `v01_long` (the last two force
    a workflow at any max_time).
  * Both main stages are the D15 combination (spectral + L-BFGS, init_frac 0.35).
  * The long workflow has an after-convergence slot (`LONG_AFTER`, empty for now) that runs on the same deadline.
  * Every run reports `t_unused`, the idle time O6 is about.
* **Why:**
  * The two runs are now developed separately. The short run is iteration-limited (D3), so its work is about
    faster convergence. The long run has idle time after convergence (O6, E9), so its work is about using that
    time.
  * Using max_time is allowed: the grader passes it (radar_package/README.md). E8 showed that the *choice of
    start and algorithm* does not need to depend on max_time. D16 separates the *stages after convergence*.
* **Check** (`results/v01_timed_grader_check.log`, official grader): all `ok`. A_1 −3.650098 in both runs.
  * B_1 short: 0.01344 at 3.59 s.
  * **B_1 long: 0.01365 at 6.82 s**, i.e. 11 s unused, and *worse* than the short run. The larger LOBPCG
    budget gave a different start and a different local minimum.

  This is direct evidence that the idle long-run time should go to finding better local minima (E9: seeds end
  up to 2.1% apart).
* **Status:** active. Both workflows are identical until an after-convergence stage wins an experiment (§4,
  Next).

### D17 (proposed). Use the leftover time: the E10 "starts" configuration (2026-11-20, eytanezer)
* **Proposal:** use the E10 configuration `v01_spec_f64_starts` in **both** workflows of D16: the D15 pipeline,
  plus a complex128 continuation when complex64 L-BFGS stalls, plus L-BFGS from the spectral runners-up, tone
  and path starts with the time left. In `workflows.py` that is adding
  `explore_left="starts", lbfgs_kw=dict(double_on_stall=True, stop_on_stall=True)` to `SHORT_MAIN` and
  `LONG_MAIN` (run_pipeline takes these arguments). It also fills D16's `LONG_AFTER` role, but inside the
  pipeline, so it applies to the short run too, where E10 also measured a gain.
* **Evidence:** E10, 9 B/C/D instances × 2 runs × 3 repeats: −2.1% (short) and −3.4% (long) against D15,
  better on 8/9 and 9/9 instances. No branch on max_time or type.
* **Why not yet applied:** a default change is a team decision (AGENTS.md). Before applying: run the official
  grader on all 12 instances (type A must stay at its optimum), and preferably repeat E10's long run on the
  Windows laptop, which has less idle time.
* **Status:** adopted as part of D19 (2026-11-21, see D19/D20). *Update 2026-11-20 (elalgil): E11, on the Windows laptop, is consistent with D17, but it does
  not settle it.*
  * *No escape method beat "starts".*
  * *Its higher mean (+3.0% vs +1.4% for "perturb", long run) comes almost entirely from the 3 C instances. On B
    the two are tied within noise, with "perturb" slightly ahead.*
  * *So the evidence for "starts" over "perturb" is type-dependent and rests on few instances. Before finalizing,
    test a hybrid (restarts plus kicks) and check on held-out instances.*
  * *On that laptop the short run and D have no idle time, so there the stage simply does not trigger.*


### D18. Model versions: v0.1 is frozen, new work goes into `code/model_v0_2` (2026-11-20, elalgil)
* **Decision:**
  * Git tag `model-v0.1` on commit c3dfbc0.
  * `code/model_v0_2` is an exact copy of `code/model_v0_1` at that tag. Only the package name and the
    configuration prefix are renamed (`v01_*` → `v02_*`).
  * v0.1 is no longer edited. The escape work (E11) and everything after it go into v0.2.
* **Why:** E11 changes the solver's logic (after-convergence strategies). The team wants to be able to go back to,
  re-run, or submit the v0.1 model at any time, and to compare v0.1 and v0.2 back to back.
* **New in v0.2:**
  * `escape.py`: escape eigenvectors of S = A − Diag(y), the rank-2 lift escape, guided and window kicks.
  * `after.py`: the after-convergence strategies.
  * Both are documented in `code/model_v0_2/README.md`.
* **Check** (`experiments/e11_escape.py selftest`, B_1):
  * The rank-2 lift along the lowest eigenvector of S is a strict descent for small t: F(Y_t) − f* = −4.4e-7,
    −4.8e-6 and −3.1e-5 at t = 0.003, 0.01 and 0.03 (Boumal Cor. 3.10, confirmed on our problem).
  * It goes uphill from t ≈ 0.1, so `rank2_escape` line-searches t.
  * The first version used t = 0.5, and with only 0.3 s of LOBPCG it found no negative Ritz value. Both were
    fixed before any measurement.
  * All strategies keep f ≤ f* and stay within budget.
* **Status:** active.

### D19 (proposed). Regime-aware after-convergence stage: D17 plus SDR multistart when many solves fit (2026-11-20, eytanezer)
* **Proposal:** `model_v0_2/regime.py`, `run_regime(start_cap=None)`, wrapper `model_v0_2/solver_v02_regime.py`.
  It is D17 (spectral start with 0.35 of the budget, L-BFGS complex64 → complex128, then L-BFGS from the
  spectral runners-up, tone and path) plus one stage when that list is used up:
  * if ≥ 100 more local solves fit in the time left (measured from the list's own solves): **SDR multistart**,
    i.e. one rank-16 Burer–Monteiro solve, then Gaussian roundings of it, each polished by L-BFGS;
  * otherwise iterated local search (perturb, σ = 1).
* **Why:** E13. The regimes differ by two measurable quantities, the cost of one local solve and the strength of
  the wanted signals (N·max b²). On a small N crowded band (synthetic mix AB, the kind of instance the 4 mixed
  hidden ones may be), D15 stops after 0.01 s and is 13–20% worse; D17 recovers most of it but depends on the
  seed; SDR multistart reaches the same best value in 4 of 4 runs per instance. At N ≥ 2048 the list is never
  used up, so the solver behaves exactly like D17 there. No branch on `param.kind` or max_time.
* **Rejected in the same experiment:** capping the spectral start at 200 block products (E9b's untested lever).
  It lost on 8–9 of 15 instances, by 7–30% on C.
* **Before applying:** this supersedes D17 only if the team adopts D17 first; it changes nothing at N ≥ 2048. The
  small-N evidence is from synthetic instances only (2 seeds of one mix), which is the held-out check §4 asks for,
  but a small one.
* **Update (E14, held-out check, rule fixed before the run):** D19 passes R1–R4 against D17 and R1–R3 against
  D15 on 12 new synthetic instances (N = 64–2048, mix types E13 never saw). It is worse on none; −6% against D17
  and −18% against D15 without the degenerate H05; seed-independent where SDR multistart runs. Gains are at
  N ≤ 512; at N ≥ 1024 D19 is D17 up to noise. Since D19 contains D17, adopting D19 also adopts D17's stages.
* **Status:** proposed (team decision; the evidence is E10, E13 and E14). **Update:** the default from 2026-11-21 (D20); as the
  default, **superseded by D21 on 2026-11-23** (E18b). It stays D21's base: D21 runs D19 whenever it does not act.
  **Update 2026-11-21 (elalgil, team decision): adopted** as the base and default of model v0.1.1 (D20,
  `code/model_v0_1_1/solver_v011.py`). It supersedes D15 as the production default and includes D17's stages. The
  official grader check on all 12 public instances is `code/results/v011_grader_check.log` (see D20).

### D20. Model v0.1.1: the production line, a copy of v0.2 with D19 as the default (2026-11-21, elalgil)
* **Decision:**
  * `code/model_v0_1_1` is an exact copy of `code/model_v0_2` at commit a075300. Only the names are changed
    (`model_v0_2` → `model_v0_1_1`, `v02_*` → `v011_*`).
  * The default is D19 (`regime.run_regime(start_cap=None)`), with grading wrapper `solver_v011.py`.
  * Track A of `docs/research_status_review_21_11_2026.md` (§5) builds on v0.1.1. Track B (rank-2 research, v0.2.1)
    stays in `model_v0_2`. `model_v0_1` and `model_v0_2` are not edited for Track A.
* **Why a copy of v0.2, and not of v0.1 as the review suggests:**
  * D19 needs v0.2's after-convergence strategies (`after.py`), which v0.1 does not have.
  * E13 and E14 measured D19 on exactly this code, so shipping the same code keeps that evidence valid.
  * The research strategies (rank-2, relax-and-round) come along in `after.py` and `escape.py`, but the default
    never calls them.
* **Only logic change against v0.2 (O7, as asked by the review):**
  * `regime.sdr_multistart` now accepts a polished rounding on its exact objective, not on L-BFGS's last value.
  * That value may be complex64 when a run ends out of time before its complex128 continuation.
  * The same fix was applied to `after._Tracker` in E11b. Its effect is ≤ 2e-6 relative, far below the grader's
    1e-4 tie, and it costs one complex128 matvec per solve, only where solves are cheap (small N).
  * The other O7 fix, the complex128 re-evaluation of the incumbent in `local_lbfgs`, was already in v0.2.
* **Rule for changes:** a Track A upgrade becomes the v0.1.1 default only after it passes a decision rule fixed
  before its experiment, on public and synthetic held-out instances (the `--data` split of E12).
* **Check:** official grader, all 12 public instances, both runs (`code/results/v011_grader_check.log`;
  machine `WIN-I5-120U`, 1 thread, kept awake, 2026-11-21).
  * **All 24 runs `ok`.** The latest returns were 4.53 s short (D_1) and 18.11 s long (B_1), within the 5 s / 20 s
    limits.
  * **Type A at its certified optimum** (E4) in both runs: A_1 −3.650098, A_2 −3.971315, A_3 −3.864359.
  * Memory 1362 MB on D, set by loading as before (G1).
  * B/C/D values, short / long: B_1 0.013515 / 0.012764, C_1 0.013732 / 0.011563, D_1 0.013859 / 0.012100.
    These are **not** comparable with E13's grader check: that ran on the M4 (AGENTS.md §3, like with like). The
    grader's "points 100" compares against `values.json` (the M4 baselines), so it is not an improvement claim either.
* **Status:** active.

### D21 (adopted 2026-11-23 after E18b). Cheap relax-and-round in the leftover time from R* = 3 s (2026-11-21, eytanezer)
* **Proposal:** in the after-convergence stage, when ≥ 3 s are left, use `relax_spec` instead of "starts", with
  `relax_kw = {"rank": 2, "rho": 0.9, "max_evals": 200, "per_relax": 1}`. Otherwise keep "starts".
  * Each round warm-starts the rank-2 relaxation from the next pair of spectral candidates (noise 0.3 from round 1).
  * It runs at most 200 block products of L-BFGS on the relaxation, then rounds, then polishes the best rounding.
* **Why:** E16. It passed E12's pre-registered rule at R = 3 s and 6 s on the 51 decision points:
  * paired gain over starts +1.59% at 3 s (12/1 instances better/worse) and +2.45% at 6 s (14/1);
  * the held-out instances alone gained +1.25% and +1.99%;
  * no instance below −0.01%.
  * At 6 s it also beats E12's relax_rand by +0.87% on average, so it supersedes the R ≥ 10 s relax_rand option of E12.
  * A rule on the time left, never on `param.kind`.
* **Caveats:**
  * At R = 2 s it fails rule (b): only 8 of 17 instances are better, because 9 instances tie (D, H4/H5/H7/H8: no
    polish fits).
  * On D it needs ≥ 6 s (+0.25% to +0.92%).
  * It is one machine (M4) and one seed per point.
  * H6 (N = 3072) is the one case where relax_rand was clearly better (+6.5% vs +0.0% at 6 s).
* **Track:** E16 is Track B work (rank-2 relax-and-round, `model_v0_2`). D21 is Track B's integration step into the
  production line (review §5: merge the improved relax-and-round into v0.1.1's leftover stage if it beats `starts`
  under a pre-registered rule), not a Track A upgrade.
* **Before applying (D20's rule for changes):** `relax_spec` exists only in `model_v0_2` (E16 ran there). Port it
  to `model_v0_1_1` (`after.py` relax_spec and the `escape.solve_rank_lbfgs` max_evals cap),
  wire it into `regime.run_regime`'s after stage behind the time-left test, re-check it on the second machine
  (`WIN-I5-120U`, where idle time is smaller), and run the official grader on all 12 public instances.
* **Implementation in v0.1.1 (2026-11-23, elalgil, asked by the team member):**
  * `model_v0_1_1/after.py`, `escape.py` and `lns.py` are now copies of `model_v0_2`'s (E15 + E16 changes, names
    changed only). No behaviour of the old strategies changes (E16's options default to None).
  * `regime.choose_after(t_main, left)` decides the after-convergence plan after the main L-BFGS, from the measured
    time t_main of that main solve: if ≥ 100 more solves fit, D19 unchanged (starts → auto, i.e. SDR multistart on
    small N); else if ≥ 3 s are left, `relax_spec` with E16's settings (`regime.RELAX_SPEC`) until the deadline;
    else D19 unchanged. **Why the first test:** E16 never ran N < 2048, and D19's SDR multistart is what wins on
    small N (E13, E14), so D21 must not take that regime over. No branch on N or type.
  * `run_regime(after="d21")` is the new default and `solver_v011.py` uses it. `solver_v011_regime.py` and E17's
    script now pass `after=("starts", "auto")` explicitly, so they keep D19.
  * Smoke (WIN-I5-120U, 5 s, seed 0; not a result): A_1 and H01 (N = 64) keep D19's plan and give the same f;
    H09 (N = 512) and long-run B/C/D take relax_spec; all returned by 4.5 s.
* **Status:** implemented in v0.1.1 and the default for a few hours on 2026-11-23; **E18 failed its
  pre-registered rule, so the default is D19 again** (`run_regime(after="d21")` keeps it available). E18's split
  by plan shows D21 gaining where it acts (+2.05% long, 26/2 points) and the failures on same-code points (timing
  noise), so D21 stays **proposed**, pending a noise-aware re-check (E18b, see §4) and a team decision.
  **E18b (2026-11-23): passes; D21 is adopted as the v0.1.1 default** (`solver_v011.py`, `run_regime(after="d21")`).
  After the team-approved re-run of the standby-hit K2 point: long run +4.74% where D21 acts (2 SE 2.91%), 11/2/0
  instances, fresh K2/K3 mean +14.1% (K3 +2.71%); 0 late. This supersedes D19 *as the default*; D19 stays the base
  (D21 is D19 whenever it does not act). Official grader check: see E18b.


### D22 (adopted 2026-11-24 after E22). Input-type switch: dominant / spot inputs add the tone and quiet-path starts (2026-11-24, elalgil)
* **Decision:** the v0.1.1 default (`solver_v011.py`, `regime.solver`) calls `run_regime(..., regime_map=
  REGIME_MAP_E22)`. Before the start, the solver measures the input type from `param`'s source parameters
  (`regime.input_features` / `input_label`, never `param.kind`). For the labels `dominant` (a few sources hold the
  energy) and `spot` (concentrated spectrum), the start portfolio is spectral + tone + quiet path instead of spectral
  only; every other label runs D21 unchanged. `run_regime`'s own `regime_map` default stays None, so earlier
  experiment scripts reproduce.
* **Why (mechanism):** a few strong sources make A ill-conditioned (λ_max 583–702 vs 14 for B, E21a), so the
  spectral start and the slow L-BFGS cannot reach good basins in the budget (iteration-limited even at N = 2048).
  The quiet-path start (dynamic programming through the free time-frequency cells, `inits.quiet_path_starts`)
  routes the pulse around the strong tones directly.
* **Evidence:** E21a (the default is 50–60% above the best known on dominant inputs), E21b (exploration: +31% on
  T6, +2–4% on T3, both runs), **E22** (confirmation on 8 fresh instances, incl. N = 4096; pre-registered rule passed
  in both runs: +9.52% and +6.09% on the switched points).
* **Safety:** all 12 public instances are labeled barrage or solved-wanted, so on them the solver runs exactly the
  D21 code (checked by `e22_regime_switch.py labels` before E22 and re-checked by the run).
* **Caveats:** the gain is uneven (+36–40% on some dominant instances, +1–5% on spot, −1.9% on two instances in the
  20 s run, within the noise bound); the 20 s mean passed 2 SE by a hair (+6.09% vs 6.08%); one machine; the input
  types are our generator's (the hidden generator is unknown), so D22 only matters if hidden instances have dominant
  or concentrated interference. It cannot change the public results.
* **How the input type is detected (features, rules, thresholds, cost):** §7.
* **Status:** adopted 2026-11-24; official grader (`radar_package/test_solver.py`, all 12 public instances, both runs, WIN-I5-120U, plugged in, 2026-11-24 22:37; `code/results/v011_d22_grader_check.log`): **all 24 runs `ok`**, latest 4.51 s / 18.02 s, type A at its certified optimum, peak memory 1.36 GB on D (single runs; the public instances run D21's code, so this checks timing and the wiring).

---

## 3. Experiment log

Machine IDs: see `NOTES.md` → "Machines". Team rule (2026-11-21): experiments committed by elalgil ran on `WIN-I5-120U`, those committed by eytanezer on `M4` (by the author of the commit that first added the results). From now on every entry states its machine itself (AGENTS.md §3).

| id | question | status | machine | files |
|---|---|---|---|---|
| S0 | Instance statistics: spectrum, matvec and eigensolver costs | done | M4 | `code/experiments/instance_stats.py`, `code/results/instance_stats.{json,log}`, NOTES.md |
| B0 | Baseline values and convergence (bench + official grader) | done | M4 (bench); WIN-I5-120U (`baseline_values_grader.json`) | `code/results/bench.json`, `bench_baselines.log`, `baseline_values_grader.json`, `objective_vs_time_*.png` |
| R1 | Pre-test: which start helps the baselines? | done | WIN-I5-120U | `docs/BASELINE_REVIEW.md` §8 |
| E1 | Quality and cost of each start | done | WIN-I5-120U | `code/results/stage1_e1.{json,log}` |
| E2 | End to end: {x0, spectral, sdr} × {gd, power}, both runs | done (D rows noisy, see O4) | WIN-I5-120U | `code/results/bench_stage1.{json,log}` |
| E3 | Sensitivity: init_frac, eigensolver, SDR rank | done | WIN-I5-120U | `code/results/stage1_e3.{json,log}` |
| E4 | Type A: local minima vs the SDP value | done | WIN-I5-120U | `code/results/stage1_e4.{json,log}` |
| E2b | Clean re-run of the disturbed D rows: gd vs spec_gd (resolves O4) | done | WIN-I5-120U | `code/results/bench_stage1_D_idle.{json,log}`, `bench_stage1_D2_rerun.{json,log}`, NOTES.md |
| E5 | O1 check: time-checked LOBPCG stays within budget? | done | WIN-I5-120U | `code/experiments/o1_lobpcg_timing.py`, `code/results/o1_lobpcg_timing.{json,log}`, `o1_grader_check.log` |
| V1 | Is `core.grad_theta` correct? (finite differences) | done | M4 | `code/experiments/check_gradient.py`, NOTES.md (Checks) |
| V2 | Power v2: is the loose λ ≥ λ_max, and is f monotone? | done | M4 | `code/experiments/check_power_monotone.py`, NOTES.md (Checks) |
| B1 | Baselines v2 (complex64 + fair power), all 12 × 2 runs | done | M4 | `code/results/bench.json`, `bench_baselines.log`, `values.json`, `objective_vs_time_*.png`; v1 archived as `*_v1_complex128.*` |
| G1 | Official grader on baselines v2, all 12 × 2 runs, plain and `--compare` | done | M4 | `code/results/official_{gd,power}{,_compare}.log` |
| E6 | Re-tune init_frac after the O1 fix (v1 complex128 GD) | done | WIN-I5-120U | `code/experiments/e6_init_frac.py`, `code/results/e6_init_frac.{json,log}` |
| E6b | init_frac on the v2 (complex64) GD, with gd from x0 back to back (part of O5) | done, C/D disturbed | WIN-I5-120U | `code/results/e6b_init_frac_v2.{json,log}` |
| V3 | Model v0.1 correctness: CD/MM monotone, D − A ⪰ 0, time limits, starts | done | WIN-I5-120U | `code/experiments/check_v01.py`, `code/results/check_v01.{json,log}` |
| E7 | Model v0.1 benchmark: gd, spec_gd and 5 v01 configurations, B_1/C_1/D_1, both runs, 2 repeats | done | WIN-I5-120U | `code/results/bench_v01_rep{1,2}.{json,log}`, NOTES.md |
| E8 | Should the 5 s and 20 s runs use different (start × main algorithm × start budget)? 16 combinations, B_1/C_1/D_1, 2 repeats | done | WIN-I5-120U | `code/experiments/e8_run_length.py` (run / report / selftest), `code/results/e8_run_length.{json,log}`, `e8_run_length_report.md` |
| E9 | O6 diagnosis: why L-BFGS stops early on N = 2048, and does complex128 continue? B_1/C_1, 2 seeds | done | M4 | `code/experiments/o6_diagnose.py`, `code/results/o6_diagnose.{json,log}` |
| E9b | Independent check of E9, plus the θ-Hessian at the stall point and an 8 s CD complex128 continuation; B_1/C_1, 2 seeds | done | M4 | `code/experiments/o6_hessian_check.py`, `code/results/o6_hessian_check.{json,log}`, `docs/O6_LBFGS_STALL_DIAGNOSIS.md` |
| E10 | Leftover time (O6 fix): default vs + complex128 continuation, + exploration from other starts, + perturbation; 9 B/C/D, both runs, 3 repeats | done | M4 | `code/experiments/e10_leftover_time.py`, `code/results/e10_leftover_time.{json,log}`, `e10_leftover_time_report.md`, `e10_sigma_pilot.log` |
| V4 | Is the stuck point a true trap, and where are the escape directions? λ_min(S), S = A − Diag(y), at a converged L-BFGS point; B_1/C_1/D_1 | done | WIN-I5-120U | `code/experiments/probe_escape_certificate.py`, `code/results/probe_escape_certificate.log`, `docs/local_minima_research.md` §3 |
| E11 | Escape the local minimum without restarting: rank-2 lift escape, certificate-guided kick, vs multi-start / random kick, paired from frozen stuck points | done (negative: no escape beats multi-start) | WIN-I5-120U | `code/experiments/e11_escape.py` (freeze / duel / report / selftest), `code/model_v0_2/{escape,after}.py`, `code/results/e11_{freeze,duel}.log`, `e11_escape.json`, `e11_escape_report.md`, `docs/local_minima_research.md` §5 |
| E11b | Why did the rank-2 escape gain 0.00%? Theory checks K1–K5 on 24 stuck points; rank-2 solver, rounding and relaxation checks K6–K8 on 6 | done (implementation: unconverged rank-2 descent + selection rule; theory holds; relaxation very loose) | WIN-I5-120U | `code/experiments/e11b_rank2_diagnosis.py`, `code/results/e11b_rank2_diagnosis.{json,log}` |
| E12 | Relax-and-round (rank-r L-BFGS → rounding → L-BFGS) vs "starts" at equal time: budgets 3/6/10 s, from the lift vs random, public + 8 held-out synthetic instances, rule fixed in advance | done (rule: relax_rand from R* = 10 s; but ≥ 10 s idle occurred at only 4/51 points, so see caveats) | WIN-I5-120U | `code/experiments/{e12_relax,make_heldout}.py`, `code/results/e12_{pilot,freeze,duel,report}.log`, `e12_pilot.json`, `e12_relax.json`, `e12_report{,_public,_synthetic}.md`, `heldout_params.json`, `docs/local_minima_research.md` §6 |
| E13 | Regimes: which measurable features separate A/B/C/D, and does sizing the stages from them help? d15 / d17 / regime / regime + start cap on 10 public + 5 synthetic mixed instances, both runs, 2 repeats | done | M4 | `code/experiments/e13_regimes.py`, `code/experiments/mixed_instances.py`, `code/model_v0_2/regime.py`, `code/results/e13_regimes.{json,log}`, `e13_regimes_report.md`, `e13_regime_grader_check.log` |
| E14 | Held-out check of D19 vs D17 / D15 on 12 new synthetic instances (N = 64–2048), rule fixed before the run | done (passes) | M4 | `code/experiments/e14_heldout.py`, `code/experiments/mixed_instances.py` (HELDOUT), `code/results/e14_heldout.{json,log}`, `e14_heldout_report.md` |
| E15 | Window LNS: can re-solving a window of the pulse (rest fixed) escape x*? Window-certificate scan on 9 B/C/D + duel vs starts at R = 6 s | done (negative: x* is the certified optimum of every window up to m = N/4; 0 windows accepted anywhere) | M4 | `code/model_v0_2/lns.py`, `code/experiments/e15_window_lns.py`, `code/results/e15_window_lns.{json,log}`, `e15_window_lns_report.md` |
| E16 | Cheaper relax-and-round: short warm-started rank-2 relaxation (spectral candidates, ~100 block products) + polish vs starts and E12's relax_rand at R = 2/3/6 s; E12's 51 points and rule | done (positive: qualifies at 3 s and 6 s, +1.6% / +2.5% over starts; D21 proposed) | M4 | `code/model_v0_2/after.py` (relax_spec), `escape.py` (max_evals), `code/experiments/e16_fast_relax.py`, `code/results/e16_{pilot,fast_relax}.json`, `e16_fast_relax.log`, `e16_fast_relax_report.md` |
| E17 | L-BFGS memory m ∈ {10, 20, 40, 80} on the v0.1.1 default (D19): fresh full runs, 9 public B/C/D + H1–H8, 3 seeds, both runs; rule fixed in advance (Track A1) | **closed, negative**: no m qualifies; m = 10 stays | WIN-I5-120U | `code/experiments/e17_lbfgs_memory.py`, `code/results/e17_lbfgs_memory.json`, `e17_run.log`, `e17_report{,_public,_synthetic}.md` |
| E18 | D21 re-check: full v0.1.1 solver, D21 (relax_spec when ≥ 3 s left and < 100 solves fit) vs D19; 9 public B/C/D + H1–H8 + E14's held-out H01–H12, 3 seeds, both runs; rule fixed in advance | **failed the rule** (short: c; long: a, c); default back to D19. Where D21 acted: +2.05% long (26/2 points). Failures are same-code noise | WIN-I5-120U | `code/experiments/e18_d21_check.py`, `code/results/e18_d21_check.json`, `e18_run.log`, `e18_report{,_public,_synthetic}.md` |
| E18b | D21 re-check, noise-aware: d19 vs d19 again (A/A control) vs d21, decided only on the points where D21's plan differs from D19's; 11 instances where D21 acted in E18 (B/C, H1–H3, H6, H7; new seeds 3–5) + 2 fresh (K2, K3); cut from 14 + 6 during the run to save time; rule fixed in advance | **passes → D21 adopted**: long +4.74% where D21 acts (11/2/0 instances, fresh +14.1%); short (e) only; after re-running one standby-hit point (team OK) | WIN-I5-120U | `code/experiments/e18b_d21_noise.py`, `code/results/e18b_d21_noise.json`, `e18b_run.log`, `e18b_report.md` |
| E19 | Track A2: wanted-signal starts (J > 0) added to the spectral candidate pool of the v0.1.1 default (D21); def / def again (A/A) / def+ws, decided on affected points; 12 J > 0 instances incl. 2 fresh (F2, F6), 3 seeds, both runs; rule revised before the run | **closed, negative**: no gain (affected points +0.13% short / +0.23% long ≈ A/A; 6/0 and 10/2 tied/better instances, none worse); wanted_starts stays off | WIN-I5-120U | `code/experiments/e19_wanted_starts.py`, `code/results/e19_wanted_starts.json`, `e19_run.log`, `e19_report.md` |
| E20 | Track B: relax_spec upgrades (phase-sweep rounding, polish-fit cap) vs relax_spec, with an A/A arm, decided on each arm's affected points; after-stage duel from frozen points, R = 3/6 s; public B/C/D + H1–H8 (seen) + fresh G1, G2 (N = 4096); rule revised before the run | **closed, negative**: no arm qualifies (fit +0.21% / +0.29%, sweep +0.01% / +0.14%, sweep+fit +0.22% / +0.21% at R = 3 / 6 s; all below +0.5%); relax_spec (D21) unchanged | WIN-I5-120U | `code/experiments/e20_relax_upgrades.py`, `code/results/e20_relax_upgrades.json`, `e20_run.log`, `e20_report.md` |
| E21a | Baseline profile of the v0.1.1 default per input type (barrage = public B_1/B_2, partial-band, spot, pulsed, swept, dominant, mixed; generated, N = 2048): regret vs best known (60 s reference), seed spread, A/A, dual-bound gap, path taken; selects the types with room for E21b; rule fixed in advance | done: all 7 types show room (rule did not prune: the 60 s reference has 3× the time); per type: **T6 dominant 50–58% regret and T3 spot are iteration-limited at N = 2048 (λ_max 583–702 vs 14)**; T2 partial-band most multi-basin (spread up to 6.9%) | WIN-I5-120U | `code/experiments/e21a_baseline_profile.py`, `code/experiments/regime_instances.py`, `code/results/e21a_baseline_profile.json`, `e21a_run.log`, `e21a_report.md` |
| E21b | Alternative paths per input type vs the default, with A/A: SDR multistart, time-frequency starts, smaller start share, relax+fit, Jacobi-preconditioned L-BFGS; types T1 (public B), T2 partial-band, T3 spot, T6 dominant; E21a's instances, seeds 2–3; exploration, rule fixed in advance | **candidates found**: time-frequency (quiet-path) starts on T6 dominant +31% and T3 spot +2–4% in both runs; start share 0.15 on T2 long +3.8%; preconditioner ≈ 0; confirmation = E22 | WIN-I5-120U | `code/experiments/e21b_paths.py`, `code/results/e21b_paths.json`, `e21b_run.log`, `e21b_report.md` |
| E22 | Confirmation of the regime switch "label dominant or spot → add tone/path starts" (E21b) on fresh instances: T6 ×3, T3 ×3 at N = 2048, T6 ×2 at N = 4096; default / default again (A/A) / switch; both runs; public safety check; rule fixed in advance | **passes → D22 adopted**: switched points +9.52% (5 s, 8/0 instances) and +6.09% (20 s, 6/2, just at 2 SE); N = 4096 +10.5% / +1.0%; public untouched by construction | WIN-I5-120U | `code/experiments/e22_regime_switch.py`, `code/results/e22_regime_switch.json`, `e22_run.log`, `e22_report.md` |
| E23 | Threshold sensitivity of the input-type switch: two generated gradients (dominance: n_eff ~550 → ~8; concentration: spread_f 0.93 → 0.47), 5 levels × 2 fresh instances, N = 2048; D21 / D21 again (A/A) / quiet-path start forced; both runs; proposes thresholds, changes no default; rule fixed in advance | done: **n_eff crossover between 26 and 101, today's 50 in its middle** (path +15–28% below, −12% to −22% above); rule proposes 8.1 (20 s, one underpowered level) → needs E24, not adopted; spread_f alone has no effect (0.00%) | WIN-I5-120U | `code/experiments/e23_thresholds.py`, `code/results/e23_thresholds.json`, `e23_run.log`, `e23_report.md` |
| FR | Final run: the submitted `code/solver.py` on all 12 public + 71 generated instances (every generated instance an experiment ran), both runs, through the grader's runner | done: **166/166 ok**, latest 4.50 s / 18.00 s, peak 1.8 GB | M4PRO | `code/experiments/final_run.py`, `code/results/final_run.{json,log}`, `final_run_report.md` |
| E25 | Start budget: spectral + L-BFGS (D15) with the start at 0.35 vs capped at 2 / 1 / 0.5 s; start f, final f, idle time; 9 B/C/D, both runs, 3 repeats | done | M4 | `code/experiments/e12_init_budget.py`, `code/results/e12_init_budget.{json,log}`, `e12_init_budget_report.md` |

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

### V1. Gradient check (2026-11-20, eytanezer)
* **Question:** is ∇_θ f = (2/N) Im(conj(x) ⊙ Ax) (`core.grad_theta`) correct, also in complex64?
* **Setup:** `experiments/check_gradient.py` on A_1 (N = 64). Central differences with h = 1e-6 in float64, for
  every coordinate, at x0 and at 5 random points. Error = max_n |g_n − fd_n| / max_n |fd_n|.
* **Result:** max relative error **1.2e-9** (complex128) and **2.1e-7** (complex64, i.e. float32 rounding).
* **Conclusion:** the gradient is correct. Any later solver that uses `grad_theta` can rely on it.

### V2. Power method v2: λ estimate and monotonicity (2026-11-20, eytanezer)
* **Question:** after D11, is 1.01 × the loose `eigsh` estimate still ≥ λ_max, and does f still never increase?
* **Setup:** `experiments/check_power_monotone.py`. Exact λ_max from the default `eigsh`. Every iterate of
  `run_power` (complex64) is re-evaluated in float64 with the original A. Instances A_1, A_2, B_1, C_1 (300 iterations)
  and D_1 (200 iterations). Apple M4.
* **Result:**
  * λ ≥ λ_max on all 5 instances, e.g. D_1: 13.3357 vs 13.2036. Cost 0.22 s vs 0.95 s exact.
  * B_1, C_1, D_1: **zero increases**.
  * A_1, A_2: 90–106 increases of at most 2e-7 (relative 6e-8), all after convergence, when f is constant to
    about 7 digits. That is float32 rounding wobble around the fixed point.
* **Conclusion:** the MM guarantee holds. The A wobble is far below the grader's 1e-4 tie tolerance.

### B1. Baselines v2 benchmark (2026-11-20, eytanezer)
* **Setup:**
  * `bench.py --solvers gd power`, all 12 instances, both runs, from x0.
  * Apple M4, nothing else of ours running on it. The teammate's experiments ran on the Windows laptop.
  * v1 (complex128, default `eigsh`) was archived as `results/bench_v1_complex128.json` and
    `objective_vs_time_*_v1_complex128.png`.
  * Then `make_values.py` (new) → `results/values.json`, and `plot_bench.py`.
* **Result** (full table in NOTES.md, "Results: baselines v2"):

  | | GD 5 s | power 5 s | GD 20 s | power 20 s |
  |---|---|---|---|---|
  | B | 0.0189–0.0220 | 0.0231–0.0292 | 0.0160–0.0170 | 0.0167–0.0186 |
  | C | 0.0180–0.0214 | 0.0194–0.0230 | 0.0147–0.0171 | 0.0159–0.0182 |
  | D | 0.0220–0.0267 | 0.0287–0.0344 | 0.0172–0.0191 | 0.0201–0.0208 |

  * Compared with v1 on the same machine: GD −10…−39%, power −15…−47%. The largest gains are on D.
  * Iterations per second rose 2–3.5×, more than complex64 alone (~2×) explains. v1 and v2 ran at different times,
    and the machine speed drifts (E2b saw 2–4× swings over minutes), so the v1→v2 gain is **not** a clean
    measurement of complex64.
  * A: same values as v1 to 7 digits.
* **Conclusion:** GD still beats power on every B/C/D row (by 4–25% at 5 s, 2–15% at 20 s). Type A is unchanged.

### G1. Official grader on baselines v2 (2026-11-20, eytanezer)
* **Setup:**
  * From `radar_package/`: `test_solver.py ../code/baseline_gd.py`, then the same for `baseline_power.py`, all 12
    instances, both runs.
  * Then both again with `--compare ../code/results/values.json`.
  * Four invocations back to back on the Apple M4, nothing else of ours running.
* **Result:**
  * **All 96 runs are "ok".** Return times are 4.50–4.57 s (short) and 18.00–18.07 s (long).
  * **Peak memory:**
    * A 237–412 MB (the interpreter, plus `Best.hist` growing to over 1M entries in the power long runs);
    * B/C 442–444 MB;
    * **D 1335 MB in both runs.**

    A direct `ru_maxrss` check on D_1 gives 54 MB after imports and 1334 MB right after `problem.load`, with no
    increase from either solver. So the peak is set by loading (A 268 MB + C 537 MB + temporaries), not by us.
  * `--compare` points: GD 75 / 75, power 41.7 / 41.7 (short / long). A ties everywhere.
  * **Official vs bench.py, same deterministic code:** median |diff| 3% (GD) / 4% (power), max 18% (GD, D_2 long)
    and 22% (power, B_1 short). The table is in NOTES.md ("Official runs").
* **Conclusion:** the baselines are grader-safe. Peak memory is dominated by the instance, not the solver.
  **Single runs can't separate solvers within ~10–20% of each other.** That is more evidence for O2/O3, and the
  reason O5 must be checked back to back.

### E6. Re-tune init_frac after the O1 fix (2026-11-20, elalgil)
* **Question:** now that the spectral start respects its budget (D10), which share of the time should it get?
  E3 tuned this with the old LOBPCG and in parallel with E2.
* **Setup:**
  * `experiments/e6_init_frac.py`: spectral + GD on B_1, C_1 and D_1.
  * Grids: short run frac ∈ {0.15, 0.25, 0.35, 0.5, 0.65}; long run frac ∈ {0.05, 0.1, 0.2, 0.3, 0.5}.
  * Two repeats, the second in reverse order, seeds 0 and 1. One process, nothing else of ours running.
  * **The GD phase was v1 (complex128):** the run started at 13:13, before D11 reached this checkout at 13:22,
    and Python had already imported `baselines.py`.
  * Windows laptop.
* **Result** (mean of the 2 repeats):

  | short run | 0.15 | 0.25 | 0.35 | 0.5 | 0.65 |
  |---|---|---|---|---|---|
  | B_1 | 0.0171 | 0.0172 | 0.0170 | 0.0179 | 0.0186 |
  | C_1 | 0.0174 | 0.0152 | **0.0141** | 0.0149 | 0.0162 |
  | D_1 | 0.0253 | 0.0227 | **0.0215** | 0.0220 | 0.0227 |

  | long run | 0.05 | 0.1 | 0.2 | 0.3 | 0.5 |
  |---|---|---|---|---|---|
  | B_1 | 0.0153 | 0.0146 | 0.0144 | 0.0153 | **0.0142** |
  | C_1 | 0.0139 | 0.0131 | 0.0147 † | 0.0132 † | **0.0130** † |
  | D_1 | 0.0178 | 0.0166 | 0.0202 † | 0.0165 | **0.0158** |

  * The short-run repeats agree closely: D_1 at 0.35 gave 0.02142 / 0.02148, and the evaluation counts per
    setting matched within a few %.
  * † In these cells one repeat ran during a machine slowdown, with 3–5× fewer GD evaluations (e.g. D_1 long
    0.2: 148 vs 688). Their means are not reliable.
* **Conclusion:**
  * **Short run: 0.35 is best on every instance.** 0.15 starves the start, and 0.5 or more starves GD.
  * **Long run: flat** over 0.1–0.5, within the noise. A slight edge for 0.5, which is not significant.
  * This led to D12.

### E6b. init_frac on the v2 (complex64) GD, with GD from x0 as a reference (2026-11-20, elalgil)
* **Question:**
  * Does the init_frac optimum move when the GD phase is the ~2× faster v2 GD (D11)?
  * Does spectral + GD still beat GD from x0 on v2 (O5)?
* **Setup:**
  * `e6_init_frac.py --out e6b_init_frac_v2 --with-gd --short 0.15 0.25 0.35 0.5 --long 0.1 0.3 0.5` on B_1,
    C_1 and D_1.
  * Two repeats, the second in reverse order. Plain GD from x0 (`baselines.run_gd`, v2) runs in the same
    sequence.
  * A partial copy of the result files was committed mid-run (373d13a); the final files replace it.
* **Machine:** **badly disturbed from the middle of C_1 on.** Within a repeat, the GD evaluation count fell
  4–17× (D_1 short: 425 → 25), from load outside our process. B_1 is clean.
* **Result:**
  * **B_1 (clean, both repeats agree within 1%):**

    | | gd from x0 | 0.15 | 0.25 | 0.35 | 0.5 |
    |---|---|---|---|---|---|
    | short | 0.0182 | 0.0160 | 0.0158 | **0.0154** | 0.0163 |

    | | gd from x0 | 0.1 | 0.3 | 0.5 |
    |---|---|---|---|---|
    | long | 0.0158 | 0.0141 | 0.0143 | **0.0135** |

  * **C_1 short, repeat 0, first three rows at normal speed:** gd 0.0187, 0.15 → 0.0161, 0.25 → 0.0135. The
    0.35 and 0.5 rows were slowed 5×, so they are not usable.
  * **D_1 short, repeat 0, first four rows at normal speed:** gd 0.0222, 0.15 → 0.0217, 0.25 → 0.0207,
    0.35 → **0.0193**. The 0.5 row was slowed.
  * **Long runs on C_1 and D_1:** too disturbed to compare. The speed changed between rows within each repeat.
* **Conclusion:**
  * On v2 the short-run optimum is still about 0.35. That supports D12.
  * O5, in part: on v2, spectral + GD beats GD from x0 in every clean comparison:
    * B_1: short +16%, long +15%;
    * C_1 short: +28%, at 0.25;
    * D_1 short: +13%.
  * The long runs on C and D still need a clean back-to-back check.
  * **Lesson:** this laptop is not usable for timing while other heavy apps run, because 5× slowdowns come and
    go within minutes. Run deciding experiments on an otherwise idle machine, or on the M4, and check the
    evaluation counts of every row.
  * **Likely cause, measured right after:** memory pressure.
    * Committed memory was 19.6 of 24.1 GB, with only 3.5 GB of RAM free.
    * Windows was compressing about 1 GB (the "Memory Compression" process).
    * Discord, Chrome, two VS Code windows and two Claude sessions were open.
    * A grader smoke check then hit `startup-timeout`: loading B_1 in the child took > 180 s, against 4–6 s
      normally. The retry a few minutes later was `ok` (4.51 s, 0.0170).
    * **Close the heavy apps before timing experiments on this laptop.**

### V3. Model v0.1 correctness checks (2026-11-20, elalgil)
* **Question:** are the new algorithms (D13) correct and safe before any performance comparison?
* **Setup:** `experiments/check_v01.py` on A_1, B_1 and C_1 (see its docstring), plus ad-hoc checks of the
  starts on D_1. Windows laptop.
* **Results:**
  * **Coordinate descent:**
    * monotone between sweeps (max relative increase 6.5e-8, float32 rounding);
    * on A_1 it ends at a coordinate-wise fixed point and reaches the certified optimum (gap 3.9e-9);
    * one sweep costs 9–13 ms on B/C, against 2.9 ms for a matvec (Python overhead);
    * one sweep from the chirp takes B_1 from 0.995 to 0.224.
  * **Gershgorin MM:**
    * D − A ⪰ 0 (λ_min(D − A) = 2.4 on A_1, 53.6 on B_1, 55.4 on C_1), and monotone.
    * D_n / λ_max ≈ 1.1 on A_1, but **4.3–6.5 on B/C**: its steps are ~5× shorter than the power baseline's.
    * Measured in a 2 s run: 0.060 (B_1) and 0.062 (C_1), far behind GD.
  * **L-BFGS:** returns at its deadline exactly (1.80 s of 1.80 s). From the chirp, 2 s gives 0.0147 (B_1) and
    0.0155 (C_1).
  * **Every configuration** returned by 4.51 s in the short run.
  * **Starts, after the fixes:**

    | | chirp | best tone | best path | spectral |
    |---|---|---|---|---|
    | A_1 | 0.598 | −0.190 | −1.458 | **−3.617** |
    | B_1 | 0.995 | 0.203 | **0.196** | 0.22 |
    | C_1 | 1.023 | 0.218 | **0.208** | 0.214 |
    | D_1 | 0.988 | **0.207** | 0.244 | ~0.21 (E5) |

    The tone takes ~0.01 s, and the path 0.25–0.45 s at N ≥ 2048.
* **Bugs found and fixed:**
  1. Merging stage histories after the deadline cost ~0.1 s on A (returns at 4.56–4.61 s). Fix: thin each
     history before merging (`utils.merge_best`).
  2. The quiet path was worse than the chirp: B_1 1.16–1.73, D_1 6.7. Two causes, both explained in the
     `inits.tf_density` docstring:
     * a frequency grid (45 bins) coarser than the long tones;
     * a width floor of the bin resolution, which ignored that a pulse holding a frequency collects a
       stationary interferer coherently. On D_1 the DP chose f = 0.4463, where 41 long tones sit.

     Fixes: F = min(N, 512) bins, and each source's own bandwidth. The tone occupancy was moved to the same
     FFT-convolution code, which took it from 0.5 s to 0.01 s.
* **First single-run indications** (short run, not a ranking; the machine was possibly busy):

  | | v01_lbfgs | v01_summary | v01_cd_lbfgs | v01_cd | v01_gd | v01_gmm |
  |---|---|---|---|---|---|---|
  | B_1 | **0.0144** | 0.0145 | 0.0152 | 0.0190 | 0.0211 | 0.0383 |
  | C_1 | 0.0147 | 0.0145 | **0.0142** | 0.0163 | 0.0205 | 0.0272 |

  For reference: stage 1 gave ~0.0154–0.0176 and the GD baseline v2 ~0.0182 on B_1 short (E6b). Final run on
  the fixed code (`results/check_v01.log`). The three configurations with L-BFGS are within ~7% of each other,
  which is inside the single-run noise.
* **Conclusion:**
  * The v0.1 code is correct and within time.
  * L-BFGS looks like the strongest new local solver, by a wide margin. That is plausible: the problem is badly
    conditioned (D3), and L-BFGS adapts to the curvature.
  * Gershgorin MM is slower than the power baseline on B/C/D, for the reason measured above. That answers
    summary experiment 3.
  * Next: a clean back-to-back benchmark to choose v0.1's default (`model_v0_1/README.md`, "Next").

### E7. Model v0.1 benchmark (2026-11-20, elalgil)
* **Question:** which v0.1 configuration should be the default, and how much does it gain over the GD
  baseline and over stage 1?
* **Setup:**
  * `bench.py --solvers gd spec_gd v01_lbfgs v01_summary v01_cd_lbfgs v01_cd v01_gd --only B_1.npz C_1.npz D_1.npz`,
    both runs.
  * Two repeats: the second with the solver order reversed (`bench_v01_rep{1,2}`).
  * `v01_gmm` was left out: V3 already showed it 2–3× behind.
  * Windows laptop under memory pressure (3.8 GB free; Chrome, VS Code and Discord running), no other Python.
  * Health check: GD's evaluation count matched between repeats (911–956 on B/C short, 942–965 on D long), and
    no run was late. (`v01_gd` shows exactly 502 evaluations because its merged history is thinned, so that
    count is not a speed signal.)
* **Result** (mean of the 2 repeats; full table in NOTES.md, "Results: model v0.1"):

  | | gd | spec_gd | v01_lbfgs | v01_summary | v01_cd_lbfgs | v01_cd | v01_gd |
  |---|---|---|---|---|---|---|---|
  | B_1 short | 0.0210 | 0.0171 | 0.0144 | **0.0142** | 0.0149 | 0.0181 | 0.0187 |
  | B_1 long | 0.0165 | 0.0143 | 0.0137 | **0.0136** | 0.0139 | 0.0156 | 0.0175 |
  | C_1 short | 0.0209 | 0.0177 | **0.0138** | 0.0143 | 0.0150 | 0.0174 | 0.0181 |
  | C_1 long | 0.0177 | 0.0127 | **0.0120** | 0.0122 | 0.0122 | 0.0128 | 0.0133 |
  | D_1 short | 0.0266 | 0.0263 | **0.0138** | 0.0169 | 0.0161 | 0.0195 | 0.0238 |
  | D_1 long | 0.0179 | 0.0148 | **0.0122** | 0.0122 | 0.0126 | 0.0143 | 0.0169 |

* **Conclusion:**
  * Every configuration that uses L-BFGS beats stage 1 on every row.
  * v01_lbfgs is best or within ~1% everywhere → D14.
  * Coordinate descent alone beats GD but not L-BFGS. As a pre-phase it doesn't help L-BFGS: v01_cd_lbfgs is
    behind v01_lbfgs on every row.
  * The portfolio alone, with GD (`v01_gd`), is no better than stage 1 on B/C (0.0187 vs 0.0171 on B_1 short).
    So the gain comes from the local solver, not from the extra starts.

### E8. Short vs long run: 16 combinations of start × main algorithm × start budget (2026-11-20, elalgil)
* **Question:** is the best (start, main algorithm, init_frac) different for the 5 s and the 20 s run?
* **Setup:**
  * `experiments/e8_run_length.py run --preset full`: B_1, C_1 and D_1, both runs, 2 repeats (the second in
    reverse order), one process.
  * Combinations:
    * references gd/chirp and gd/spectral;
    * {lbfgs, cd} × {chirp, spectral, tone, path, portfolio};
    * cd_lbfgs/{spectral, portfolio};
    * lbfgs/{spectral, portfolio} at init_frac 0.15.
  * The suite passed a self-test first (`selftest`: all 16 combinations, 1 s runs on A_1/B_1).
  * Windows laptop, 4.6 GB free.
* **Machine event:** one run (D_1 long, lbfgs/path, repeat 2) took **491 s**. The Windows power log shows the
  laptop in standby from 15:19:41 to 15:32:59. The run is dropped by the report.
  * There was also a standby from 13:39 to 13:54, which explains the mysterious slowdowns of E6b.
  * `time.perf_counter` keeps counting during standby. **Disable sleep during long experiments.**
* **Result:** the full tables are in `code/results/e8_run_length_report.md`. Mean regret (% above the best
  combination of each row, averaged over B_1/C_1/D_1):

  | combination | short | long |
  |---|---|---|
  | lbfgs / spectral / 0.35 | **2.4%** | **0.9%** |
  | lbfgs / portfolio / 0.35 (D14 default) | 4.0% | 2.5% |
  | lbfgs / chirp / 0.35 | 4.7% | 8.4% |
  | lbfgs / path / 0.35 | 3.7% | 9.1% |
  | lbfgs / tone / 0.35 | 5.6% | 12.3% |
  | cd_lbfgs / spectral / 0.35 | 11.9% | 2.6% |
  | cd / spectral / 0.35 | 29.4% | 10.5% |
  | gd / spectral / 0.35 (stage 1) | 46.2% | 17.6% |
  | gd / chirp / 0.35 (baseline) | 68.5% | 41.4% |

  The repeat spread was up to 7% (short) and 15% (long, lbfgs/spectral/0.15).
* **L-BFGS return times:**
  * In the long run on B_1 and C_1 (N = 2048), **every L-BFGS variant stops early**: spectral at 8.7–12.1 s,
    portfolio at 8.9–13.6 s, chirp at 6.0–6.7 s, path at 4.9–8.0 s, tone at 3.6–4.0 s, all of an 18 s budget.
    On D_1 (N = 4096) it uses all 18 s.
  * In the short run it uses its time, except from the tone start (3.3–4.0 s).
* **Conclusion:**
  * Same winner in both runs: **no need to branch on max_time** for the choice of start and algorithm → D15.
  * The real short/long difference is the idle time L-BFGS leaves in the long run → O6.
* **Report fix (2026-11-20, eytanezer):** the report's "Short vs long" lines printed the winner's mean regret
  (2.4% / 0.9%) as the cross regret. The script now compares the other run's winner with this run's winner per
  instance. The cross regret is 0.0% in both directions (same combination), as stated above. The tables are
  unchanged; `e8_run_length_report.md` was regenerated from the same json.

### E9. O6 diagnosis: is the long-run stall a local minimum? (2026-11-20, eytanezer)
* **Question:** on N = 2048 the default (`v01_lbfgs_spec`, D15) returns long before 18 s (O6). Why does L-BFGS
  stop, and is the stall point already a local minimum (then the idle time must go to exploration), or would double
  precision keep descending (then a complex128 continuation pays)?
* **Setup:** `experiments/o6_diagnose.py --seeds 0 1`: B_1 and C_1, the default pipeline with max_time 20, with
  scipy's `minimize` wrapped to log every L-BFGS call. At the returned x*: the float64 f, the phase-gradient norm,
  and the float32 rounding noise of f. Then two 5 s continuations from x*: L-BFGS in complex128 (every array in
  double), and the default complex64 L-BFGS as the control. Apple M4, one thread, `caffeinate -i`, otherwise idle
  (load ~1.3, no other Python job).
* **Result:**

  | inst / seed | returned | f* | ‖g‖ at x* (at x0) | float32 noise of f | gain, complex128 5 s | gain, complex64 5 s |
  |---|---|---|---|---|---|---|
  | B_1 / 0 | 6.40 s | 0.0134967 | 4.2e-6 (5.1e-2) | 5.0e-7 rel. | **1.08e-2** (1.80 s used) | 2.6e-9 |
  | B_1 / 1 | 8.31 s | 0.0134329 | 7.2e-6 | 9.2e-7 rel. | **2.20e-3** (2.96 s) | −3.7e-9 |
  | C_1 / 0 | 7.15 s | 0.0121833 | 2.9e-6 | 1.1e-6 rel. | 3.0e-5 (1.43 s) | 1.5e-6 |
  | C_1 / 1 | 6.89 s | 0.0119291 | 2.2e-6 | 1.0e-6 rel. | 8.2e-6 (1.40 s) | 1.2e-7 |

  (gain = relative decrease of the float64 f.)
  * **Why it stops:** the first L-BFGS call runs 1–3 s, then ends with "CONVERGENCE: RELATIVE REDUCTION OF F <=
    FACTR*EPSMCH" (once "ABNORMAL" in the line search). With ftol = 0 that test fires when the float32 f does
    not decrease at all. Each of the 20 restarts then does 1–2 iterations and stops the same way (~0.3 s in all),
    and the solver returns. **The cause in O6 is confirmed: float32 resolution**, not a time or iteration limit.
    The message is mostly the ftol test, not the line-search failure that O6 guessed.
  * The complex64 control gains nothing (≤ 1.5e-6): restarting in single precision is useless.
  * **complex128 continues on B_1 by 0.2–1.1%**, above the grader's 1e-4 tie tolerance, in under 3 s. On C_1 it
    gains only 1e-5–3e-5, below the tie tolerance. After 1.4–3 s complex128 L-BFGS also stops (‖g‖ ≈ 2e-10):
    then x* is a true local minimum, and about 9–11 s of the 18 s are still unused.
  * On the M4 the default returns even earlier (6.4–8.3 s) than on the Windows laptop in E8 (8.7–12.1 s).
  * The two seeds (different LOBPCG blocks) end 0.5% apart on B_1 and **2.1% apart on C_1**: different spectral
    starts reach different local minima.
* **Conclusion:**
  * The stall is float32 resolution. On B_1 the float32 stall point is *not* yet a local minimum: a complex128
    continuation is worth 0.2–1.1% there, and it is cheap (≤ 3 s). On C_1 it is already a local minimum.
  * Even after the complex128 continuation, ~9–11 s of the long run remain unused on N = 2048. Only exploration
    (other starts, perturbations) can use that, and the seed-to-seed spread (up to 2.1%) shows there are better
    local minima to find.
  * Proposed fix (not implemented yet): when complex64 L-BFGS stalls, continue in complex128 from the best point;
    when that stalls too, spend the rest on exploration. Neither branches on max_time: both are triggered by time
    left after convergence.
  * Caveats: 2 instances, 2 seeds, one machine. Whether the short run stalls too (the first call took 1.0–2.9 s
    here, against ~2.9 s of L-BFGS time in the short run) was not measured.

### E9b. Independent check of E9, with the Hessian at the stall point (2026-11-20, leeronmohaban)
* **Question:** the same as E9, run independently and before reading it. Two additions: is the stall point a
  local minimum or a saddle point on the torus, and does exact coordinate descent continue where L-BFGS stops?
* **Setup:**
  * `experiments/o6_hessian_check.py`: B_1 and C_1, seeds 0 and 1, the default pipeline with max_time 20. scipy is
    logged per call.
  * At x*: the float32 noise of f, and the gradient in float32 against float64.
  * The θ-Hessian, H v = (2/N)[Re(conj(x) ⊙ A(x ⊙ v)) − Re(conj(x) ⊙ Ax) ⊙ v], with the global-phase zero mode
    removed. Its extreme eigenvalues are found by Lanczos, offline.
  * 8 s continuations from x*: L-BFGS complex128, CD complex128, and L-BFGS complex64 as the control.
  * Apple M4, one thread, idle.
  * The full write-up is in `docs/O6_LBFGS_STALL_DIAGNOSIS.md`.
* **Result:**

  | inst / seed | returned | f* (float64) | ‖g‖ at start → at x* | Hessian λ_min / λ_max | gain, complex128 L-BFGS or CD, 8 s |
  |---|---|---|---|---|---|
  | B_1 / 0 | 6.1 s | 0.0129469 | 2.3e-2 → 4.0e-6 | 6.4e-7 / 7.5e-3 | 1.3e-5 |
  | C_1 / 0 | 6.0 s | 0.0116133 | 2.3e-2 → 4.2e-6 | 1.5e-6 / 5.9e-3 | 1.0e-5 |
  | B_1 / 1 | 6.4 s | 0.0132591 | 2.3e-2 → 5.6e-6 | 5.1e-7 / 7.5e-3 | 1.6e-5 |
  | C_1 / 1 | 5.9 s | 0.0115222 | 2.4e-2 → 3.6e-6 | 2.4e-7 / 5.8e-3 | 2.6e-5 |

  * The stop mechanism agrees with E9. The first scipy call does all the work: 1,000–1,300 iterations in
    0.7–0.85 s, ending with the ftol test or once with "ABNORMAL". The restarts then do 0–1 iterations each.
  * The long run spends ~5.1 s on the spectral start (init_frac 0.35), which is far past its plateau of
    ~1.5–2 s (E5). So about 12 s of 18 s were idle in these runs.
  * **All the θ-Hessian eigenvalues are positive**, so x* is a flat local minimum (condition ~10⁴), not a saddle
    point.
  * In these 4 runs the complex128 continuation gained only 0.001–0.003%, below the tie rule. E9 found
    0.2–1.1% on B_1 in its runs.
  * There was one exception, B_1 seed 1: the first restart, with L-BFGS memory reset, gained 2.3% in complex64.
  * The seeds end 2.4% apart on B_1 and 0.8% apart on C_1.
* **Conclusion:**
  * **The gain from complex128 depends on the basin.** Sometimes the float32 stop is already at the minimum, and
    sometimes it is early. E10's aggregate (−0.8% to −1.35%, better on 8/9 instances) is the reliable estimate,
    not these 4 runs.
  * **This explains why kicks fail and restarts win.** A positive-definite θ-Hessian means that no small rank-1
    move escapes. This agrees with V4, where escape directions exist only in the rank-2 lift. The lever is a
    different basin, which E10's "starts" exploits.
  * **One lever is still untested:** cap the spectral start near its plateau when exploration is on, which would
    give about 40% more exploration runs in the long run.
  * The write-up's §5–7 were written before E10 had been read, so they propose what E10 already tested.

### E10. What to do with the time L-BFGS leaves unused (2026-11-20, eytanezer)
* **Question:** after E9, which use of the idle time pays: a complex128 continuation alone, or that plus an
  exploration stage (L-BFGS from other starts, or from perturbations of the best point)?
* **Code (all off by default; D15 unchanged):**
  * `local_lbfgs.run_lbfgs(double_on_stall, stop_on_stall)`: continue in complex128 when complex64 stalls; return
    when the final precision stalls instead of 20 restarts.
  * `init_spectral.spectral_start(keep=...)`: optionally returns every candidate (the runners-up).
  * `pipeline.run_pipeline(explore_left="starts"|"perturb", lbfgs_kw=...)`: if the main L-BFGS returns with time
    left, run L-BFGS (complex64 → complex128 → stop) from further starts until the time is up, keep the best.
    "starts": spectral runners-up by f, then tone, then path. "perturb": best point × exp(i σ ξ), ξ ~ N(0, 1).
    Triggered by time left, not by max_time or type.
  * Configurations `v01_spec_f64`, `v01_spec_f64_starts`, `v01_spec_f64_perturb` (σ = 1 rad).
* **σ pilot** (`results/e10_sigma_pilot.log`, B_1/C_1 long, 1 seed): with σ = 0.1 and 0.3 every perturbed run
  fell back into the same minimum; σ = 1.0 found 0.01315 (B_1) and 0.01096 (C_1). Not a tuning, only a choice.
* **Setup:** `experiments/e10_leftover_time.py run --repeats 3`: all 9 public B/C/D instances, both runs, 4
  configurations, 3 repeats (rotated order, seed = repeat), 216 runs. Apple M4, one thread, `caffeinate -i`,
  otherwise idle. No late run, no exception.
* **Result** (mean change of f against the default, over the 9 instances; full tables in
  `results/e10_leftover_time_report.md` and NOTES.md):

  | configuration | short run | better/tie/worse | long run | better/tie/worse |
  |---|---|---|---|---|
  | + complex128 continuation (`v01_spec_f64`) | −1.35% | 8/0/1 | −0.82% | 8/1/0 |
  | + explore other starts (`v01_spec_f64_starts`) | **−2.09%** | 8/0/1 | **−3.41%** | **9/0/0** |
  | + explore perturbations (`v01_spec_f64_perturb`) | −0.84% | 7/0/2 | −2.88% | 9/0/0 |

  * Long run, by type, "starts": B −2.0 to −3.1%, C −6.3 to −8.5%, D −0.4 to −0.6%.
  * **The default stalls on D too:** in the long run on the M4 it returns at 12.4 s on average (E8 on the Windows
    laptop saw D use all 18 s). The complex128 continuation then runs to ~17.8 s.
  * In the short run complex64 stalls at 2.5–2.9 s on B/C, so the continuation helps there too; exploration
    rarely gets time to start (0.3–0.7 runs).
  * The default's own repeat spread is 1–20% (C_2 short 20%, C_3 13–15%): the start is time-dependent (D10),
    so single per-instance differences are not significant. What is consistent: "starts" is better on 9/9
    instances in the long run, and its mean gain (3.4%) is above the typical B/D spread.
* **Conclusion:**
  * The idle time is worth using, and exploration beats a precision fix alone: **"starts" is the best variant
    in both runs** (−2.1% short, −3.4% long). Perturbation is close in the long run (−2.9%) and weaker in the
    short run.
  * The gain is largest on C (−6 to −9% long), where different starts reach clearly different minima.
  * Caveats: one machine (the M4 is faster than the laptop, so it has more idle time); 3 repeats against a
    spread up to 20%; σ chosen from a single pilot; the D_3 short run is +1.1% worse with "starts" (within its
    0.9% spread × noise of the other configurations, but not explained).
  * → proposed D17 (not applied).

### V4. Escape certificate at the stuck point (2026-11-20, elalgil)
* **Question:** the team asked for a way to *escape* the local minimum instead of restarting (E10's winner). Is the
  point where L-BFGS stops a true trap, and does the theory give an escape direction?
* **Setup:** `experiments/probe_escape_certificate.py` on B_1, C_1 and D_1.
  * Spectral start, then L-BFGS + complex128 continuation until it stalls (‖∇f‖ 3e-10 to 3e-7).
  * Then the 5 lowest eigenpairs of S = A − Diag(y), with y_n = Re(conj(x_n)(Ax)_n), by dense eigh (offline).
  * Theory: Boumal 2015 (arXiv 1506.00575), Thm 3.3 / Cor. 3.10. The complex form is derived in
    `docs/local_minima_research.md`.
* **Result:**
  * λ_min(S) = −0.0548 (B_1), −0.0591 (C_1) and −0.0477 (D_1), and the 5 lowest eigenvalues are all negative.
  * The certified lower bound Σy/N + λ_min(S) is negative (−0.036 to −0.048), so it is useless as a gap
    measure.
  * The escape eigenvector puts 65% of its energy in 10% of the samples, on all three instances.
* **Conclusion:**
  * The stuck point is provably not global, and the rank-2 relaxation has strict-descent directions out of it,
    localized in time. No small rank-1 move escapes, which explains why random kicks need σ ≈ 1 rad and why
    restarts beat them (E10).
  * This motivates two directed escapes: the rank-2 lift (the "Riemannian staircase" step) and a kick guided by
    the certificate eigenvector. E11 is designed in `docs/local_minima_research.md` §5 and not implemented.

### E11. Escape the local minimum without restarting? (2026-11-20, elalgil; model v0.2)
* **Question (team):** instead of restarting L-BFGS from other starts (E10's winner, D17), can a *directed escape*
  from the stuck point do better? Candidates: the rank-2 lift along the escape eigenvector of S (Boumal's
  staircase step, V4), the certificate-guided kick, and the random-window kick (the control for the guidance).
  E10's multi-start and random kick serve as the references. Design: `docs/local_minima_research.md` §5.
* **Setup:** `experiments/e11_escape.py freeze` then `duel`.
  * 9 B/C/D instances × 2 runs × 4 seeds = 72 frozen stuck points (v0.2 main stage: spectral start, then L-BFGS
    complex64 → complex128 → stall).
  * From each point, all 7 strategies with exactly the point's leftover time R, on a fresh clock: 504 duels.
  * Windows laptop on AC, kept awake by the script (`SetThreadExecutionState`), with Chrome, VS Code and Discord
    open (3.7 GB RAM free) and `mouse.py` idle.
  * No late runs, no errors.
* **Where there was idle time at all (this laptop):**
  * **Short run: none.** At 35 of 36 points, L-BFGS used the whole 4.5 s (R = 0; one point had 0.5 s).
  * **Long run on D: none.** At all 12 points the main stage, including the complex128 continuation, used all
    18 s.
  * **Long run on B/C:** R = 2.8–10.1 s, 7.2 s on average. All comparisons below use these 24 points (6
    instances × 4 seeds).
  * Because of this, the pre-registered rule (≥ 0.5% over "starts" and better on ≥ 7 of 9 instances) is applied
    with the same proportion over the 6 instances that had idle time: ≥ 5 of 6. The report excludes points with
    R < 0.5 s and lists them.
* **Result** (long run, B/C; `results/e11_escape_report.md`):

  | strategy | gain over f* | B | C | paired vs starts | points won/tied/lost vs starts | instances better/worse |
  |---|---|---|---|---|---|---|
  | **starts** (E10, D17) | **+3.04%** | 0.70% | **5.38%** | – | – | – |
  | rank2_starts (escape half, starts half) | +2.87% | 0.68% | 5.06% | −0.19% | 0/18/6 | 0/6 |
  | perturb (σ = 1) | +1.42% | **0.97%** | 1.86% | −1.92% | 12/1/11 | 3/3 |
  | guided kick | +0.89% | 0.63% | 1.14% | −2.46% | 10/3/11 | 3/3 |
  | window kick | +0.14% | 0.00% | 0.28% | −3.24% | 1/12/11 | 0/5 |
  | **rank2** (lift escape) | **0.00%** | 0.00% | 0.00% | −3.38% | 0/12/12 | 0/6 |
  | none | 0 | 0 | 0 | −3.38% | 0/12/12 | 0/5 |

* **What happened to the rank-2 escape:**
  * It found a negative eigenvalue and "improved" at 19 of 24 points (first improvement at 6.0 s on average),
    but each improvement was below 0.01%, under the grader's tie tolerance.
  * After the rank-2 descent, the rounding back to |x_n| = 1 and L-BFGS, it lands in **the same basin**.
  * The theory's descent is real but second order and tiny (about −3e-5 in f at the best lift size, selftest).
    Rounding to rank 1 undoes it.
  * Each attempt also costs ~2 s: the eigenvectors ~1–1.5 s, then the rank-2 descent and L-BFGS.
* **Conclusion** (read with the caveats below; this is evidence from 6 public instances, not a general law):
  * **The directed escapes did not work here.** The rank-2 lift gained 0.00%, the guided kick +0.89%, and both
    lost to both blind methods on these instances. The certificate proves the point is not global, but the
    directions it gives led back to the same basin. This is the clearest result of E11, because it holds on B and
    on C.
  * **Between the two blind methods, E11 does not pick a clear winner.**
    * "starts" has the higher mean (+3.0% vs +1.4% for "perturb"), but that mean comes almost entirely from C
      (+5.4% vs +1.9%).
    * On B the order is reversed (perturb +0.97%, starts +0.70%), and neither difference is significant: 3
      instances better and 3 worse, 12/1/11 points.
    * The C advantage rests on 3 instances of one type, so it is not a basis for a general rule. It shows that on
      *C-like* instances different starts reach very different minima. Whether the hidden instances, 4 of which
      mix types, behave more like B or like C is unknown.
  * **Decision rule:** no escape strategy qualifies to replace "starts". That is a statement about the escapes, not
    proof that "starts" is the best possible use of the time.
  * **What this means for D17:** it is consistent with D17 on a second machine (E10 on the M4, E11 on the
    Windows laptop), but it does not *confirm* "starts" over "perturb" in general. A hybrid (some restarts, some
    kicks) and a check on held-out instances that were never used for these choices should come before D17 is
    finalized (see the overfitting principle in §4).
  * **The idle time is machine-dependent.** On this laptop the short run and D never have any; on the M4 they had
    some (E10). An after-convergence stage must therefore be triggered by time left (as D17 is), never assumed.
* **Caveats:**
  * 6 instances (2 types) with idle time, 4 seeds each, one machine.
  * Gains are measured from frozen points, so the main-stage noise is removed, but the instance-to-instance
    variation is not.
  * The kick size σ = 1 comes from a single E10 pilot.
  * The rank-2 escape was tested in one form (one lift per eigenvector, ≤ 0.8 s of rank-2 descent). A longer or
    higher-rank version was not tested.
* **What could still be tried (not planned):** a longer rank-2 descent before rounding, or a higher rank (the full
  staircase), so that the relaxed point moves far enough to round into a different basin. The cost per attempt is
  already ~2 s against ~7 s of idle time, so the outlook is poor.
* **Correction (E11b, 2026-11-20):** the explanation above ("rounding undoes a tiny second-order descent") is wrong
  as a statement about the method. The 0.00% came from the implementation: the rank-2 descent was stopped after
  17–18 gradient steps, so Y never left [x*, 0]. Solved properly, the relaxation drops 58–92% below f*, and
  rounding + L-BFGS from it found better minima at 34 of 36 tries. See E11b. The E11 table itself stands: it
  measures the rank-2 strategy as implemented.

### E11b. Why did the rank-2 escape gain 0.00% in E11? Bug, or theory that does not fit? (2026-11-20, elalgil)
* **Question (team):** the theory (Boumal's staircase, V4) promises a strict descent out of x*, yet "rank2" never
  improved. Is the implementation wrong, or does the theory not match our problem?
* **Setup:** `experiments/e11b_rank2_diagnosis.py`, offline, complex128 and dense linear algebra, on the 24 E11
  long-run stuck points of B/C (exactly where "rank2" ran). Windows laptop, 1 thread, kept awake. No timing claims.
  * Checks K1–K5 on all 24 points: one per promise of the theory (see the script docstring).
  * Deep checks K6–K8 on seed 0 of each of the 6 instances: the rank-2 descent with three solvers from the same
    lift, rounding + L-BFGS polish, a random-kick control, and the relaxation's own bound.
* **Result 1: the theory is applied correctly, and every promise holds (all 24 points).**
  * x* is a critical point: ‖∇_θ f‖ = 1.6e-10 to 4.1e-10, ‖S x*‖/‖A x*‖ ≤ 2.3e-7. So y and S are the right ones.
  * λ_min(S) = −0.049 to −0.058 by dense eigh, and all 8 lowest eigenvalues are negative. The complex64 LOBPCG
    values that E11 used agree within 4% (they are upper bounds, as expected).
  * x* is a true rank-1 local minimum: the θ-Hessian has the global-phase zero, and then 4e-4 to 1.7e-3 > 0
    (agrees with E9b). So no small phase move escapes, as V4 said.
  * The escape direction is not a phase move in disguise: |Σ (conj(x_n) u_n)²| = 0.03–0.33 (1 would mean a rank-1
    move). It is a genuinely complex second waveform, concentrated in time (64–68% of its energy in 10% of the
    samples).
  * The lift behaves exactly as derived: (F(Y_t) − f*)/t² at t = 1e-3 equals λ_min to 3 digits on every point.
* **Result 2: the rank-2 descent was not solved. This is the cause of the 0.00%.** From the same lift:

  | rank-2 solver (from the lift) | steps | relaxed F below f* | σ₂/σ₁ of Y | rows using column 2 (>10%) |
  |---|---|---|---|---|
  | E11's call: Riemannian GD, complex64, 0.8 s | 17–18 | 0.2–1.5% | 0.02–0.06 | ≤ 0.3% |
  | same GD, complex128, 20 s | ~1500 | 37–65% | 0.62–0.72 | 72–77% |
  | L-BFGS on Y = rownorm(Z), complex128, 20 s (gradient checked, rel. error ≤ 1e-6) | ~2800 evals | **58–92%** | 0.89–0.99 | 86–91% |

  * The lift starts next to a saddle of the rank-2 problem, where the gradient is tiny. Gradient descent leaves a
    saddle slowly, and 18 steps barely move it. So the relaxed point was still ≈ [x*, 0], and rounding could only
    return x*. The first explanation (the E11 entry above, and a short probe with 0.8 s and 5 s of GD) took this
    unconverged state for the shape of the relaxation. That was wrong.
  * Even the 20 s L-BFGS point is not SDP-optimal: λ_min(A − Diag(y₂)) = −0.009 to −0.011 there, so the staircase
    would continue to rank 3.
* **Result 3: from a converged rank-2 point, rounding + L-BFGS finds better minima.**
  * The roundings themselves are poor (best f is 6.5–9.8× f*, overlap with x* 0.18–0.65). But L-BFGS from them
    improves on x* at **34 of 36 tries**. The best per point: B_1 +8.8%, B_2 +3.9%, B_3 +6.0%, C_1 +5.7%,
    C_2 +7.4%, C_3 +20.9%. The minima reached are far from x* (overlap 0.07–0.57): new basins.
  * Control, 6 random σ = 1 kicks per point polished the same way: the best per point is +0.2% to +3.3%, and they
    mostly stay near x* (overlap 0.63–1.0).
  * From E11's unconverged Y, the far roundings polish to −4% to −46% (essentially random starts), and the nearest
    one is x* itself.
* **Result 4: the relaxation is very loose on these instances. This is the part where the theory does not "fit".**
  * Rank 8, L-BFGS, 30 s from random: F = 0.0030–0.0031 on B (77% below f*), and negative on C (−0.0002 to
    −0.0017).
  * The certified lower bound Σy/N + λ_min(A − Diag(y)) from that point is 0.0022 on B (f* is 82–84% above it),
    and negative on C. So the gap to the global optimum is unknown, and it may be large.
  * Consequence: the theorem promises descent *in the relaxation*. It says nothing about a better rank-1 point,
    and here the relaxed optimum is far from rank 1. So the staircase step does not work as a local "escape that
    keeps x*". It works as a *start generator*: a good relaxed point, randomized rounding, then L-BFGS.
* **Also found, a precision bug in `after._Tracker` (O7):** it compares the L-BFGS best value, which is evaluated
  in complex64 (error ±0.07–1.8e-6 relative, K5), with the exact f* and a threshold of 1e-9. In E11, all 19 of
  rank2's "improvements" were this noise. The final exact f was worse than f* by ≤ 2.1e-6 (below the grader's
  1e-4 tie, so no score effect). The control-flow effect was real: after each fake improvement, rank2 recomputed
  the eigenvectors and retried u1, instead of moving on to u2–u4. The other strategies' real gains were large,
  but the bug applies to them too (rank2_starts: 10 rows).
* **Conclusion:**
  * Not a theory error. The theorem's promises all hold on our problem.
  * Two implementation errors made the escape a no-op: an unconverged rank-2 descent (0.8 s of gradient descent),
    and polishing only the lowest-f rounding (which then is x*). A third (O7) wasted its attempts.
  * The mismatch between theory and problem is the very loose relaxation. A rank-2 point that really descends is
    far from x*, so it is a restart from a good relaxed point, not a local escape.
* **Caveats:**
  * Deep checks on 6 points only (seed 0), B/C only (N = 2048), not D, and no held-out instances.
  * The good results used 20 s of rank-2 descent plus up to 6 × 4 s of polishing. That is more than the 2.8–10 s
    idle time E11 measured. Whether a *time-limited* version beats "starts" is **not** shown.
  * Not tested: whether starting from the lift (x*) matters at all, or a random rank-2 start does as well. If it
    does not matter, this is the stage-1 SDR start again (D7/D9 dropped it with 1.3 s of GD and a GD polish),
    now with a converged relaxation and an L-BFGS polish.
* **Next (proposed, not run):** a time-to-gain experiment. Rank-2 (or rank-r) L-BFGS for budgets of 1–10 s, from
  the lift and from random; round; polish the best few. Compare with "starts" and "perturb" at equal total time,
  on B/C/D and on held-out synthetic instances, with the decision rule fixed in advance.
* **Files:** `code/experiments/e11b_rank2_diagnosis.py`, `code/results/e11b_rank2_diagnosis.{json,log}`.

### E12. Relax and round vs "starts" at equal time (2026-11-20, elalgil)
* **Question:** E11b showed that a *converged* rank-2 relaxation, rounded and polished, finds better minima, but it
  used ~40 s. With a fixed time budget R after the stall, does relax-and-round beat "starts" (D17)? Does it matter
  whether it starts from the lift of x* (`relax_lift`) or from a random point (`relax_rand`)?
* **Setup** (design and rule fixed before the run: `docs/local_minima_research.md` §6):
  * Paired from frozen long-run stuck points. Every arm gets a fresh clock of exactly R ∈ {3, 6, 10} s. Arms:
    `starts` (reference), `perturb`, `relax_lift`, `relax_rand` (`model_v0_2.after`, with O7 fixed).
  * Decision points: 9 public B/C/D × seeds 1–3 (E11's points), and **8 synthetic held-out instances H1–H8** × seeds
    0–2, generated by `experiments/make_heldout.py`. The 8 include unseen sizes and mixed types: H5 is C + D, H6 has
    N = 3072 and J = 8, H7 is A + B, H8 has K = N/4. 51 points, 612 runs.
  * The pilot on B_1/C_1/D_1 seed 0 (never a decision point) fixed the relaxation: rank 2, complex64 only, ρ = 0.7
    (70% of R for the relaxed solve). It was chosen by the "cheapest within 0.5% of the best" rule: rank 4 /
    ρ = 0.5 had +3.33% against +2.96%.
  * Rule, per arm and budget: (a) mean paired gain over starts ≥ 0.5%; (b) better on ≥ 2/3 of the instances; (c)
    worst instance ≥ −1%; (d) held-out mean > 0. R* is the smallest budget from which the arm qualifies at every
    larger budget.
  * Machine: the laptop, one thread, nothing else running, kept awake. No late returns (0 of 612).
* **Result** (`results/e12_report.md`; mean paired gain over starts, and the rule (a, b, c, d)):

  | R | perturb | relax_lift | relax_rand |
  |---|---|---|---|
  | 3 s | −1.58% ✗✗✗✗ | −0.76% ✗✗✗✗ | −0.48% ✗✗✗✗ |
  | 6 s | −1.78% ✗✗✗✗ | +0.47% ✗✗✗✗ | **+2.22% ✓✗✓✓** (11/17 instances better, 12 needed) |
  | 10 s | −1.76% ✗✗✗✗ | +3.43% ✓✗✓✓ | **+3.70% ✓✓✓✓** (14/17 better, worst H4 −0.57%) |

  * **Pre-registered verdict: `relax_rand` when the time left is ≥ R* = 10 s, `starts` otherwise.** The random
    start is as good as the lift or better at every budget. So the escape does not use x*: it is a good-start
    generator, as E11b suggested.
  * Split by source, with the new `--data` flag (below):
    * public only: relax_rand and relax_lift both pass (a)–(c) from 6 s (+2.03% / +1.90%, 6/9 better, none worse).
    * synthetic only: no arm qualifies, because (b) fails at every budget (at most 5/8 better).
  * The perturbation loses at every budget, mostly on C (−4% to −7%) and on H5.
* **Caveats** (what this does **not** show):
  * **The budget at which it qualifies rarely occurs.** Only 4 of 51 points had ≥ 10 s idle in their own 20 s run:
    H3 seed 0 and the three trivial H7 points. No public point did. 22/51 had ≥ 6 s, and 29/51 had ≥ 3 s. On this
    laptop the adopted rule would almost never fire.
  * **Rule (b) counts ties as "not better", and some ties cannot be won.**
    * H8: f* ≈ 1e-11 to 1e-13, the global optimum.
    * H7: f* = −1.2377 at all 3 seeds, almost surely the global optimum (one strong wanted chirp).
    * D_1–D_3 and H4 at R = 6: the N = 4096 relaxed solve takes 4.2 s and leaves time for one polish only, so they
      gain 0.00%.
    * At R = 6 the 6 instances that were not better are exactly these, ties at ±0.00%. None is worse.
  * **Relative gains near f = 0 are inflated.** H5 seed 0 has f* = −4.8e-4. A difference of 1e-3 in f is +84%
    there (R = 10), so H5 (+27.9%) dominates the synthetic mean. The rule is unchanged without H5 at R = 10. The
    synthetic mean without H5 is about +2.3%.
  * The ranges of the synthetic instances come from the public ones (`make_heldout.py`), so they are "not tuned
    on", not independent. The arms' parameters (ρ, rank, the number of candidates) were piloted on public points
    only.
  * One machine, one run per point. 3 seeds per instance.
* **Conclusion:**
  * Relax-and-round with a random start is the best use of the leftover time when there is enough of it (≥ 6 s
    on public data, ≥ 10 s by the full pre-registered rule). Below 3 s it should not be used.
  * The pre-registered rule adopts it from 10 s. In practice that changes almost nothing on this machine.
  * Using 6 s instead would be a choice made **after** seeing the data, so it needs new evidence: fresh points,
    with the tie problem of (b) fixed in the rule beforehand.
  * Nothing in the solver has changed: the long workflow still uses `starts`. **The team decided on 2026-11-20 to
    keep D17 for now.**
* **Data flag (added after the run, at the team's request):**
  * `e12_relax.py freeze|duel|report --data public|synthetic|all`, default `all`, the pre-registered design.
  * Every row of `e12_relax.json` carries `"source": "public" | "synthetic"`. The 612 existing rows were tagged
    afterwards; no number changed.
  * A report on a subset goes to `e12_report_<data>.md`. With `--data public`, rule (d) is marked n/a, and the
    verdict says it is not the pre-registered rule.
  * The report also prints how many points actually had ≥ R s idle.
  * The regenerated `all` report has the same numbers as the original one.
* **Files:** `code/experiments/e12_relax.py`, `code/experiments/make_heldout.py`,
  `code/results/e12_{pilot,freeze,duel,report}.log`, `e12_pilot.json`, `e12_relax.json`,
  `e12_report{,_public,_synthetic}.md`, `heldout_params.json`. H*.npz and the e12 stall points are not committed
  (.gitignore). Regenerate them with `make_heldout.py` and `e12_relax.py freeze`.

### E13. Regimes: what separates the instance types, and does a regime-aware solver help? (2026-11-20, eytanezer)
* **Question:** the four types behave very differently. Which *measurable* quantities separate them (no
  `param.kind`, AGENTS.md), what is the right lever in each regime, and does a solver that sizes its stages from
  those measurements beat D15 and D17, also on mixed instances we have never seen (the held-out check of §4)?
* **Features** (cheap, measured inside the call; `regime.features`):

  | | N | block product N×8 (M4) | wanted strength w = N·max b² | rank ratio (K+J)/N | what it implies |
  |---|---|---|---|---|---|
  | A | 64 | ~µs | **4.0** | 0.27 | SDP tight, global optimum in ms (D6) |
  | B | 2048 | 1.5 ms | 0 | 2.0 | L-BFGS converges in ~1–3 s, then idle time (O6) |
  | C | 2048 | 1.5 ms | 0.035 (16 signals, 0.56 in all) | 2.0 | behaves like B, with more basin spread (E10, E11) |
  | D | 4096 | 6.2 ms | 0 | 2.0 | iteration-limited: L-BFGS does not converge in 5 s |

  w is the most one wanted signal can lower f, against the interference total of ~1. It separates A (strong)
  from C (weak) by a factor of ~100.
* **Synthetic mixed instances** (`experiments/mixed_instances.py`): sources resampled from a public instance and
  rescaled in time to the target N (τ and L scale with N, f stays, β·N stays), K = 2N, amplitudes normalized to
  Σ‖c‖² = N (f(x0) = 0.94–0.98 on every mix, as for the public ones). Wanted signals strong (A-like, w = 4) or
  weak (C-like, 16 × w = 0.035). Mixes: **AB** N = 64 crowded (seeds 0, 1), **AC** N = 64 crowded + strong wanted,
  **BA** N = 2048 crowded + strong wanted, **CD** N = 4096 crowded + 16 weak wanted.
* **Pilot findings** (one-off, before the benchmark):
  * **A strong wanted signal makes the problem easy at any N.** The dual certificate (E4) closes on AC (λ_min(S) =
    1e-8) and on BA, N = 2048 (λ_min(S) = −4e-7, bound = f to 6 digits): globally optimal, every configuration
    ties.
  * **Small N without a strong wanted signal is not easy.** On AB the SDP bound is 0.0068–0.0100 (Burer–Monteiro
    r = 24, dual-certified), against 0.0126–0.0173 reached: the SDP is not tight (rank 3–4).
  * On AB, the best local minimum is reached by only 0.2–5% of starts. ~300–470 L-BFGS solves fit in 4 s at
    N = 64. Seed 1: fresh SDR-rounded or random starts reach 0.017290, perturbing the best point (σ = 1) only
    0.018951.
  * The spectral start's f_start on the M4 (2 seeds): 0.28 at 15 block products, 0.22 at 60, 0.21 at 120,
    0.20 at 240, on B_1, C_1 and D_1 alike. The 0.35 share gives it ~250 products (D short) to ~4000 (B long).
* **Setup:** `experiments/e13_regimes.py run --repeats 2`, 15 instances (A_1, B_1–3, C_1–3, D_1–3, AB, AB1, AC,
  BA, CD) × 2 runs × 4 configurations × 2 repeats = 240 runs, rotated order, seed = repeat:
  * `d15`: v02_lbfgs_spec (the default);
  * `d17`: v02_spec_f64_starts (proposed D17);
  * `reg`: `regime.run_regime(start_cap=None)`, i.e. d17 + "auto" exploration once the starts list is used up
    (SDR multistart if ≥ 100 more solves fit, else perturb);
  * `reg_cap`: the same, with the spectral start capped at 200 block products.

  Apple M4, one thread, `caffeinate -i`, nothing else of ours running. **No late run** (max 4.52 s / 18.02 s).
* **Result** (mean of 2 repeats, change against d15; full tables in `results/e13_regimes_report.md` and NOTES.md):

  | | d17 short | reg short | reg_cap short | d17 long | reg long | reg_cap long |
  |---|---|---|---|---|---|---|
  | A_1, AC, BA (strong wanted) | 0 | 0 | 0 | 0 | 0 | 0 |
  | AB / AB1 (small N, crowded) | −12.9 / −15.9% | **−13.2 / −19.8%** | −13.2 / −19.8% | −12.9 / −15.9% | **−13.2 / −19.8%** | −13.2 / −19.8% |
  | B, mean of 3 | −1.4% | +0.1% | +1.2% | −2.5% | −2.6% | +1.0% |
  | C, mean of 3 | −6.6% | −5.9% | **+17.8%** | −4.6% | −4.7% | **+19.9%** |
  | D, mean of 3 | +0.4% | +0.2% | +0.5% | −0.3% | +1.1% | +2.0% |
  | CD (f < 0, small) | −20% | +19% | +4% | +0.1% | +2.0% | +2.1% |

* **Reading it:**
  * **Strong wanted signal (A, AC, BA): solved.** Certified optimal, all tie.
  * **Small N crowded (AB): the regime that matters most, and the one D15 handles worst.** D15 returns after
    0.01 s and gives away 13–20%. D17's extra starts recover most of it, but rep 1 lands worse (AB 0.012701,
    AB1 0.018951). `reg` uses the remaining ~4 s / ~18 s for 350–2000 SDR-rounded solves and reaches 0.012595 /
    0.017290 in **all 4 runs** of each instance: better and seed-independent.
  * **N ≥ 2048 (B, C, D, BA, CD): `reg` never reached its new stage.** The starts list was never used up (0–6
    of ~13 starts ran). So `reg` and `d17` run the same algorithm there. Their gaps come only from a different
    random stream (the feature measurement draws from the rng first), and they **measure the seed noise:** up to
    4–5% per instance mean on C_2 and B_3, and CD short −0.0036 vs −0.0018. D17's gains over D15 are of the same
    size as this noise per instance and only hold in aggregate, as E10 found.
  * **The start cap is clearly worse.** It lost on 8 (short) and 9 (long) of 15 instances, by 7–30% on C, and is
    rejected. Surprise: f_start had plateaued (0.21 vs 0.20), but a longer LOBPCG still gives a better *subspace*,
    and L-BFGS from it ends in better basins. f_start is not a good proxy for the start's value. This also settles
    E9b's "untested lever" (negative).
  * **D (iteration-limited):** nothing tested here moves it beyond the noise.
* **Official grader** (`results/e13_regime_grader_check.log`, `solver_v02_regime.py`): all `ok`. A_1
  −3.650098 (4.45 s / 17.95 s); B_1 0.012931 / 0.012870; C_1 0.012015 / 0.010764; D_1 0.012323 / 0.011480
  (4.51 s / 18.01 s). Memory unchanged (1353 MB on D, set by loading).
* **Conclusion:**
  * The useful regime variables are **how many local solves fit** (time per solve) and **wanted-signal
    strength**. N alone is not the variable: a strong wanted signal makes N = 2048 as easy as A.
  * Per regime: strong wanted → nothing to gain; small N crowded → sampling-based exploration (SDR multistart):
    equal to D17 where D17 found the best minimum (rep 0), 0.8% and 8.8% better where it did not (rep 1), so it
    removes D17's seed dependence; N = 2048 crowded → D17's starts list, the
    rest is noise; N = 4096 → iteration-limited, no lever found here.
  * → D19 proposed (D17 + SDR multistart when ≥ 100 solves fit). At N ≥ 2048 it is D17 exactly.
* **Caveats:** the mixes are our guess at "combined types" (the hidden generator is unknown); AB has 2 seeds; 2
  repeats against a seed spread of up to 5% at N ≥ 2048; one machine (the M4, faster than the grader may be).
  The threshold of 100 solves and the BM rank 16 were not tuned.

### E14. Held-out check of D19 (2026-11-20, eytanezer; rule fixed before the run)
* **Question:** does D19 (E13's `reg`) beat D17 and D15 on instances that were **never used** to build or judge it?
  E13's small-N evidence came from one synthetic mix (AB, 2 samples), so it may be overfit to that case.
* **Frozen before the run (nothing is tuned on E14):** D19 = `regime.run_regime(start_cap=None)` with
  MANY_SOLVES = 100 and BM rank 16, unchanged from E13. D17 = `v02_spec_f64_starts`, D15 = `v02_lbfgs_spec`.
* **Held-out instances** (`experiments/mixed_instances.py`, `HELDOUT`; none is an E13 instance; generator seeds
  10–21; sources and wanted signals from public instances other than the ones E13 used where possible):

  | id | N | sources (K) | wanted | what it probes |
  |---|---|---|---|---|
  | H01–H03 | 64 | crowded 2N, from B_2 / C_3 / D_2 | none | E13's AB case with new sources |
  | H04 | 64 | crowded 2N, from B_3 | 16 weak (C_2) | new mix: small N + C-like wanted |
  | H05 | 64 | sparse 16, from A_2 | none | new mix: A without its wanted signal |
  | H06 | 64 | sparse 16, from A_3 | 16 weak (C_3) | new mix: sparse + weak wanted |
  | H07–H10 | 128 / 256 / 512 / 1024 | crowded 2N, from D_3 / C_2 / B_3 / D_3 | none | sizes where D19's switch (≥ 100 solves) may flip |
  | H11 | 2048 | crowded 2N, from D_2 | none | a new B-like instance: D19 must behave as D17 |
  | H12 | 64 | half-density N, from B_2 | none | a less crowded small band |

* **Setup:** 12 instances × 2 runs × 3 configurations × 3 seeds, rotated order. Apple M4, one thread, caffeinate.
* **Decision rule (pre-registered).** Per instance and run, compare the mean over the 3 seeds; "worse" or
  "better" means beyond the grader's 1e-4 relative tie. D19 is adopted over D17 only if **all** hold:
  * R1: no late return and no error in any run;
  * R2: in each run length, D19 is worse than D17 on at most 1 of 12 instances, and never by more than 1%;
  * R3: the mean change against D17 over the 12 instances is ≤ 0 in both run lengths, and ≤ −0.5% in at least
    one;
  * R4: on H11 (N = 2048) the new stage never starts (its log shows only the starts list), so D19 = D17 there.

  The same rules are reported against D15, for the case where D17 is not adopted.
* **Result** (`experiments/e14_heldout.py`, 216 runs, Apple M4, idle, caffeinate; **no late run, no error**;
  full tables in `results/e14_heldout_report.md` and NOTES.md). Mean over 3 seeds:

  | id | N | D15 | D17 | D19 | D19 vs D17 (short / long) | D19's extra stage |
  |---|---|---|---|---|---|---|
  | H01 | 64 | 0.022928 | 0.020843 | **0.019217** | −7.8% / −7.8% | sdr |
  | H02 | 64 | 0.023260 | 0.022962 | **0.022149** | −3.5% / −3.5% | sdr |
  | H03 | 64 | 0.015289 | 0.010640 | **0.010231** | −3.8% / −3.8% | sdr |
  | H04 | 64 | 0.018146 | 0.005712 | 0.005712 | tie / tie | sdr |
  | H05 | 64 | 2.4e-7 | 6.0e-8 | 3.2e-8 / 1.8e-8 | (f ≈ 0 for all: not meaningful) | sdr |
  | H06 | 64 | −0.054279 | −0.054279 | −0.054279 | tie / tie | sdr |
  | H07 | 128 | 0.020897 | 0.020018 | **0.016974 / 0.016962** | −15.2% / −15.3% | sdr |
  | H08 | 256 | 0.015567 | 0.014849 | **0.013482 / 0.013621** | −9.2% / −8.3% | perturb (short), sdr (long) |
  | H09 | 512 | 0.009471 | 0.009353 | 0.009116 / 0.009344 | −2.5% / −0.1% | perturb (short), sdr (long) |
  | H10 | 1024 | 0.007980 | 0.007693 / 0.007654 | 0.007690 / 0.007568 | −0.05% / −1.1% (noise) | none (short), perturb (long) |
  | H11 | 2048 | 0.005399 / 0.005396 | 0.005384 / 0.005292 | 0.005365 / 0.005274 | −0.4% / −0.3% (noise) | none |
  | H12 | 64 | 0.002424 | 0.002038 | **0.001550 / 0.001459** | −24.0% / −28.4% | sdr |

  (One value where short and long agree; "short / long" otherwise. D15 and D17 return early at N ≤ 512, so their
  short and long values coincide.)
* **Decision rule:** D19 vs D17: R1 pass, R2 pass (worse on 0 of 12 in both runs), R3 pass, R4 pass (H11: the
  new stage never started in any run) → **adopt**. D19 vs D15: R1–R3 pass → **adopt**.
* **Reading it (what the numbers do and do not show):**
  * Without H05 (f ≈ 1e-7 everywhere, so relative changes there are meaningless), D19 is −6.1% / −6.3% against
    D17 (median −3.5%) and −18% against D15 (median −13%). The rule's headline means (−9.4% / −11.6%) are
    inflated by H05.
  * **The gain is where the new stage runs: N ≤ 512.** At N = 1024 and 2048 the stage runs rarely or never, and
    D19's gaps to D17 (≤ 1.1%) are below the seed spread (1–3e-4), i.e. noise, as R4 intended.
  * **Where SDR multistart runs, D19 is seed-independent:** its spread over 3 seeds is ~1e-8, against up to 3e-3
    for D17 and up to 9e-3 for D15. That is the robustness a single graded run needs.
  * The switch flips where E13 could not test it: at N = 256–512 the short run picks perturb and the long run
    sdr (more solves fit). Both choices beat D17 there, so the threshold of 100 is not knife-edge.
  * It holds on mix types E13 never saw (weak wanted at small N, sparse sources, half-density band), and on
    sources from five other public instances.
* **What it does not show:**
  * All held-out instances come from **our own generator** (the same rescaling idea as E13), so an assumption
    built into the generator would be shared by both experiments. The hidden mixes may also be at N = 2048 or
    4096, where D19 is D17 and gains nothing.
  * One machine (the M4). On a slower grader fewer solves fit, so the switch picks perturb more often (at
    N = 256–512 both beat D17 here).
  * 3 seeds per instance.
* **Status:** done. D19 passes its pre-registered rule against both D17 and D15.

### E15. Window large-neighbourhood search (2026-11-21, eytanezer)
* **Question:** can we improve the stuck point x* by keeping most of it fixed and re-solving one window of the pulse
  globally? This is idea 1 of `docs/literature_escape_survey.md` (large neighbourhood search, Pisinger & Ropke 2010;
  De Maio et al. 2008's similarity constraint is the radar version). The hope: the window sub-problem is small, where
  our SDR multistart is strong (E13/E14), and the method needs no restart, so it could also work on D.
* **Method** (`model_v0_2/lns.py`, strategy `lns` in `after.py`):
  * fix x outside a window W of m samples; with b = (Ax)_W − A_WW x_W, the window problem is again a unimodular QP
    after homogenization: z = [x_W; t], M = [[A_WW, b], [bᴴ, 0]], min zᴴMz, size m + 1;
  * solve it by Burer–Monteiro rank 16 + Gaussian rounding + small L-BFGS; accept only a decrease (f monotone, exact
    complex128 bookkeeping), then polish with full L-BFGS.
* **Prototype (B_1, seed 0 long-run stuck point, R = 6 s, M4):** `starts` +3.55%. LNS with m = 64/128/256 (contiguous or
  scattered), 15–57 windows and 1.8k–10.7k sub-solves per run: **0 windows accepted, +0.00%**. Also 0 with m = 768
  and m = 1024 (only 3–6 windows fit).
* **Why (found by the certificate, not by tuning):** the window sub-problem has its own dual certificate
  S_sub = M − Diag(y_z), y_z = Re(conj(z0)(M z0)) (Boumal 2015, as in E4/V4). On B_1, with λ_min(S) = −0.052 and
  297 negative eigenvalues of the full S, **every** window with m ≤ 512 (25% of N) had S_sub ⪰ 0 (λ_min = 0 to machine
  precision): 20/20 random contiguous windows per size, and also the guided window (the m samples with the most
  negative-eigenspace energy). So x* is the **proven global optimum of every such window**: no sub-solver can improve
  it. Negative sub-curvature appeared only at m = 1024 (half the pulse), where the "sub-problem" is as hard as a restart.
* **Full run** (Apple M4, idle, caffeinate, 1 thread; `results/e15_window_lns_report.md`):
  `experiments/e15_window_lns.py cert` (same scan, m = 64–2048, all 9 B/C/D, seed 0) and
  `duel` (starts vs lns m = 128 vs lns m = N/2 at R = 6 s, 1 thread). Rule fixed before the run: if no window with
  m ≤ N/4 has negative sub-curvature on any instance, small-window LNS is closed; a full E12-style duel only if an lns arm
  beats starts on ≥ 5 of 9 instances.
* **Result:**
  * Certificate scan, all 9 instances: **0/20 contiguous windows with negative sub-curvature for every m ≤ 512 on
    B/C and every m ≤ 1024 on D, i.e. up to N/4**; the guided window is PSD there too. The first negative windows
    appear at m = 768 on B/C (0–1 of 20) and m = 1536 on D (0–1 of 20); at m = N/2 (B/C) or m = N (D) all are
    negative. So x* is the proven global optimum of every window of up to a quarter of the pulse, on every instance.
  * The full S has 274–297 negative eigenvalues on B/C and 584–598 on D (≈ 14% of N; V4 had seen "≥ 5" with a
    small LOBPCG block). Their joint energy is **not** concentrated: the top 10% of samples hold 22–25% of it
    (V4's 64–68% was for u_1 alone).
  * Duel at R = 6 s: starts +0.00% to +8.11% (mean +2.9%); lns_small (m = 128, ~29 windows, ~5k sub-solves) and
    lns_half (m = N/2, 4–6 windows) **+0.00% on 9/9, 0 windows accepted**. lns_half overran R by up to 0.17 s on D
    (the rank-16 sub-solve at m = 2048 overshoots its 1 s slice); irrelevant here, but it would need a fix if used.
* **Conclusion:** both pre-registered conditions fail, so window LNS is **closed**. The reason is structural, not a
  weak sub-solver: x*'s non-optimality is spread over the whole pulse (hundreds of delocalized negative directions),
  and any fixed-rest neighbourhood small enough to be cheap is already solved to global optimality by x* itself. This
  is the strongest explanation so far of why kicks and window kicks (E10, E11) lose to restarts: escaping x* needs
  changing more than a quarter of the samples at once, which is a restart in all but name. Slide material: one table
  (the certificate scan) proves it. It also argues against idea 2 of the survey (splicing minima in time windows),
  since a time splice is a window move.
* **Files:** `code/model_v0_2/lns.py`, `after.py` (strategy `lns`), `code/experiments/e15_window_lns.py`,
  `code/results/e15_window_lns.{json,log}`, `e15_window_lns_report.md`.

### E16. Cheaper relax and round (2026-11-21, eytanezer)
* **Question:** E12's relax_rand beats starts at R ≥ 6 s but loses at 3 s, and the idle time is usually small. Can a
  much cheaper relaxation keep the gain at R = 2–3 s? (Idea 3 of `docs/literature_escape_survey.md`.)
* **Where E12's time went:** rho = 0.7 of R on the rank-2 L-BFGS (4.2 s, ~1000 block products at R = 6 s), then
  one polish (1.6–3 s at N = 2048). At R = 3 s the polish never finished.
* **Curve (scratch run, B_1 and C_1 seed 0, M4):** relaxation time T → f after rounding + one polish, gain over f*:

  | start | T = 0.25 s | 0.5 s | 1 s | 2 s | 4 s |
  |---|---|---|---|---|---|
  | random, B_1 | −1.05% | +1.25% | +5.24% | +7.65% | +5.80% |
  | spectral pair, B_1 | **+6.47%** | +4.75% | +6.42% | +7.32% | +8.65% |
  | random, C_1 | −6.29% | +3.44% | +11.39% | +8.79% | +11.34% |
  | spectral pair, C_1 | **+5.28%** | +5.56% | +5.20% | +11.47% | +7.10% |

  "Spectral pair" means Y0 = rownorm([c1, c2]), the two best spectral candidates, which the main stage has already
  computed. They have F0 ≈ 0.20, against ≈ 1.0 for a random start. So the warm start is good after ~100 block
  products, where the random one is still worse than x*. Beyond ~0.5–1 s the gain is noisy and flat, and the polish
  becomes the cost.
* **Method** (`after.py` strategy `relax_spec`, a backward-compatible extension of `_relax`):
  * round k starts from the spectral candidates 2k, 2k+1, with complex noise 0.3 from round 1 on;
  * the relaxed solve is capped at `max_evals` block products (new optional argument of `escape.solve_rank_lbfgs`);
  * the best `per_relax` roundings are polished, then a new round starts.
  * E12's behaviour is unchanged: the defaults are None.
* **Design** (`experiments/e16_fast_relax.py`; E12's protocol, so the numbers are comparable):
  * points: the same 51 decision points as E12 (public seeds 1–3, H1–H8 seeds 0–2, frozen 20 s stuck points);
  * budgets R = 2, 3, 6 s; arms starts / relax_rand (E12 setting) / relax_fast.
  * Pilot: on seed 0 of B_1, C_1, D_1 at R = 3 s, grid start {spec, rand} × max_evals {50, 100, 200} ×
    per_relax {1, 4}. Choose the highest mean gain; within 0.5%, prefer fewer evals, then per_relax 1, then spec.
  * Decision rule = E12's (a)–(d) against starts, fixed before the duel. Also reported: relax_fast vs relax_rand at 6 s.
  * Smoke (B_1 s0, R = 3 s): spec/100/1 +4.39%, rand/100/4 +0.00%, relax_rand +5.62%, starts +3.55%. All returned at
    3.00 s. Single point, so this is only a correctness check.
* **Pilot** (`results/e16_pilot.json`; mean gain over f* at R = 3 s, 3 points):
  * spec starts: e200 +4.70–4.77%, e100 +3.53%, e50 +1.61–2.61%.
  * random starts: ≤ +0.43%. The warm start is what makes it work.
  * Chosen by the rule: spec, max_evals 200, per_relax 1. p4 was +0.07%, within 0.5%.
* **Duel** (`results/e16_fast_relax_report.md`; M4, idle, caffeinate, 1 thread; 459 runs, 0 late, 0 errors). Paired
  gain over starts:

  | R | relax_rand (E12 setting) | relax_fast | relax_fast better/worse instances | held-out only | rule (a,b,c,d) |
  |---|---|---|---|---|---|
  | 2 s | +1.08% | +1.38% | 8/2 (7 ties) | +0.81% | ✓ ✗ ✓ ✓ |
  | 3 s | +1.17% | **+1.59%** | 12/1 | +1.25% | ✓ ✓ ✓ ✓ |
  | 6 s | +1.58% | **+2.45%** | 14/1 | +1.99% | ✓ ✓ ✓ ✓ |

  * The largest gains are on C: C_1 +8–10% and C_2 +4–8% over starts. Another is H5 (mixed C + D) at 6 s, +11.6%.
  * D needs 6 s: there it is +0.25% to +0.92%. At 2–3 s it ties, because no polish fits after the relaxation.
  * relax_rand fails rule (b) or (c) at every budget here. Its 3 s value (+1.17%) is better than in E12 (−0.48%),
    because this machine is faster and fits a polish.
* **Conclusion:** the cheap version qualifies from R* = 3 s and beats the expensive one where both fit. Note that
  34/51 points had ≥ 3 s idle, against 4/51 with ≥ 10 s. The gain comes from two things:
  * the warm start, which makes 200 products enough;
  * the time freed for the polish.
  * The same spectral candidates that "starts" polishes directly are better used as a rank-2 relaxation's start.
  * **D21 proposed.**

### E17. L-BFGS memory on the v0.1.1 default (2026-11-21, elalgil; Track A1, design and rule fixed before the run)
* **Question:** scipy's L-BFGS memory m = 10 (maxcor) was never tuned (D14). Does m = 20, 40 or 80 make the default
  solver D19 better, in both runs? Why it might: the problem is badly conditioned (curvature ~0.01 to ~14, D3), and
  the m correction pairs are L-BFGS's only model of that curvature. Why it might not: a larger m costs more per
  iteration. In the smoke test (B_1 short, not a result) m = 80 took 4.0 ms per evaluation against 2.7 ms for
  m = 10, so 786 evaluations against 1171 in the same 4.5 s.
* **Setup:**
  * Arms m ∈ {10 (reference), 20, 40, 80}, set through the new `model_v0_1_1.local_lbfgs.DEFAULT_MEMORY`. Every
    L-BFGS run of the solver reads it: main descent, starts, perturbation, SDR multistart. The default stays 10.
  * Each run is a complete `regime.run_regime(param, T, start_cap=None, seed)` call (the `solver_v011.py` path), so
    the memory affects the whole descent, not only a stage. T = 5 s and 20 s.
  * Paired by (instance, seed, T); arm order rotated.
  * Points: 9 public B/C/D and 8 synthetic H1–H8, seeds 0–2: 408 runs. A_1 is a sanity point only (m = 10 and
    80; it must stay at −3.650098).
  * Machine `WIN-I5-120U` (stored in the JSON), one thread, kept awake, nothing else running. About 1.6 h.
* **Rule** (in the script's docstring; for each run length and each m ≠ 10):
  * The paired gain is g = (f_10 − f_m) / max(|f_10|, 1e-3). The floor keeps f ≈ 0 instances (H5, H8) from
    dominating (E12 caveat).
  * (a) mean g ≥ +0.5%.
  * (b) better on ≥ 2/3 of the *non-tied* instances, where an instance is tied if |its mean g| < 0.1%. Unlike E12's
    (b), ties do not count as losses.
  * (c) worst instance mean ≥ −1%.
  * (d) public-only and synthetic-only means both > 0.
  * (e) no return after T, and none after 0.9 T + 0.1 s.
  * **Adoption:** an m that qualifies in **both** runs (one setting, as D15). Among several, the highest mean of
    the two runs, except that a smaller m within 0.3% of it wins. Otherwise m = 10 stays. A one-run qualifier is
    reported, not adopted.
* **Result (WIN-I5-120U, 2026-11-21, one thread, kept awake, idle; 408 runs + 4 sanity runs, 0 late):**

  | run | m | mean g | better / tied / worse | worst instance | public mean | synthetic mean | rule (a,b,c,d,e) |
  |---|---|---|---|---|---|---|---|
  | short | 20 | +0.81% | 5/4/8 | C_2 −2.75% | +0.28% | +1.42% | ✓ ✗ ✗ ✓ ✓ |
  | short | 40 | −0.44% | 5/4/8 | C_3 −5.53% | −0.97% | +0.16% | ✗ ✗ ✗ ✗ ✓ |
  | short | 80 | −1.49% | 4/3/10 | C_3 −7.80% | −1.34% | −1.67% | ✗ ✗ ✗ ✗ ✓ |
  | long | 20 | −2.09% | 6/2/9 | H5 −28.19% | −0.86% | −3.48% | ✗ ✗ ✗ ✗ ✓ |
  | long | 40 | +0.48% | 7/3/7 | H3 −3.24% | −0.20% | +1.26% | ✗ ✗ ✗ ✗ ✓ |
  | long | 80 | +0.12% | 8/2/7 | C_1 −2.96% | −0.11% | +0.37% | ✗ ✗ ✗ ✗ ✓ |

  * **Decision by the rule: no m qualifies in either run, so m = 10 stays** (`DEFAULT_MEMORY = 10`, no default
    change). A_1 stays at −3.650098 with m = 10 and 80.
  * **No signal, only noise.** No m wins on rule (b) anywhere. The signs flip between the runs (m = 20: +0.81%
    short, −2.09% long), and the per-instance results flip too (C_1 +5.6% short, −6.8% long at m = 20). The
    per-seed spread of g is 6–13% (31 of 51 m = 20 pairs differ by > 1%). The mechanism: a different m sends the
    descent from the same start into a different local minimum, so f varies by a few percent whatever m is, and
    the multistart stages repeat that. The memory does not change *how good* the minima found are.
  * **The cost side is real:** the median time per evaluation rises with m (short: 2.39 ms at m = 10, 2.70 ms at
    m = 80; long: 2.33 → 3.09 ms), so m = 80 makes ~16–18% fewer evaluations (median ratio 0.82–0.84). Nothing
    buys that back. Per-evaluation times above are this laptop's, not comparable to M4.
  * **What it does not show:** the H5 swings (+12.6% / −28.2%) are an f ≈ 0 instance even after the 1e-3 floor;
    they decide no rule here. Only 3 seeds and one machine; M4 was not run. On M4 the matvec is faster, so the
    O(mN) L-BFGS overhead is a larger share of each evaluation, which would make large m look worse, not better.
  * **Conclusion:** Track A1 is closed, negative. The L-BFGS memory is not a lever for this problem. Further gains
    must come from where the descent starts (A2) or from more starts (A3).
* **Files:** `code/experiments/e17_lbfgs_memory.py`, `code/results/e17_lbfgs_memory.json`, `e17_run.log`,
  `e17_report{,_public,_synthetic}.md`.

### E18. D21 re-check on the full v0.1.1 solver (2026-11-23, elalgil; design and rule fixed before the run)
* **Question:** does the full v0.1.1 solver with D21 beat D19 in complete grading-path runs on the slower machine?
  E16 measured the after stage alone (frozen 20 s stuck points, R = 2/3/6 s), on M4, on N = 2048–4096 only. E18
  checks what E16 could not: (1) the real time left after the main stage, (2) the second machine (AGENTS.md: a
  default change is checked on the slower machine), (3) instances E16 never saw, including N = 64–1024, where D21's
  switch meets D19's SDR multistart.
* **Setup:**
  * Arms: d19 = `run_regime(after=("starts", "auto"))` (previous default), d21 = `run_regime(after="d21")` (new
    default, `solver_v011.py`). Both `start_cap=None`, same seed, so the spectral start and the main L-BFGS are the
    same and the arms differ in the after stage. Order alternated per seed.
  * T = 5 s and 20 s, fresh complete calls, f exact.
  * Points, seeds 0–2: public B/C/D 1–3 (E16's instances, a machine re-check), H1–H8 (E16's synthetic instances),
    and **E14's H01–H12** (N = 64–2048, mixed types; never used by E16, so D21's held-out set). A_1 is a sanity point.
    348 runs, about 75 min.
  * Machine `WIN-I5-120U` (in the JSON), one thread, kept awake, nothing else running.
* **Rule** (in the script's docstring). g = (f_d19 − f_d21) / max(|f_d19|, 1e-3), per-instance means, tie
  |mean| < 0.1%:
  * Long run: (a) mean g ≥ +0.5%; (b) better on ≥ 2/3 of the non-tied instances; (c) worst instance ≥ −1%;
    (d) public mean > 0 and held-out e14 mean ≥ −0.1%.
  * Short run (D21 rarely triggers): (a') mean g ≥ −0.1%; (c); (d') e14 mean ≥ −0.1%.
  * Both: (e) no return after 0.9 T + 0.1 s, no errors.
  * **Adoption:** D21 stays the default only if both runs pass; otherwise `solver_v011.py` goes back to D19.
* **Result (WIN-I5-120U, 2026-11-23, one thread, kept awake, idle; 348 runs + 4 sanity runs, 0 late, 0 errors):**

  | run | mean g | better / tied / worse | worst instance | public | e12 (H1–H8) | e14 (H01–H12, held out) | rule |
  |---|---|---|---|---|---|---|---|
  | short | +0.68% | 11/11/7 | C_3 −4.65% | −0.62% | +2.79% | +0.24% | a' ✓ c ✗ d' ✓ e ✓ |
  | long | +0.20% | 12/12/5 | H5 −15.92% | +1.43% | −1.25% | +0.24% | a ✗ b ✓ c ✗ d ✓ e ✓ |

  * **Decision by the rule: D21 fails in both runs.** `solver_v011.py` and `run_regime`'s default are back to D19
    (2026-11-23). D21 stays proposed and available as `run_regime(after="d21")`. A_1 stays at −3.650098.
  * **Diagnosis: the failures come from points where D21 runs the same code as D19.** D21's plan (decided before
    the after stage, from time only) was D19's own plan at most points: always at small N, and at N = 4096 and in
    most short runs, where < 3 s are left. There the two arms differ only by timing noise, which moves the spectral
    start (LOBPCG is chunked by time) and so the basin. Split of the paired runs (`code/results/e18_d21_check.json`):

    | run | points | n | mean g | sd | min | better / worse (> 0.1%) |
    |---|---|---|---|---|---|---|
    | short | same code (plan = D19's) | 81 | +0.52% | 7.3% | −12.8% (C_3 s2) | 17 / 16 |
    | short | D21 ran relax_spec | 6 | +2.88% | 2.1% | −1.2% | 5 / 1 |
    | long | same code (plan = D19's) | 53 | −0.99% | 6.5% | −47.5% (H5 s0, f ≈ −0.0009) | 3 / 11 |
    | long | D21 ran relax_spec | 34 | **+2.05%** | 2.2% | −1.4% | **26 / 2** |

    * Every instance-level failure is a same-code instance: short C_3 −4.65% (relax never triggered, 0.24 s
      left), H01 −3.19% (N = 64, D19's path); long H5 −15.92% (N = 4096, D19's path, f ≈ 0 so the 1e-3 floor
      still inflates it), D_1–D_3 (D19's path).
    * Where relax_spec ran, it gained: long B_1 +2.6%, B_2 +2.5%, C_1 +2.7%, C_2 +5.3%, H3 +3.0%, H10 +3.2% (held
      out); short H09 +2.2%, H10 +3.6% (held out). This agrees with E16 on the other machine.
  * **What this does and does not show.**
    * It does not show that D21 hurts: on same-code points the mean is ±1% with 7% spread, an A/A comparison.
    * The split by plan was not part of the pre-registered rule, so it cannot overturn the decision. It is a
      hypothesis for a new test.
    * **Lesson for the rule design (slides):** a full-solver duel has ~6–7% per-run noise (E17 saw 6–13%), so a
      3-seed per-instance mean has ~4% noise, and "worst of 29 instances ≥ −1%" fails even for two identical
      solvers. E16's rule passed because it compared the after stage alone from frozen points (same x*, same
      time), which removes the start noise. Full-solver rules need an A/A noise control, or must decide on the
      points where the arms actually differ.
* **Files:** `code/experiments/e18_d21_check.py`, `code/results/e18_d21_check.json`, `e18_run.log`,
  `e18_report{,_public,_synthetic}.md`.

### E18b. D21 re-check with a same-code noise control (planned 2026-11-23, elalgil; design and rule fixed before the run)
* **Why a new test:** E18 failed its rule on points where D21 runs the *same code* as D19. D21 chooses its plan after
  the main L-BFGS from time alone, and at small N, at N = 4096 and in most short runs it chooses D19's plan. Those
  points differ only by timing noise (6–7% per run; LOBPCG and L-BFGS stop on the clock, so the start and the
  basin move). Where D21 ran relax_spec it gained +2.05% (long, 26/2 points), but that split was not in E18's rule.
  E18b tests exactly that, with a rule fixed now, on new seeds and fresh instances.
* **Question:** at the points where D21 actually acts, does it beat D19 by more than two identical solvers differ?
* **Setup:**
  * Arms, same seed, order rotated over the 3! orders: `d19` (`run_regime(after=("starts", "auto"))`),
    `d19b` (the same call again: the **A/A control**, which measures same-code noise at every point), and `d21`
    (`run_regime(after="d21")`). T = 5 s and 20 s, fresh complete calls, f exact.
  * **Acting point** = (instance, seed, run) where the d21 run's recorded plan is `["relax_spec"]`. The plan is
    fixed before the after stage from the time left and the measured main-solve time, so selecting on it does not
    select on the after stage's result. Only acting points decide; the others are reported (same code).
  * Instances: (i) the 14 where D21 acted in E18: B_1–3, C_1–3, H1, H2, H3, H6, H7 (E12 set), H09, H10, H11
    (E14 set), with **new seeds 3–5** (E18 used 0–2); (ii) **6 fresh instances K1–K6** (`make_instance`, seeds
    300–305, never used before): K1 N = 512 (B_2), K2 N = 1024 (C_1 + 16 weak wanted, C_3), K3 N = 1536 (D_1;
    unseen N), K4 N = 2048 (B_3 + weak wanted, C_2), K5 N = 2048 (D_2), K6 N = 3072 (C_2 + weak wanted, C_1).
    Their sizes are where D21 can act on this machine (E18: 512–3072). A_1 is a sanity point. No N = 4096 and no
    N ≤ 256: D21 never acts there (E18), so they would only add same-code runs.
  * 20 instances × 3 seeds × 2 runs × 3 arms = 360 runs, about 75 min. Machine `WIN-I5-120U`, one thread, kept
    awake, nothing else running (not at the same time as E19/E20).
* **Rule** (in the script's docstring). g = (f_d19 − f_d21) / max(|f_d19|, 1e-3) and the A/A gain
  a = (f_d19 − f_d19b) / max(|f_d19|, 1e-3), per point; instance means over that instance's acting points; tie
  |mean| < 0.1%.
  * Validity (checked first): over all points, |mean a| ≤ max(0.5%, 2 standard errors of a) (no order or drift
    bias beyond chance; with ~7% per-run noise and ~120 points the standard error alone is ~0.6%, so a fixed 0.5%
    would fail by chance; changed in the smoke test, before any E18b data). If it fails, E18b decides nothing.
  * **Long run** (acting points only):
    (a) mean g ≥ +0.5% **and** mean g ≥ 2 standard errors of g (sd(g) / √n);
    (b) better on ≥ 2/3 of the non-tied instances;
    (c) worst instance mean g ≥ min(−1%, worst instance mean a over the same acting points): D21's worst instance
        must be no worse than what two identical solvers produce;
    (d) fresh K1–K6: ≥ 3 acting points and their mean g > 0;
    (e) no return after 0.9 T + 0.1 s, no errors in any arm, A_1 at −3.650098.
  * **Short run:** if it has ≥ 6 acting points, (a') mean g ≥ −0.1% and (c) as above; otherwise only (e)
    (D21 hardly acts there, and on the other points it is D19's code).
  * **Adoption:** the long run passes (a)–(e) and the short run passes its tests → D21 becomes the v0.1.1 default
    (new decision entry, D21 → adopted; `solver_v011.py` switches to `after="d21"`). Otherwise D19 stays and D21
    is closed for this machine.
* **Change during the run (2026-11-23 ~15:50, team decision to save run time):** the run is stopped after H7, so
  H09, H10 and H11 are not run, and only **two of the fresh instances, K2 and K3**, are run (K1, K4–K6 stay unused,
  still unseen). Chosen by mechanism, before any K data: K2 (N = 1024, C + 16 weak wanted signals) is a size where
  D21 acts in both runs (H10 did in E18), so it is the only remaining source of short-run acting points; K3
  (N = 1536, D-like interference) is a size never tested and the closest to D that D21 still acts on. K4/K5
  (N = 2048) repeat B/C's size, K6 (N = 3072) H6's, and K1 (N = 512) would act only in the short run.
  * The rule is unchanged. Rule (d) now rests on K2 and K3 (≥ 3 acting points needed; 6 are possible in the long
    run). Without H09/H10 the short run will probably have < 6 acting points, so it is judged on (e) only.
  * Disclosure: interim summaries of the seen instances (B, C, H1–H3) were looked at during the run, on request.
    They did not change the rule; the stop and the K choice were made for run time and by size, not by results.
* **What it cannot show:** whether D21 acts on the grader's CPU, which is unknown (a slower CPU leaves less time,
  so D21 acts less; when it does not act it is D19, so the downside is bounded by same-code noise).
* **Result (WIN-I5-120U, 2026-11-23, one thread, kept awake; 238 runs incl. sanity; stopped after H7, then K2, K3;
  report `code/results/e18b_report.md`):**
  * **Validity:** mean A/A gain over all 78 points −0.29% (sd 2.71%), within max(0.5%, 2 SE) = 0.62%: valid.
    A_1 stays at −3.650098.
  * **Long run, 35 acting points of 39:** D21 **+3.60%** (sd 8.6%; 2 SE = 2.93%), instances better/tied/worse
    **11/2/0**, worst H7 −0.00% (bound −4.76%), fresh K2/K3 6 acting points, mean **+7.51%** (K3 +2.71%,
    K2 +12.30%). A/A on the same points −0.59% (sd 1.95%). Rule (a) ✓ (b) ✓ (c) ✓ (d) ✓.

    | instance | N | acting seeds | D21 gain | A/A |
    |---|---|---|---|---|
    | B_1 / B_2 / B_3 | 2048 | 3 / 3 / 3 | +1.16% / +1.44% / +1.45% | −0.23% / −0.44% / +0.00% |
    | C_1 / C_2 / C_3 | 2048 | 3 / 3 / 2 | +8.16% / +4.25% / +0.97% | +1.64% / +0.00% / −1.14% |
    | H1 / H2 / H3 | 2048 | 2 / 3 / 3 | +2.10% / +1.38% / +7.16% | −0.08% / −0.52% / −1.76% |
    | H6 / H7 | 3072 / 2048 | 1 / 3 | +0.00% / −0.00% | +0.00% / +0.00% |
    | K2 (fresh) / K3 (fresh) | 1024 / 1536 | 3 / 3 | +12.30% / +2.71% | −4.76% / −0.05% |

  * **Short run, 2 acting points of 39** (K2 seeds 3 and 5; B/C/K3 leave < 3 s): fewer than 6, so by the rule only
    (e) applies. For the record: K2 −22% and +11% (mean −5.67%), both inflated by the floor (K2's f ≈ −0.0005, so
    a 2e-4 difference is 20%).
  * **(e) fails: one late row, K2 seed 4, 5 s run, d21 arm, 155.5 s** (it ran D19's code: plan starts+auto).
    **Cause: the laptop went into Windows Modern Standby** (System log, Kernel-Power 506 at 15:50:54, 507 at
    15:53:27: 153 s, the run's whole excess), after a power-source change at 15:50:08 (on battery until 15:53:51).
    `time.perf_counter` counts standby time (AGENTS.md pitfall), so this is a machine event, not the solver; the
    other 237 runs returned on time.
  * **First report: D21 failed on (e) only, because of that row** (the late check is global, over both runs).
  * **Re-run (team OK, 2026-11-23):** the 9 affected rows (K2 seed 4 both runs, K2 seed 3 long, which ran on
    battery) were moved to `"replaced"` in the JSON (kept, with the reason) and re-run plugged in and kept awake;
    the rule is unchanged. Final report (`code/results/e18b_report.md`):
    * validity: A/A mean −0.11% over 78 points (bound 0.56%), 0 late, 0 errors;
    * **long run: 35 acting points, D21 +4.74% (2 SE 2.91%), instances 11/2/0, worst H7 −0.00% (bound −1.76%),
      fresh K2/K3 mean +14.11% (K2 +25.5%, inflated by its f ≈ −0.0005; K3 +2.71%): (a)–(e) ✓**;
    * short run: 3 acting points (all K2), so only (e) applies: ✓. For the record, D21 was worse on K2 in 2 of 3
      short seeds (mean −11.97%; f ≈ −0.0005, so inflated): see "what it does not show".
  * **Decision by the rule: D21 passes and becomes the v0.1.1 default** (D21 → adopted; `solver_v011.py` and
    `run_regime`'s default are `after="d21"`; E19's reference arm follows the default, as its plan says).
  * **Official grader check of the new default** (`radar_package/test_solver.py`, all 12 public instances, both
    runs, WIN-I5-120U, plugged in, 2026-11-23 16:03; `code/results/v011_d21_grader_check.log`): **all 24 runs
    `ok`**, latest 4.51 s (short) and 18.02 s (long), type A at its certified optimum (A_1 −3.650098, A_2
    −3.971316, A_3 −3.864359), peak memory 1.36 GB on D. Single runs, so not a comparison with the D19 check of
    2026-11-21 (one run per instance moves f by several percent; E18b is the comparison).
  * **What it shows:** where D21 acts it gains clearly beyond same-code noise (11 of 13 instances better, none
    worse; A/A ≈ 0), on new seeds and on two fresh instances. **What it does not show:** the short run (D21
    hardly acts there on this machine, and where it did, on K2 with ~3.4 s left, it was worse on 2 of 3 seeds:
    a possible weakness near the 3 s threshold, the same budget where E16 was weakest; worth a look, not tuned
    here); K2 is a near-zero-f instance (inflated gains both ways); the grader's CPU (a faster CPU leaves more
    time, so D21 acts more; a slower one less, and then it is D19's code).
* **Files:** `code/experiments/e18b_d21_noise.py`, `code/results/e18b_d21_noise.json`, `e18b_run.log`,
  `e18b_report.md`.

### E19. Wanted-signal starts on the v0.1.1 default (Track A2; planned 2026-11-23, elalgil; rule fixed before the code)
* **Question:** when J > 0, do starting points built from the wanted signals, added to the spectral candidate pool,
  make the default better? Mechanism: the wanted term lowers f by up to N b_j² along s_j, a direction the spectral
  start (bottom eigenvectors of A) does not single out when it is weak relative to the interference. Since D21 the
  same pool feeds the main start (best f), "starts" and relax_spec's warm start, so one change reaches all three.
  E13 found C's wanted signals weak (N b² = 0.035; "C behaves like B"), so the expected gain is modest on C and
  largest at intermediate strength, which the hidden mixed instances may have.
* **Method** (`model_v0_1_1`, behind `run_regime(..., wanted_starts=False)`; default off until E19 decides):
  * only when J > 0 (J = 0: no candidate, bit-identical run);
  * (i) phase(S w_k), k = 1..min(J, 2), w_k the lowest generalized eigenvectors of (Sᴴ A S, Sᴴ S): the best
    point inside span(S) before projection; cost one N × J block product and a J × J eigenproblem;
  * (ii) phase(s_j*) for the wanted signal with the largest N b_j²;
  * each is evaluated (exact f) and enters the pool with label `wanted(k)`, ≤ 3 candidates, no tuning.
* **Setup:**
  * Arms: `def` (the v0.1.1 default when E19 runs: D21 if E18 passes, else D19) vs `def+ws`; same seed, order
    alternated. T = 5 s and 20 s, fresh complete calls, f exact.
  * Points (J > 0 only), seeds 0–2: public C_1–3; E12's H3, H5, H6, H7; E14's H04, H06; E13's mixes AC, BA, CD;
    and **6 fresh instances F1–F6** (`make_instance`, seeds ≥ 100, never used in development): N ∈ {256, 1024,
    2048, 3072, 4096, 2048} with wanted strength weak (0.035), intermediate (0.5) and strong (4.0), spread over
    the N values. Development and smoke tests use only C_1, H7 and AC.
  * **Change before the run (2026-11-23, team):** to save run time the fresh set is cut to **F2 and F6**, the
    intermediate-strength pair (N b² = 0.5: F2 N = 1024 with 16 C-like chirps, F6 N = 2048 with one A-like
    chirp). That strength is where wanted-signal starts should matter most, and no seen set covers it (weak: C,
    H3/H5/H6, CD; strong: AC, BA). 14 instances, 168 runs, about 38 min. Rule (d) applies to F2 and F6.
  * Sanity: A_1 stays −3.650098; B_1 (J = 0) gives the same f in both arms (seed 0, both runs).
  * 18 instances × 3 seeds × 2 runs × 2 arms = 216 runs, about 50 min on WIN-I5-120U.
* **Rule:** g = (f_def − f_ws) / max(|f_def|, 1e-3), per-instance means, tie |mean| < 0.1%. Per run:
  (a) mean g ≥ +0.5%; (b) better on ≥ 2/3 of the non-tied instances; (c) worst instance ≥ −1%; (d) fresh F-set
  mean > 0 and public mean ≥ −0.1%; (e) no return after 0.9 T + 0.1 s, no errors, sanity holds.
  **Adoption:** both runs pass → `wanted_starts=True` becomes the default (new decision). Otherwise it stays off.
* **Revision before the run (2026-11-23, team; replaces the rule above; no E19 data existed).** A review against
  E18's failure found the same trap here:
  * two identical solvers already fail "worst instance ≥ −1%": in E18b's A/A, 3-seed instance means went down to
    −3.2% (short) and −1.8% (long), and 4 of 13 instances were beyond ±1% in both runs;
  * many points would be same-code: with no after stage (short run at N ≥ 2048, H5 and CD at N = 4096) and a
    spectral main start, both arms run identical code;
  * H5 (f ≈ −0.0008) and CD have f near 0, so the 1e-3 floor turns timing noise into ±15–50% (E18: H5 −15.9%).
  Changes (`code/experiments/e19_wanted_starts.py`, docstring):
  * **A/A arm:** `def2` = `def` again; arm order rotated over the 3! orders. Validity first: |mean a| ≤ max(0.5%,
    2 SE) over all points.
  * **Affected points only decide:** the def+ws run built a wanted candidate and either started from it or ran an
    after-stage attempt (the extra candidates re-order the f-sorted pool that "starts" and relax_spec read).
  * **Floor 1e-2** (the usual f level of B/C/D) instead of 1e-3.
  * **H5 and CD dropped** (team choice): 12 instances, 216 runs + 8 sanity, about 46 min.
  * **Rule** on a run's affected points. Full test: (a) mean g ≥ +0.5% and ≥ 2 SE; (b) better on ≥ 2/3 of non-tied
    instances; (c) worst instance ≥ min(−1%, worst A/A instance on the same points); (d) F2/F6 ≥ 3 affected points
    with mean g > 0, public mean ≥ −0.1% if affected; (e) no late run, no error, sanity. No-harm test: (a') mean
    g ≥ −0.1%, (c), (e). A run with < 6 affected points is judged on (e) only. **Adoption:** one run passes the full
    test and the other the no-harm test → `wanted_starts=True` becomes the default (new decision); else it stays off.
  * Smoke (WIN-I5-120U, AC and F2 seed 0 short, A_1; scratch file, not a result): all arms on time; the
    affected/A-A split and the report work.
* **Schedule:** after E18b, never at the same time as another experiment; same machine for all arms; plugged in.
* **Result (WIN-I5-120U, 2026-11-23, one thread, plugged in, kept awake; 216 runs + 8 sanity, 0 late, 0 errors;
  `code/results/e19_report.md`):**
  * Validity: A/A mean −0.26% over 72 points (bound 0.54%): valid. Sanity holds (A_1 at −3.650098; B_1 built no
    candidate and gave the same f).

    | run | affected points | ws mean g (2 SE) | A/A mean on the same points | instances better / tied / worse | F2/F6 | full test | no-harm |
    |---|---|---|---|---|---|---|---|
    | short | 19 of 36 | +0.13% (0.26%) | +0.20% | 1 / 6 / 0 | +0.00% | a ✗ b ✓ c ✓ d ✓ e ✓ | pass |
    | long | 34 of 36 | +0.23% (0.42%) | +0.17% | 2 / 10 / 0 | +0.00% | a ✗ b ✓ c ✓ d ✓ e ✓ | pass |

  * **Decision by the rule: wanted_starts stays off** (no run passes the full test; both pass no-harm).
  * **Why there is nothing to gain (mechanism, from the recorded candidates):**
    * The wanted-signal term is part of A, so the bottom eigenvectors (the spectral start) already point along the
      wanted signals, and do it better: the best wanted candidate's f is far above the best spectral one (C_1
      0.792 vs 0.197, F2 +0.228 vs −0.123, H7 −0.661 vs −1.153, AC −3.118 vs −3.302). A wanted candidate became
      the main start on 2 of 72 runs (H04), with the same final f.
    * On the instances where wanted signals matter (strong or intermediate: AC, BA, H7, F2, F6; and N = 64), every
      arm, including A/A, ends at the same f to 9 digits: they are effectively solved, and no start can help.
    * On weak-signal C/H3/H6 the candidates sit at the end of the f-sorted pool and relax_spec rarely reaches them;
      the differences there match the A/A noise (e.g. C_1 long +2.35% vs A/A +2.35%).
  * **Caveats:**
    * The "affected" definition (an after stage ran) does not check whether a wanted candidate was actually reached,
      so some affected points were effectively same-code; that pulls the mean toward 0. It cannot create a false
      failure (the A/A arm absorbs it), and the mechanism above shows the candidates were rarely used anyway. For
      future experiments of this kind, record which candidates each run actually used.
    * A report bug from the revision (the sanity check expected the A/A arm on A_1/B_1, which by design run only
      the two compared arms) first marked the sanity as failed; fixed and regenerated. It did not change the
      decision ((a) fails either way).
  * **Conclusion:** Track A2 is closed, negative. Wanted-signal starts are redundant with the spectral start. This
    also explains E13's "a strong wanted signal makes any N certified-optimal": the spectral start finds it.
  * **Design lesson (worked):** with the A/A arm and the affected-point split, the E18 trap did not recur: same-code
    points showed −0.79% ± 5.6% (short) and did not decide anything.

### E20. relax_spec upgrades: phase-sweep rounding and a polish-fit cap (Track B; planned 2026-11-23, elalgil; rule fixed before the code)
* **Question:** two cheap upgrades of relax_spec (E16 / D21), each aimed at a measured weakness:
  * **sweep** (review Direction 4.1): replace the Gaussian draws of the rounding by a deterministic grid of
    directions g(α, φ) = [cos α, e^{iφ} sin α] (α ∈ {π/16, 3π/16, 5π/16, 7π/16}, φ ∈ {kπ/4}: 32 directions, one
    N × 2 by 2 × 32 product and one N × 32 block product to score them), then filter for diversity. Why: with
    per_relax = 1 only the best rounding is polished, so the rounding's quality goes straight into f, and random
    draws can miss the good directions of a rank-2 point.
  * **fit** (D's weakness in E16): the relaxed solve gets min(max_evals products, time left − t̂_polish) with
    t̂_polish the measured time of the last polish in this run (round 0: half the time left). Why: at N = 4096,
    200 block products take most of 3–6 s, so no polish fits and D ties with "starts" (E16).
* **Method** (`model_v0_2`, Track B): `relax_kw` options `rounding="gauss"|"sweep"` and `fit_polish=False|True` in
  `after._relax` / `escape.round_candidates`. Defaults keep E16's behaviour exactly.
* **Setup:** E16's protocol and arms, so the numbers are comparable:
  * frozen 20 s stuck points, the after stage alone, R = 2, 3, 6 s;
  * arms: `relax_spec` (reference, D21's settings), `sweep`, `fit`, `sweep+fit`, and `starts` (context only);
  * points: E16's 51 (public seeds 1–3, H1–H8 seeds 0–2; seen) plus **12 fresh points**: E14's H10 (N = 1024),
    H11 (2048), and two new N = 4096 instances (D-like and C+D, seeds ≥ 200), seeds 0–2, frozen on the machine
    that runs E20 (stuck points are re-frozen there if the stored ones come from another machine);
  * about 63 points × 3 budgets × 5 arms ≈ 945 runs, ~70 min with freezing and loading.
* **Rule:** per R, against relax_spec: g = (f_ref − f_arm) / max(|f_ref|, 1e-3), tie |mean| < 0.1%:
  (a) mean g ≥ +0.5%; (b) better on ≥ 2/3 of the non-tied instances; (c) worst instance ≥ −1%; (d) fresh-point
  mean > 0; (e) no return after R + 0.1 s, no errors. An arm **qualifies** if it passes at R = 3 s and 6 s.
  Among qualifiers: the highest mean over R = 3 and 6, except that a single change within 0.3% of `sweep+fit`
  wins. Reported, not decided: the N = 4096 points alone (fit's target), and R = 2 s.
* **If an arm qualifies:** port it to `model_v0_1_1` (`regime.RELAX_SPEC`) and confirm it with a full-solver
  re-check like E18 (E21) before the default changes.
* **Revision before the run (2026-11-23, team; replaces the setup and rule above; no E20 data existed).**
  A review against E18's failure found:
  * `fit` runs relax_spec's code wherever its cap does not bind (it binds mainly at N = 4096 and late in the budget),
    so those points are same-code;
  * no A/A control, while rule (c) "worst instance ≥ −1%" is failed by two identical runs (E18b, E19);
  * floor 1e-3 with H8 (f = 0) and H5 (f ≈ −0.0008) in the set;
  * `sweep` cannot round better than the reference at equal Y (relax_spec's Gaussian path already scores a 65-
    direction grid containing sweep's 32, plus 64 draws); it can only win by saved time (~0.3 s per round at
    N = 4096) and its diversity filter, so a small effect is expected. Kept by team choice.
  Changes (`code/experiments/e20_relax_upgrades.py`, docstring):
  * **A/A arm** `relax_spec_b` (relax_spec again, same seed) replaces the `starts` context arm (same run time).
  * **Affected points only decide:** sweep: any round; fit: the fit rule bound (a relaxation stopped by the fit
    budget below rho·left with < 200 products, a floor round, or a leftover polish); sweep+fit: either. An arm with
    < 6 affected points at an R cannot qualify there.
  * **Floor 1e-2**; **R = 2 s dropped** (it was reported only).
  * **Points (team choice):** public B/C/D seeds 1–3 and H1–H8 seeds 0–2 (seen; stuck points from E11/E12 on this
    machine), and **fresh G1, G2** (N = 4096, D-like and C + D, seeds 0–2, frozen here). H10, H11 dropped: E18 used
    them. 57 points × 2 budgets × 5 arms = 570 runs, about 50 min with freezing.
  * **Rule:** validity first (|mean A/A| ≤ max(0.5%, 2 SE)); per R, on affected points: (a) mean g ≥ +0.5% and
    ≥ 2 SE; (b) better on ≥ 2/3 of non-tied instances; (c) worst instance ≥ min(−1%, worst A/A instance on the same
    points); (d) G1/G2: ≥ 3 affected points and mean g > 0; (e) no run after R + 0.1 s, no errors. Qualify at
    R = 3 and 6 s; pick as before; a qualifier is ported to v0.1.1 and confirmed by a full-solver check (E21).
  * Smoke (B_1 seed 0, R = 3 s; not a result): all arms on time; fit's cap did not bind there (200 products done
    within its 1.49 s budget), so fit counted as not affected and matched the A/A copy, as designed.
* **Schedule:** never at the same time as another experiment; plugged in, kept awake.
* **Result (WIN-I5-120U, 2026-11-23, one thread, plugged in, kept awake; 570 runs, 0 late, 0 errors;
  `code/results/e20_report.md`):**
  * Validity: A/A mean +0.01% over 114 points, **sd 0.13%** (bound 0.50%): valid. The frozen-point protocol has
    ~50× less noise than full-solver duels (E18b/E19: sd 2–3%).

    | R | arm | affected | mean g (2 SE) | better / tied / worse | worst instance | fresh G1/G2 | rule (a,b,c,d,e) |
    |---|---|---|---|---|---|---|---|
    | 3 s | sweep | 57/57 | +0.01% (0.34%) | 5 / 11 / 3 | H1 −0.94% | +0.00% | ✗ ✗ ✓ ✗ ✓ |
    | 3 s | fit | 27/57 | +0.21% (0.21%) | 2 / 7 / 0 | G1 +0.00% | +0.00% | ✗ ✓ ✓ ✗ ✓ |
    | 3 s | sweep+fit | 57/57 | +0.22% (0.45%) | 6 / 10 / 3 | H1 −0.94% | +0.00% | ✗ ✓ ✓ ✗ ✓ |
    | 6 s | sweep | 57/57 | +0.14% (0.33%) | 9 / 5 / 5 | H1 −1.33% | +0.07% | ✗ ✗ ✗ ✓ ✓ |
    | 6 s | fit | 43/57 | +0.29% (0.27%) | 6 / 8 / 2 | D_3 −0.35% | −0.07% | ✗ ✓ ✓ ✗ ✓ |
    | 6 s | sweep+fit | 57/57 | +0.21% (0.34%) | 11 / 4 / 4 | H1 −1.15% | −0.00% | ✗ ✓ ✗ ✗ ✓ |

  * **Decision by the rule: no arm qualifies; relax_spec (D21) stays as it is.**
  * **What it shows:**
    * **sweep** changes outcomes per instance (−1.3% to +1.1%, far above the 0.13% A/A noise) but not on average:
      as expected from its design (it scores a subset of the reference's directions), it only reshuffles which
      basin the one polish reaches.
    * **fit** is a small, consistent gain where it binds (+0.21% / +0.29%, about 2 SE; never worse than −0.35%),
      but below the +0.5% bar.
    * **fit's target case does not occur in practice on this machine.** At N = 4096 only one round fits either way
      (fit cuts the relaxation from ~150–200 to ~85–175 block products), the polish rarely beats x*, and every
      N = 4096 point had **0 s idle** in its own 20 s run: the main L-BFGS uses the whole budget, so D21 never
      acts there (E18/E18b). The fresh G1/G2 are 0.00% for every arm for the same reason (their "stuck points"
      stalled at 18.0 s, i.e. not converged).
  * **Per input type (exploratory, after the run; table in `NOTES.md` → "Results: E20 per input type").** The
    averages hide type-dependent effects:
    * `fit` helps B-like (+0.64%, 4/1 points) and C-like (+0.77%, 4/0) at 6 s, and H6 (N = 3072) at 3 s (+1.42%,
      3/0); it does nothing on D (−0.04%), its intended target.
    * `sweep` hurts B at 3 s (−0.46%, 3/7) and leans positive on C and H6 (within ~1 SE).
    * `sweep+fit` on D at 6 s +0.23% (5/1, ~2 SE), but D never has leftover time on this machine.
    * Solved types (A + B, H8) tie.
    These are 42 cells, so they are hypotheses for a pre-registered per-regime test (queue item 3b), not results.
    Any per-regime use must switch on measured features, never on `param.kind`.
  * **Caveats:** after-stage only (frozen points, fixed R), so it shows the mechanism, not the full solver; one
    machine; R = 3 and 6 s only.
  * **Conclusion:** Track B's E20 upgrades are closed, negative. Both stay available as options of
    `model_v0_2.after._relax` (`rounding="sweep"`, `fit_polish=True`), off by default; nothing is ported.

### E21a. Baseline profile of the default per input type (planned 2026-11-23, elalgil; rule fixed before the run)
* **Question:** on each input type (`NOTES.md` → "Input types"), how far is the current default (D21 on D19) from
  the best known f, how much do its results vary, and which path does it take? The comparison point for any special
  path (plan: `docs/E21_regime_detection_plan.md` §5a). Types where the default is already as good as we can find and
  stable get no special path.
* **Stage 0 (done, code only, 2026-11-23):**
  * `model_v0_1_1/after.py`, `escape.py`: E20's `rounding` / `fit_polish` options ported (renames only; default off;
    checked: identical default rounding on a fixed point).
  * `model_v0_1_1/regime.py`: `input_features` (energy shares of tones / bursts / chirps, spectral spread, free-band
    share, effective sources, wanted strength; from `param`'s source parameters, 0.1–0.3 ms), `input_label`,
    `time_label`; the solver writes `input`, `input_label`, `time_label`, `regime_label` into `best.info` (log only:
    no decision reads them). Thresholds fixed from the class definitions, not tuned.
  * Labels checked on all public instances: A_1–3 → solved-wanted, all nine B/C/D → barrage (the default path, so
    any future special path leaves them unchanged). The H sets: H1–H6, H8 → swept (72–81% chirped energy), H7 →
    solved-wanted.
  * `experiments/regime_instances.py`: one generator per type (T2–T7 built from source classes with target energy
    shares; seeds 300+); `check` passes: all 14 instances get their intended label, f(x0) ≈ 1.
* **Setup:** arms W0 (default) and W0b (default again, A/A), same seed, order alternated; T = 5 s and 20 s; 7 types ×
  2 instances × seeds 0, 1 = 56 points, 112 runs; T1 = public B_1, B_2; A_1 sanity. Per instance one **60 s
  reference** run (seed 99). After each W0 run (not timed): LB = max(dual certificate bound at x, λ_min(A)).
  About 40 min on WIN-I5-120U, plugged in, kept awake.
* **Measures:** regret = (f − best known) / max(|best|, 1e-2), best known = lowest f of the reference and all runs of
  the instance; seed spread per instance = (max − min f over seeds and arms) / max(|median f|, 1e-2); A/A; the
  dual-bound gap (an upper bound on the true gap: loose where the SDP is not tight or x is not converged) and
  "certified" (λ_min(A − Diag(y)) ≥ −1e-9); the regime label, plan, time left after the main L-BFGS.
* **Rule (descriptive, changes no default):** a type has room to improve if its median regret ≥ 1% or its median
  seed spread ≥ 2%, in either run length; types with room (and T1, the control) go on to E21b; the others are
  "handled".
* **Smoke (not a result, scratch files):** T3 spot is iteration-limited at N = 2048 (L-BFGS not converged at 18 s);
  T4 pulsed: regret 3.6–4.6%, spread 2.3–2.7%, A/A ±2.5%; the dual gap was 26% even on T1, which is why it does
  not select.
* **Result (WIN-I5-120U, 2026-11-23, one thread, plugged in, kept awake; 112 runs + 14 references + 2 sanity,
  0 late, 0 errors; `code/results/e21a_report.md`):**

  Medians over each type's 4 points; regret = (f − best known) / max(|best|, 1e-2), best known = the 60 s reference
  or any run; spread = (max − min f over seeds and arms) / median; λ_max and the share of eigenvalues < 1e-3 from a
  full `eigh` of instance k = 0 (offline).

| type | label | short: regret / spread / A/A | long: regret / spread / A/A | default's path (long), time left | λ_max (k = 0) | eig < 1e-3 |
|---|---|---|---|---|---|---|
| T1 barrage (public B_1, B_2) | barrage | 8.4% / 1.8% / +0.8% | 3.9% / 3.7% / −0.4% | relax_spec, 8.5 s | 14 | 0% |
| T2 partial-band | partial-band | **23.4%** / 3.6% / −0.5% | **6.8% / 6.9%** / +1.4% | relax_spec, 9.5 s | 8.4 | 13% |
| T3 spot | spot | 5.0% / 0.2% / +0.0% | 2.4% / 0.3% / +0.0% | **iteration-limited**, 0 s | **583** | 16% |
| T4 pulsed | pulsed | 8.4% / 3.8% / −0.0% | 2.6% / 1.1% / −0.2% | relax_spec, 10.5 s | – | – |
| T5 swept | swept | 3.4% / 2.7% / −0.9% | 1.8% / 2.1% / +0.3% | relax_spec, 10.8 s | – | – |
| T6 dominant | dominant | **58.2%** / 4.3% / −0.1% | **50.0%** / 1.5% / +0.0% | **iteration-limited**, 0 s | **702** | 0% |
| T7 mixed | mixed | 12.0% / 4.2% / +2.0% | 1.1% / 1.9% / −0.9% | relax_spec, 9.9 s | – | – |

  * **Decision by the rule: all 7 types have "room" and go on to E21b.** The rule did not prune: the 60 s
    reference has 3× the long run's time, so even the public B (T1) shows 3.9–8.4% regret. "Room" mostly measured
    that more time helps. The dual-bound gap was not certified anywhere (54–100%; it is an upper bound, loose where
    the SDP is not tight).
  * **What the profile shows (post hoc, the per-type view):**
    * **Strong-source types are badly handled: T6 dominant (regret 50–58%) and T3 spot.** A few strong sources make
      A ill-conditioned (λ_max 583–702 vs 14 for B), so L-BFGS converges slowly and both types are
      **iteration-limited at N = 2048** in both runs (no after stage ever runs). With 60 s, T6 converges to an f
      ~40% lower. This is a *type-driven* iteration limit, unlike D's size-driven one, and it is the mechanism the
      θ-Hessian-diagonal preconditioner (queue item 6) targets: the strong sources sit on A's diagonal.
    * **T2 partial-band: the most multi-basin type** (spread 3.6–6.9%, regret 23% short / 6.8% long). Its gaps give
      an exact null space (13% of the eigenvalues < 1e-3; λ_min ≈ 0), so many unimodular points come close to it:
      exploration paths (SDR multistart, time-frequency starts, more relax rounds) are the candidates.
    * T4 pulsed, T5 swept and T7 mixed behave like the public B in the long run (regret 1.1–2.6%, relax_spec with
      ~10 s left); T7 and T4 are worse in the short run (8–12%), as is T1 (8.4%).
    * The labels matched the generator on every run (the time part of the label switches between converging and
      iteration-limited in the short run, as expected).
  * **Caveats:** 2 instances × 2 seeds per type; one machine; the reference is one 60 s run (best known, not the
    optimum); regret mixes "more time helps" with "a better path exists".
  * **Next (E21b design, team choice):** prioritize by mechanism instead of the non-pruning rule: (1) T6/T3, a
    conditioning lever (preconditioned L-BFGS; and, with existing code, a smaller start share to leave more
    descent time); (2) T2, exploration arms; T1 stays as the control.
* **Files:** `code/experiments/e21a_baseline_profile.py`, `code/experiments/regime_instances.py`,
  `code/results/e21a_baseline_profile.json`, `e21a_run.log`, `e21a_report.md`.

### E21b. Alternative paths per input type (2026-11-23, elalgil; exploration, rule fixed before the run)
* **Question:** on the types where E21a found a mechanism (T3 spot, T6 dominant: ill-conditioned and
  iteration-limited at N = 2048; T2 partial-band: the most multi-basin), does a different workflow beat the default
  beyond same-code noise? T1 = public B_1, B_2 (control). Team choices: these 4 types; E21a's instances with new
  seeds 2–3; the preconditioner built.
* **New code (off by default; defaults reproduce the v0.1.1 default):**
  * `local_lbfgs.run_lbfgs(precond=None|"jacobi"|"diag")` and `diag_scale`: L-BFGS on z = s·θ. Checked: the exact
    θ-Hessian diagonal and the rescaled gradient match finite differences (6 digits). Variant chosen on a
    development instance not in E21b (T6 k = 5): "jacobi" (s² ∝ A_nn) beat none by ~3–4% (one run each, 5 s and
    20 s); the exact diagonal lost (half its entries are negative away from a minimum and get floored). On T6 A's
    diagonal is nearly uniform (scale 0.70–1.13): the ill-conditioning is in frequency, so a per-sample
    preconditioner can only do a little.
  * `regime.run_regime(precond=None, inits=("spectral",), relax_kw=None)`: the main L-BFGS's preconditioner, the
    start families, and overrides of relax_spec's settings.
* **Arms:** W0 default; W0b default again (A/A); W2 after=("sdr",) (SDR multistart in the leftover); W4 inits
  spectral + tone + path; W5 init_frac 0.15; W6 relax_spec with fit_polish; W7 precond "jacobi". Same seed, order
  rotated. T = 5 s and 20 s. 4 types × 2 instances × 2 seeds × 2 runs = 32 points, 224 runs, ~42 min.
* **Affected points:** W2 and W6 only where their after stage made ≥ 1 attempt (elsewhere they run the default's
  code); W4, W5, W7 change the main stage, so everywhere.
* **Rule:** validity (|mean A/A| ≤ max(0.5%, 2 SE)); per (type, arm, run) on ≥ 3 affected points: candidate if mean
  g ≥ +0.5% and ≥ 2 SE, better on both instances (instance mean ≥ +0.1%), worst point ≥ min(−1%, the type's worst
  A/A point). 48 cells, so ~1–2 chance candidates: E21b changes no default; candidates go to E22 (fresh instances,
  a feature-based switch that leaves every public instance on the default).
* **Smoke (scratch, not a result):** T2 short, one point: all arms on time; W4 picked a path start (f_start better)
  that ended much worse (0.0091 vs 0.0038), the E8 pattern.
* **Result (WIN-I5-120U, 2026-11-24, one thread, plugged in, kept awake; 224 runs, 0 late, 0 errors;
  `code/results/e21b_report.md`):** validity: A/A −0.16% over 32 points (bound 0.82%). Mean gain g over the
  default on each arm's affected points (✓ = candidate by the rule; n/a = < 3 affected points, the arm ran the
  default's code there):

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

  * **Candidates (rule):** W4 on T6 (+31.3% / +31.2%) and T3 (+4.1% / +2.3%) in both runs; W5 on T3 short (+0.56%,
    just above 2 SE) and on T2 long (+3.8%).
  * **Mechanism of the big one:** with W4 the main start is the **quiet-path start** (dynamic programming through
    the free time-frequency cells, `inits.quiet_path_starts`) on every T2/T3/T6 point. On strong-source inputs it
    routes the pulse around the strong tones directly, while the spectral start (LOBPCG on an ill-conditioned A,
    λ_max 583–702) and the slow L-BFGS cannot get there in the budget. Regret vs the best known: T6 from 49–60% to
    11–18%, T3 from 2.8–5.7% to 0.6–1.7%.
  * **Why it must be switched by the regime label, not globally:** on the public B (T1) the path start also won the
    start competition on 2 of 4 points, but ended slightly worse in the short run (−1.42%; regret 10.7% vs 9.0%), as
    E8 found. On T2 it is erratic (−6% short with a −49% point, +11% long with SE 6%).
  * **What did not help:** W7 (Jacobi preconditioner) ≈ 0 everywhere, as its near-uniform scale predicted (the
    ill-conditioning is in frequency, not in samples); W2 (SDR multistart in the leftover) hurts B and T2 in the long
    run (−3.5%, −8.8%); W6 ≈ 0.
  * **Caveats:** exploration; 48 cells (~1–2 chance candidates expected); E21a's instances (seen), 2 seeds; one
    machine. The W4 effect on T6 (worst point +27%) is far beyond chance; W5's are small.
  * **Next: E22** (confirmation): a feature-based switch "label dominant or spot → add the tone/path starts to the
    portfolio" (and possibly W5 for partial-band), tested on fresh instances of those types, with every public
    instance staying on the default by construction (they are labeled barrage / solved-wanted).
* **Files:** `code/experiments/e21b_paths.py`, `code/results/e21b_paths.json`, `e21b_run.log`, `e21b_report.md`.

### E22. Confirmation of the regime switch on fresh instances (planned 2026-11-24, elalgil; rule fixed before the run)
* **Question:** E21b found that on strong-source inputs the quiet-path start fixes the default (T6 dominant +31%,
  T3 spot +2–4%, both runs). Does the switch "input label dominant or spot → inits spectral + tone + path" hold on
  instances E21 never used, including D's size N = 4096, without touching any public instance? Team choices: fresh
  T6 + T3 at N = 2048 and T6 at N = 4096; the tone/path switch only (E21b's start-share candidate left out: it lost
  3.5% on T2 in the short run).
* **Code (off by default):** `regime.run_regime(regime_map=None)`; with a map, the measured input label selects
  that label's overrides (inits / init_frac / precond / relax_kw); unlisted labels keep the call's settings.
  `regime.REGIME_MAP_E22 = {dominant, spot: inits ("spectral", "tone", "path")}`; `info["regime_switch"]` records
  whether it fired.
* **Safety (checked 2026-11-24, `e22_regime_switch.py labels`, from the source parameters only):** A_1–3 →
  solved-wanted, all nine B/C/D → barrage. None is in the map, so on every public instance the switched solver runs
  exactly the default's code. The run re-checks this and aborts if it fails.
* **Fresh instances** (`regime_instances.make_type`, k never used: E21a/E21b used 0–1, the development instance was
  T6 k = 5): T6 k = 2, 3, 4 and T3 k = 2, 3, 4 at N = 2048; T6 k = 6, 7 at N = 4096. Labels: all 8 switch
  (T6 k = 2 is labeled spot, spread_f 0.52; the others dominant / spot as built).
* **Arms:** def (the v0.1.1 default), def2 (the same again, A/A), map (`regime_map=REGIME_MAP_E22`); same seed, order
  rotated; T = 5 s and 20 s; seeds 0, 1. 8 instances × 2 seeds × 2 runs × 3 arms = 96 runs, ~20 min.
* **Rule:** g = (f_def − f_map) / max(|f_def|, 1e-2). Validity: |mean A/A| ≤ max(0.5%, 2 SE). Per run, on the switched
  points (≥ 6): (a) mean g ≥ +0.5% and ≥ 2 SE; (b) better on ≥ 2/3 of the non-tied instances; (c) worst instance
  ≥ min(−1%, worst A/A instance on the same points); (d) the N = 4096 instances: mean g ≥ −0.1%; (e) no late run,
  no errors, safety passed. **Adoption:** both runs pass → decision D22 (the v0.1.1 default becomes
  `run_regime(regime_map=REGIME_MAP_E22)`), then the official grader on all 12 public instances. Else it stays off.
  Per-type view: reported per instance and size.
* **Smoke (seed 9, not a point of E22):** T6 k = 2 short: the switch fired, the main start was the path start, f
  0.013421 vs 0.013411 for the default, both on time.
* **Result (WIN-I5-120U, 2026-11-24, one thread, plugged in, kept awake; 96 runs, 0 late, 0 errors;
  `code/results/e22_report.md`):** safety passed (no public instance switches); validity: A/A −0.30% over 32 points
  (bound 1.00%); the switch fired on all 32 points of the 8 fresh instances, and the main start was the path start
  on every one.

| instance (fresh) | label | 5 s: gain | 20 s: gain | A/A 5 s / 20 s |
|---|---|---|---|---|
| T3 spot N = 2048 k2 / k3 / k4 | spot | +2.48% / +5.47% / +1.55% | +1.36% / +2.70% / +0.88% | ≤ ±0.5% |
| T6 dominant N = 2048 k2 | spot | +0.82% | −1.93% | −3.61% / −0.40% |
| T6 dominant N = 2048 k3 / k4 | dominant | +5.09% / **+39.66%** | +7.95% / **+35.68%** | −1.9 to −4.6% / −1.6 to −2.4% |
| T6 dominant N = 4096 k6 / k7 | dominant | +1.21% / **+19.86%** | −1.89% / +3.95% | +5.33%, +1.29% / +4.06%, −0.39% |

  * **5 s:** mean g **+9.52%** (2 SE 6.71%), instances 8 better / 0 worse, worst +0.82%, N = 4096 +10.53%:
    a ✓ b ✓ c ✓ d ✓ e ✓.
  * **20 s:** mean g **+6.09%** (2 SE 6.08%), 6 / 2, worst −1.93% (bound −2.39%), N = 4096 +1.03%: a ✓ b ✓ c ✓ d ✓ e ✓.
  * **Decision by the rule: the switch passes in both runs → D22 adopted** (§2).
  * **Reading:** the gain is large where a few sources dominate (T6 k4 +36–40%, T6 N4096 k7 +4–20%), small and
    consistent on spot inputs (+0.9–5.5%), and slightly negative on two instances in the 20 s run (T6 k2, labeled
    spot; T6 N4096 k6), within the noise bound. The 20 s run passed (a) by a hair (+6.09% vs 2 SE 6.08%): the
    evidence is strongest in the 5 s run, where the default is most iteration-limited.
  * **Per input type:** spot +0.9% to +5.5% (both runs); dominant +5% to +40% at N = 2048, +1% to +20% at N = 4096.
  * **Official grader with the D22 default:** official grader (`radar_package/test_solver.py`, all 12 public instances, both runs, WIN-I5-120U, plugged in, 2026-11-24 22:37; `code/results/v011_d22_grader_check.log`): **all 24 runs `ok`**, latest 4.51 s / 18.02 s, type A at its certified optimum, peak memory 1.36 GB on D (single runs; the public instances run D21's code, so this checks timing and the wiring).
* **Files:** `code/experiments/e22_regime_switch.py`, `code/results/e22_regime_switch.json`, `e22_run.log`,
  `e22_report.md`.

### E23. Threshold sensitivity of the input-type switch (2026-11-27, elalgil; rule fixed before the run)
* **Question:** D22 switches on n_eff < 50 (dominant) and spread_f < 0.6 (spot), thresholds set from definitions
  and the gaps between known instances (§7.6). Where does the quiet-path start actually stop helping?
* **Step 1 (no runs, 2026-11-27):** every measured switch point (E21b, E22) has n_eff 2.5–15 (switched; gain −1.9% to
  +39.7%), and the forced-path points of E21b have n_eff 650–1005 (public B: −2.8% to +1.3%; partial-band: −48% to
  +36%). There is no point between n_eff 15 and 650, so the threshold 50 sits in an empty gap; within the switched
  cluster the gain does not follow n_eff or spread_f smoothly.
* **Validation of the step-2 plan (fixes before the run):**
  * the reference must be **D21 (no regime map)**, not the D22 default: at levels already labeled dominant/spot the
    D22 default uses the path itself, which would make "forced path vs default" same-code there;
  * the concentration gradient needs **many** sources (K = 2N) in a narrowing band, so that it moves spread_f alone;
    T3-like spot instances (32 strong tones) would also be "dominant" (n_eff < 50) and confound the two features;
  * power: 4 points per level and run (2 instances × 2 seeds, team choice); with per-point noise of ~2–3% only gains
    of roughly ≥ 3% are resolved per level, so a small effect near a boundary may stay "no clear effect".
* **Setup (team choice: 2 fresh instances per level, N = 2048):** `e23_thresholds.py`, generator seeds 2300+ (never
  used). Dominance: K = 2N full-band long tones + 8 strong long tones at random frequencies with share s ∈ {0.05,
  0.15, 0.30, 0.45, 0.65}: measured n_eff 496–601, 79–124, 17–35, 8–9, 7–8 (labels barrage, barrage, dominant ×3;
  spread_f stays 0.64–0.99). Concentration: K = 2N tones (+10% chirps) in one band of width w ∈ {0.75, 0.50, 0.35,
  0.20, 0.10}: spread_f 0.93, 0.83, 0.75, 0.62, 0.47 (labels partial-band ×4, spot), n_eff 950–1060. Arms D21,
  D21b (A/A), path (`inits=("spectral", "tone", "path")`), same seed, order rotated; T = 5 s and 20 s; seeds 0, 1.
  240 runs, ~45 min, WIN-I5-120U, plugged in, kept awake.
* **Rule:** g = (f_D21 − f_path) / max(|f_D21|, 1e-2). Validity: |mean A/A| ≤ max(0.5%, 2 SE). Per gradient, run and
  level (4 points): beneficial if mean g ≥ +0.5% and ≥ 2 SE and both instances > 0; harmful if mean g ≤ −0.5% and
  ≤ −2 SE. Proposed threshold: the contiguous beneficial levels from the far end (low n_eff / low spread_f); the
  threshold lies between the last of them and the next level (geometric mean of median n_eff; arithmetic mean of
  median spread_f); the more conservative of the two runs; capped at n_eff ≤ 300 and spread_f ≤ 0.85 so every
  public instance stays on the default (B/C/D: n_eff 653–1340, spread_f 0.99; H: spread_f ≥ 0.88); no harmful level
  may lie inside the switch region. **E23 changes no default:** a changed threshold must be confirmed on a fresh set
  (E24).
* **Result (WIN-I5-120U, 2026-11-27, one thread, plugged in, kept awake; 240 runs, 0 late, 0 errors;
  `code/results/e23_report.md`):** validity: A/A +0.01% over 80 points (sd 3.59%, bound 0.81%). Gain of forcing the
  quiet-path start over D21 (mean over 4 points; [the two instances] where they disagree):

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

  * **Report fix (2026-11-27, before reading the conclusions):** the first report applied the contiguity rule from
    level 0, which is the end *close* to the public instances; the rule counts from the *far* end. Fixed in
    `cmd_report`, report regenerated; data and rule unchanged.
  * **Proposal by the rule:** n_eff: the 5 s run supports **n_eff < 51** (beneficial L4, L3, L2; L1 harmful), the
    20 s run only **n_eff < 8.1** (L3 "no clear", +2.8% with SE 1.7, breaks the contiguous run although L2 is
    +28.5%); the rule takes the more conservative, **8.1, a change that would need E24**. spread_f: no level is
    beneficial from the far end in either run → **no threshold** (keep 0.6). E23 changes no default.
  * **What the data show (mechanism):**
    * **The switch's real driver is dominance, and 50 sits in the crossover.** The path start gains +15% to +28%
      at n_eff ≤ 26 and *hurts* at n_eff ≈ 100 (−11.6% short, harmful; −21.5% long). The crossover lies between
      n_eff 26 and 101; today's 50 is at its geometric middle (51). Moving the threshold up would switch exactly
      where the path is harmful.
    * **The 20 s proposal of 8.1 rests on one underpowered level** (L3 long, +2.8% < 2 SE with 4 points), next to
      L2 long +28.5%; with 4 points per level the contiguity rule is fragile. Adopting 8.1 would give up the
      +24–28% gains at n_eff ≈ 26.
    * **Spectral concentration alone does nothing:** with many sources in a narrowing band (spread_f 0.75 → 0.47)
      the path start and the spectral start reach the same point (gain 0.00%; the path start was chosen as the main
      start on every point). The spot rule is therefore harmless but adds nothing on its own: the spot inputs that
      gained in E21b/E22 (a few strong tones in a band) also have n_eff 6–15 < 50.
    * **The path start is risky on broad instances:** at n_eff 548 (barrage-like) one instance lost 38%, and at
      spread_f 0.93 (partial-band) one lost 49–51%. This is why the switch must stay label-gated (§7.8).
  * **Team decision (2026-11-27): keep both thresholds (n_eff < 50, spread_f < 0.6); the rule's 20 s proposal
    (8.1) is not adopted and E24 is not run.** Reasoning, as recommended: keep n_eff < 50 (today's value; supported by the 5 s run at 51 and by the
    crossover), do not adopt 8.1 without E24; keep spread_f < 0.6 (harmless; simplifying the label to the dominance
    rule alone would also be possible, but needs no change). Optional E24: test n_eff < 8 vs < 50 on fresh
    dominance instances around n_eff 8–50 if the team wants the 20 s proposal checked.
  * **Caveats:** 2 instances × 2 seeds per level (team choice); one machine; generated instances only.
* **Files:** `code/experiments/e23_thresholds.py`, `code/results/e23_thresholds.json`, `e23_run.log`, `e23_report.md`.

### E25. How much time does the spectral start need? (2026-11-20, leeronmohaban; model v0.1)
*Numbered E12 locally before the merge; renamed because upstream's E12 is relax-and-round. The file names keep `e12_init_budget`.*
* **Question:** the start gets 0.35 of the budget: ~1.3 s short and ~5.1 s long. Does that time buy a better
  start or a better final f, or is it wasted (E5 plateau, E9b)?
* **Setup:**
  * `experiments/e12_init_budget.py run --repeats 3`, model v0.1 only (D18). The configuration is
    `v01_lbfgs_spec` (D15: spectral + L-BFGS, which returns when it converges, no exploration).
  * Start budget: 0.35 (reference), or capped at 2 / 1 / 0.5 s, through `init_frac = min(0.35, cap / (0.9
    max_time))`. The solver code is unchanged.
  * All 9 B/C/D instances, both runs, 3 repeats with a rotated order, 216 runs. No late run, no exception.
  * Apple M4, one thread, `caffeinate -i`, otherwise idle.
* **Result** (full tables in `results/e12_init_budget_report.md` and NOTES.md):

  | long run | start time | f_start B / C / D | final f, change vs 0.35 | paired by seed, better/worse of 27 | idle at the end (B / C / D) |
  |---|---|---|---|---|---|
  | 0.35 | 5.1 s | 0.2025 / 0.1983 / 0.2079 | (ref) | | 11.9 / 12.1 / 6.3 s |
  | cap 2 s | 1.6 s | 0.2021 / 0.1974 / 0.2069 | −2.30% (8/0/1 instances) | 18 / 9 | 15.2 / 15.5 / 10.5 s |
  | cap 1 s | 0.8 s | 0.2035 / 0.1963 / 0.2069 | −1.24% (6/0/3) | 15 / 12 | 16.0 / 16.3 / 11.2 s |
  | cap 0.5 s | 0.4 s | 0.2037 / 0.1948 / 0.2102 | −0.49% (6/0/3) | 15 / 12 | 16.6 / 16.7 / 10.4 s |

  * **The start does not improve with time.** Its f is the same from 0.4 s to 5.1 s on B/C (0.195–0.204). The
    exception is D at 0.4 s (0.2102 against 0.207).
  * **The start's f does not predict the final f.** The Spearman correlation within an instance is −0.60 to
    +0.67, with a mean of −0.02. The start picks a basin, and its f does not say how deep that basin is.
  * **Final f:**
    * No cap is clearly worse anywhere, except **0.5 s on D**: +2.6% to +4.5% on all 3 D instances, in both runs.
      0.5 s is too short for N = 4096.
    * The long-run gains of the caps (−0.5% to −2.3%) are not significant. The paired sign test is 18/9 for
      cap 2, p ≈ 0.12, and a coin flip for the others. The mean is carried by C_2/C_3 (−7.5%), whose own spread
      is 12–14%.
    * Even so, the default's long run (start 5.1 s) is worse than its own short run (start 1.3 s) on B and C:
      0.013487 against 0.013436, and 0.010299 against 0.010077. That fits D16's grader check on B_1.
  * **L-BFGS does not use the freed time.** It converges in ~1 s on B/C and ~6–7 s on D, whatever the start
    budget. So a shorter start only makes the idle time longer.
    * The short run idles too: 1.9–3.2 s of 4.5 s on B/C. On D it uses everything.
  * Same cap in both runs → identical f in 33 of 54 pairs. The other 21 differ because the number of LOBPCG
    chunks depends on timing (D10).
* **Conclusion:**
  * **0.35 of the long run is wasted on the start.** A cap of ~2 s, i.e. `min(0.35 · left, 2 s)`, is at least as
    good on every type, including D. It does not change the short run (0.35 × 4.5 < 2 s), and it frees ~3.5 s
    of the long run.
  * **The freed time only pays with a stage that uses it**, such as E10/D17's exploration: ~1.3 more L-BFGS runs
    from other starts at ~2.7 s each. With D15 alone the cap is a no-op (noise-level).
  * Do not cap below ~1 s: N = 4096 needs it.
  * **Next:** D17 against D17 + cap 2 s, long run, 9 instances × 3 repeats (~30 min). Adopt the cap only with
    D17 and only if that run confirms it. That also answers whether more exploration runs beat a deeper start.

### FR. Final run of the submitted solver on every instance (2026-11-27, eytanezer)
* **Question:** does the submitted solver (`code/solver.py`, the D22 default) return a valid point in time on every
  instance we have, and what does it reach? A record of the final solver, not a comparison: no decision.
* **Setup:** `code/experiments/final_run.py`. Instances: the 12 public ones and the 71 generated instances that some
  experiment ran (team choice; generated but never run, and left out: K1, K4-K6 of E18b, F1, F3-F5 of E19):
  H1-H8 (E12), AB, AB1, AC, BA, CD (E13), H01-H12 (E14), K2, K3 (E18b), F2, F6 (E19), G1, G2 (E20), T2-T7 ×2
  (E21), the 8 E22 points, the 20 E23 gradient instances. Each was rebuilt with its experiment's call and seed,
  saved with the package's `save_npz`, loaded back with `problem.load`, and its A checked equal to the generator's
  **exactly** (all 71; the input labels also match E22/E23's). Every run goes through
  `radar_package/common/runner.run`, the grader's own function (fresh process, untimed load, the clock from the
  `solver()` call); one run per instance and length, as in grading. M4PRO, one thread, kept awake
  (`caffeinate -i`), nothing else running, 2026-11-27 12:16-12:55.
* **Result:** **166/166 runs `ok`** (0 late, 0 errors); latest return 4.50 s (short) and 18.00 s (long); peak
  memory 1.8 GB (D-size instances). Every value is in `code/results/final_run_report.md`.
* **Analysis views (no decision):**
  * 20 s vs 5 s, by input label, mean of (f_short − f_long) / max(|f_short|, 1e-2): barrage +4.5% (22 instances),
    swept +5.7% (9), mixed +9.7% (2), pulsed +5.6% (2), partial-band +3.0% (10), dominant +1.3% (19), spot +0.5%
    (11), solved-wanted +0.2% (8; at the certified optimum already in 5 s).
  * **The 20 s run ends higher than the 5 s run on 4 instances:** H09 −2.83%, D_1 −0.47%, C_3 −0.18%, H07 −0.07%.
    D_1 repeats the packed-zip check earlier the same day (long 0.01155483883 both times; short 0.01150066443 vs
    0.01150066437), so on D_1 it is a reproducible property of the solver, not timing noise. Likely cause
    (inferred, not measured): the long run gives the spectral start 0.35 × 18 s instead of 0.35 × 4.5 s, and L-BFGS
    then converges in a different basin. (Interview: "when did your solver lose?")
  * **Same-machine repeat noise:** the 24 public runs were also run by the packed-zip check that morning (same
    code, same machine). The values differ by up to 1.95% (C_3 long; B_3/C_1 short +0.55-0.59%, C_2 long
    −0.77%), the rest by ≤ 0.07%. So differences below ~2% between two single runs here are within noise.
* **Conclusion:** the submission returns in time with a valid point on all 83 instances and both run lengths on
  this machine. Not shown: behaviour on the grader's (unknown, possibly slower) CPU; the Windows laptop's last
  grader check (D22, public only) is `code/results/v011_d22_grader_check.log`.
* **Files:** `code/experiments/final_run.py` (`build` / `run` / `report`), `code/results/final_run.json`,
  `final_run.log`, `final_run_report.md`; the instance files are rebuilt by `build` into
  `code/results/final_instances/` (git-ignored).

## 4. Current state (update this section when it changes)
* **Principle: do not overfit to the public instances (2026-11-20, team).** The grade comes from 24 *hidden*
  instances (5 per type and 4 that mix types), not from our 12.
  * Choose methods and parameters by mechanisms that hold for any instance (time left, N, J, spectrum, measured
    speed), never by `param.kind`.
  * Prefer simple, robust defaults judged by mean *and* worst-case regret across instances.
  * Do not specialize to one type when the win is within noise.
  * Fix the decision rule before an experiment.
  * **Report every experiment per input type as well (team, 2026-11-23).** Besides the pooled decision, show the
    result per type of instance (B-, C-, D-like, mixed, solved), because a pooled "no effect" can hide a method
    that helps one type and hurts another (E20). This is an analysis view: decisions and defaults stay pooled and
    by mechanism, and any per-type use must go through measured features and its own pre-registered test.
  * Report what a result does **not** show. For example, E11's advantage of "starts" over "perturb" comes from the 3
    C instances, so it is not a general result.
  * Before a default is final, confirm it on held-out instances that were never used for tuning. **Done since E12:**
    synthetic instances generated with `problem.Instance(arrays, meta)`, including mixed types (H1–H8, the E13
    mixes, H01–H12, F1–F6, G1–G2). Why we generate them, which set serves which experiment, the rules we follow
    and the evidence that they changed decisions: `NOTES.md` → "Synthetic instances: why we generate them".
* **Default since 2026-11-24: model v0.1.1, D22 on D21 on D19** (`code/model_v0_1_1/solver_v011.py`; D22, E22):
  (how the input type is detected: §7);
  the measured input label switches dominant / spot inputs to tone + quiet-path starts; every other label (all
  public instances) runs D21. **D21 on D19 since 2026-11-23** (`run_regime(after=
  "d21")`; E18b). After the main L-BFGS: relax_spec when ≥ 3 s are left and < 100 solves fit, else D19. Before
  that, **from 2026-11-21: D19** (D20): D17
  (spectral + L-BFGS complex64 → complex128, then "starts"), plus SDR multistart when ≥ 100 more solves fit.
  Track A of `docs/research_status_review_21_11_2026.md` builds on it (plan: A1 L-BFGS memory, A2 wanted-signal
  starts, A3 batched multi-start behind a go/no-go test; the review's Direction 1 is already rejected by E13).
  **A1 done (E17, 2026-11-21): negative.** No memory m ∈ {20, 40, 80} beats m = 10 by the pre-registered rule; the
  differences are local-minimum noise (per-seed spread 6–13%) and a larger m costs up to ~18% of the evaluations.
  m = 10 stays. **A2 done (E19, 2026-11-23): negative** (wanted-signal starts ≈ A/A noise; the spectral start
  already covers the wanted directions; `wanted_starts` stays off). **Track B's merge done (D21, E18b, 2026-11-23):
  relax_spec in the leftover time is the default.** Left in Track A: A3 (batched multi-start, go/no-go first);
  Track B: E20 done (negative); Track C: Direction 5. **The full list of untested leads
  (9, ranked; item 3 is the instructor's regime-detection lead, item 4 the threshold-tuning TODO E23) is `NOTES.md` → "Ideas queue"; everything tested is in the "Tested directions" table below it.**
* **Previous default:** **model v0.1, `v01_lbfgs_spec`** (spectral start + L-BFGS, init_frac 0.35; D15, E8)
  (`code/model_v0_1/solver_v01_lbfgs_spec.py`). It is best in both run lengths. E7 measured the portfolio
  variant at +17–48% over the GD baseline and +4–47% over stage 1. The spectral-only variant is a further
  ~1.5% better on average (E8).
  Previous best: stage 1, spectral start (LOBPCG) + GD, init_frac 0.35 (D9, D12;
  `code/improved_baseline/solver_spectral_gd.py`).
* **Baselines are v2 (D11):** complex64 and a fair λ_max. The v2 reference values are in
  `code/results/values.json` (Apple M4). This also changes the GD phase of the stage 1 solver (D11, consequence 2).
* **Submission packaging (2026-11-27, eytanezer, M4PRO):** the submission is the contents of `code/` (NOTES.md,
  "Layout") plus `slides.pdf`. Added `code/solver.py` (the entry point: same call as
  `model_v0_1_1/solver_v011.py`, the D22 default, no new logic) and `code/requirements.txt` (nothing beyond NumPy
  and SciPy; tested versions listed). Check: the tracked files of `code/` + these two zipped, unzipped into a
  fresh copy of `radar_package/` from git, then `python test_solver.py solver.py --run both` there: **all 24 runs
  `ok`**, latest 4.50 s (short) / 18.00 s (long), A at its certified optimum, peak memory 1.8 GB on D
  (`code/results/submission_grader_check.log`; one thread, kept awake, nothing else running). Still missing for
  the zip: `slides.pdf` and the group number in the file name.
  **Update (2026-11-27, elalgil):** group number **18**, so the zip is **`project_18_radar.zip`**. `slides.pdf`
  (13 pages: 12 slides + the AI slide) exported from `final_presentation/radar_slides.html` with headless Edge, and
  `slides.pptx` built with `final_presentation/build_pptx.py` (python-pptx): an **editable** PowerPoint (text
  boxes, tables, shapes, notes; only the SVG charts/diagrams are pictures), from the layout measured in the
  browser (`extract_layout.js`); README there. Title slide: group 18, Elal Gilboa, Eythan Nezer, Leeron Mohaban
  (2026-11-28). Still open: the handout's objective-vs-time curves.
* **Final run (FR, 2026-11-27, eytanezer, M4PRO):** the submitted `code/solver.py` on all 12 public + 71 generated instances, both runs, through the grader's runner: **166/166 `ok`**, latest 4.50 s / 18.00 s. The 20 s run ends higher than the 5 s run on H09, D_1, C_3, H07 (D_1 reproducible). Values: `code/results/final_run_report.md`.
* **Being run:** nothing. Done on 2026-11-23 (WIN-I5-120U):
  * **E18** (D21 vs D19): failed its rule on same-code noise; the default went back to D19 for a few hours.
  * **E18b** (noise-aware re-check, A/A arm, decided on points where D21 acts): **passed → D21 is the default**
    (+4.74% where it acts in the long run, 11/2/0 instances; one standby-hit point re-run with the team's OK).
  * **E19** (wanted-signal starts, Track A2): **negative**, `wanted_starts` stays off.
  * **E22** (confirmation on fresh instances): **passes → D22 adopted**: +9.52% (5 s) and +6.09% (20 s) on the
    switched points; public instances untouched by construction.
  * **E23 done (2026-11-27):** the dominance threshold 50 sits in the middle of the measured crossover (path
    +15–28% at n_eff ≤ 26, harmful at n_eff ≈ 100); the rule's 20 s proposal (8.1) rests on one underpowered level
    and is not adopted (would need E24); spectral concentration alone has no effect. **Team decision 2026-11-27:
    thresholds unchanged, E24 not run.**
  * ~~TODO E23 (2026-11-25, team): threshold sensitivity / tuning of the regime labels.~~ Done, see above. The thresholds of §7.6 were
    set from definitions and measured gaps, not tuned. Step 1 (no runs): gain of the switch vs n_eff and spread_f on
    the E21b/E22 points; step 2: dominance and concentration gradients on fresh instances with the D22 path forced,
    A/A arm, rule fixed before the run, every public instance kept on the default; step 3: a changed threshold is a
    default change, confirmed on a fresh set (E24). Plan in `NOTES.md` queue item 4; ask the team about instances
    before running.
  * **E21b** (paths per input type): **the quiet-path start fixes the strong-source types** (T6 dominant +31%,
    T3 spot +2–4%, both runs); it must be switched by the regime label (it is slightly worse on public B in the
    short run). E22 (confirmation on fresh instances) is next.
  * **E21a** (baseline profile per input type): the default is far from the best known on strong-source types
    (T6 dominant 50–58%, T3 spot), which are ill-conditioned (λ_max 583–702 vs 14) and iteration-limited at
    N = 2048; T2 partial-band is the most multi-basin. E21b is to be designed around these.
  * **E20** (Track B: relax_spec sweep rounding and polish-fit cap): **negative**, no arm qualifies; relax_spec
    unchanged. Its A/A noise (sd 0.13%) shows the frozen-point protocol is ~50× quieter than full-solver duels.
  * E1–E5, E2b, V1, V2, B1 and G1 are complete. O1 is fixed (D10, E5).
* **Next:**
  0. ~~O5, remaining part~~: closed 2026-11-23 as superseded (stage 1 is no longer a default; see O5).
  1. ~~Re-tune init_frac~~: done (E6, E6b → D12: 0.35).
  2. Start stage 2, a faster local solver: Barzilai–Borwein or nonlinear CG / L-BFGS on θ, and accelerated MM
     (PLAN.md). **Started as model v0.1 (D13):** L-BFGS, coordinate descent, Gershgorin MM, and the quiet
     tone/path starts are implemented and checked (V3). Benchmarked in E7, and the default is v01_lbfgs (D14).
     Next for v0.1:
     * **O6: use the long-run time that L-BFGS leaves idle** on N = 2048. E9: the cause is float32 resolution;
       continue in complex128 when complex64 L-BFGS stalls (0.2–1.1% on B_1, ~0 on C_1), then explore other
       starts / perturbations with the ~9–11 s still left. **E10 done:** exploration from other starts gains
       2.1% (short) / 3.4% (long) over D15 on all 9 B/C/D → D17 proposed; to do: official grader on all 12,
       then decide. Start budget (E25): the start does not improve after ~1 s, and 0.35 of the long run (~5 s)
       is wasted. A cap of `min(0.35 · left, 2 s)` is at least as good everywhere. It pays only together with
       D17's exploration, so next is D17 against D17 + cap 2 s (long run, 9 × 3).
     * confirm on all 12 public instances with the official grader;
     * ~~tune the L-BFGS memory~~: done in E17 (m = 10 stays; no m qualifies);
     * ~~ablate the starts~~: done in E8 (the spectral start alone is best, D15).
  2b. **Rank-2 escape, revisited (E11b):** the E11 0.00% was an implementation failure (unconverged rank-2
     descent). Converged, rounding + L-BFGS beat x* by +3.9% to +20.9% on 6 points, but with ~40 s of extra
     time. O7 is fixed. **E12 done:**
     * The pre-registered rule adopts `relax_rand` (random rank-2 relaxation → rounding → L-BFGS) when ≥ 10 s are
       left. It gains +3.7% over "starts" there and loses below 3 s.
     * But only 4/51 points had ≥ 10 s idle. On public data alone it qualifies from 6 s (+2.0%), and 22/51 points
       have that much idle time.
     * **Team decision (2026-11-20): keep D17 for now.** The long workflow stays with `starts`, and relax_rand is
       not wired into the solver. Left open for later: adopt it from 10 s, or re-test the 6 s threshold on fresh
       points with a tie-aware rule (b).
     * `--data public|synthetic|all` selects the course data, our synthetic data, or both.
  2c. **E13 (2026-11-20, eytanezer):** regimes. A strong wanted signal makes any N certified-optimal; small N
     crowded (synthetic mix) is where D15 loses most (13–20%), and SDR multistart fixes it → **D19 proposed**
     (D17 + SDR multistart when ≥ 100 solves fit; identical to D17 at N ≥ 2048). The spectral-start cap (E9b's
     untested lever) was tested and **rejected** (+7–30% worse on C). Decide D17 and D19 together.
  2d. **E14 (2026-11-20, eytanezer):** held-out check of D19 on 12 new synthetic instances, rule fixed before the
     run: **passes** against D17 and D15 (worse on none; gains at N ≤ 512). Remaining before adopting: the team
     decision, and the official grader on all 12 public instances with `solver_v02_regime.py`.
  2e. **E15 (2026-11-21, eytanezer):** window LNS is **closed** (negative). On all 9 B/C/D, x* is the certified
     global optimum of every window up to m = N/4 (sub-problem certificate PSD), and LNS accepted 0 windows at
     R = 6 s while starts gained +2.9% on average. Escaping x* needs > 25% of the samples to change at once.
  2f. **E16 (2026-11-21, eytanezer):** cheaper relax-and-round **qualifies** (E12's rule) at R = 3 s (+1.59% over
     starts, 12/1 instances) and 6 s (+2.45%, 14/1). It also beats E12's relax_rand. **D21 proposed:** relax_spec
     when ≥ 3 s are left. This is Track B's merge into the production line. **2026-11-23:** ported to model_v0_1_1
     and wired in as the default (regime.choose_after, keeps D19's SDR path when ≥ 100 solves fit). **E18 failed the
     rule → default back to D19**; where D21 acted it gained +2.05% (long, 26/2), the failures are same-code noise.
     **E18b passed → D21 adopted as the default (2026-11-23).**
  2g. **E19 (2026-11-23, elalgil): Track A2 closed, negative.** Wanted-signal starts give +0.13% / +0.23% on
     affected points, the same as two identical runs; the spectral start already points along the wanted signals.
     Removed from the ideas queue (`NOTES.md` → "Tested directions").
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
  * Evidence from G1 (M4, nothing else of ours running): one deterministic solver run twice by the grader and once
    by bench.py differs by up to 18–22% on B–D.
* **O4. Two D rows of E2 were disturbed by machine load:** D_1 long and D_2 short (see E2, †). Re-run gd and
  spec_gd on D_1–D_3 alone on an idle machine. D loads in 30–100 s per instance, so expect about 10 minutes for
  2 solvers × 3 instances × 2 runs.
  (Corrected: an earlier version said E2 and E3 stopped early. They did not.)
  **Resolved by E2b (2026-11-20):** in a clean re-run, spectral + GD wins D_1 and D_2 in both runs.
* **O5. [Closed 2026-11-23, superseded] The stage 1 solver changed under its evidence (2026-11-20, eytanezer).** D11 switched `baselines.run_gd` to
  complex64, and the frozen stage 1 solver (D9) calls it. So E2, E2b and E5 measured a slightly different solver
  (complex128 GD). Both gd and spec_gd get faster per iteration, so the ranking is expected to hold, but that has
  not been measured.
  * **To do:** `bench.py --solvers gd spec_gd --only B_1.npz C_1.npz D_1.npz`, both runs, back to back on one
    machine. Then update D9 and §4.
  * If the ranking holds, close this issue. If it doesn't, decide whether the stage 1 solver should pin the v1 GD.
  * **Partly answered by E6b (2026-11-20, elalgil):** on v2, spectral + GD beats GD from x0 in every clean
    comparison:
    * B_1: short +16%, long +15%;
    * C_1 short: +28%;
    * D_1 short: +13%.

    The long runs on C_1 and D_1 were disturbed by machine load and are still open.
  * **Closed 2026-11-23 (elalgil), superseded, not measured.** The issue concerns only the stage 1 solver (D9:
    spectral + GD), which has not been a default since D14 (L-BFGS). No current solver calls `baselines.run_gd`
    after a spectral start, so the remaining C_1/D_1 long-run check cannot change any decision. What stays true:
    the E2/E2b/E5 numbers are for complex128 GD, and E6b's clean comparisons on v2 kept the ranking. Mention this
    if the slides show stage 1 numbers.
* **O6. L-BFGS stops early in the long run and leaves time unused (2026-11-20, elalgil; from E8).**
  * On B_1 and C_1 (N = 2048) every L-BFGS variant returns at 3.6–13.6 s of an 18 s budget. The default
    (spectral) returns at 8.7–12.1 s, and the official grader saw 11.7 s on B_1 long.
  * Likely cause: the gradient is computed in complex64 (D11). Near the end, the improvement per step falls below
    float32 resolution, scipy's line search fails ("ABNORMAL_TERMINATION_IN_LNSRCH"), and the up to 20
    restarts fail the same way.
  * **This is the place for long-run-specific behaviour.** When L-BFGS stalls with time left, either continue in
    complex128 from the best point, or restart from another start and keep the best.
  * To do: verify the cause (log scipy's message per restart), implement one of the two, and re-run the long
    rows of E8.
  * **Cause verified by E9 (2026-11-20, eytanezer):** float32 resolution (scipy's ftol test with ftol = 0, then
    1-iteration restarts). A complex128 continuation gains 0.2–1.1% on B_1 and ≤ 3e-5 on C_1, then stops at a
    true local minimum, still leaving ~9–11 s of 18 s. So both candidates are needed: complex128 first (cheap),
    then exploration for the rest. Still open: implement, and re-run the long rows on all 6 B/C public instances.
  * **E9b (2026-11-20, leeronmohaban):** the θ-Hessian at the stall point is positive definite, so it is a true
    (flat) local minimum, not a saddle point. The complex128 gain depends on the basin (0.001–0.003% in E9b's
    4 runs, 0.2–1.1% on B_1 in E9). Escaping needs another basin (E10 "starts") or a rank-2 move (V4, E11).
* **O7. `model_v0_2.after._Tracker` compares values of different precision (2026-11-20, elalgil; from E11b).**
  * `run_lbfgs` keeps its best value as evaluated in complex64 (relative error up to ~2e-6). `_Tracker.offer`
    compares it with the exact f* and a threshold of 1e-9.
  * Effect in E11: all 19 rank2 "improvements" were noise. The exact final f was up to 2.1e-6 worse than f*, and
    rank2 retried u1 instead of moving on to u2–u4. No score effect (below the 1e-4 tie).
  * **Fix (not applied):** re-evaluate `b.x` with `param.objective` (one complex128 matvec) before comparing.
    `model_v0_1` has no tracker, so it is not affected. Check whether the pipeline's final "best" has the same
    precision mix.
  * **Resolved (2026-11-20, elalgil), in model v0.2 only:**
    * `_Tracker.offer` re-evaluates every candidate exactly before comparing, and logs the exact `f_end`.
    * `run_lbfgs` resets the incumbent's value to the exact one when it switches to complex128. Before, a real
      complex128 gain smaller than the complex64 error could be rejected.
    * Each costs one complex128 matvec.
    * Check: on B_1 long seeds 1 and 2, which had fake improvements in E11, rank2 now ends at exactly f* with
      0 "improvements", and it gets through 4 attempts instead of 3. perturb reproduces its E11 gains (+0.076%,
      +2.63%), and the E11 selftest passes.
    * Pipeline: `merge_best` still compares stage values of mixed precision. The error is ≤ ~2e-6 relative, far
      below the 1e-4 tie, and an exact re-evaluation at the deadline would cost a matvec at the worst moment, so it
      is left as is (documented here).
    * `model_v0_1` is frozen (D18) and unchanged. Its L-BFGS has the same incumbent mix at the precision switch,
      with an effect of ≤ 2e-6.

## 6. AI tools used (for the extra slide required by the handout)
| who | tool / model | used for |
|---|---|---|
| elalgil | Claude Code (Claude Opus 5.5) | baseline review and difficulty analysis (`docs/BASELINE_REVIEW.md`), literature lookup (Soltanalian & Stoica arXiv), stage 1 code (`code/improved_baseline/`), PLAN.md, this file, AGENTS.md; stage 1 experiments E1–E4 and E2b (`code/experiments/stage1_init.py`), the dual-certificate check on type A, the results tables in NOTES.md; the O1 fix (`lobpcg_timed`, D10) and its check E5; init_frac re-tuning E6/E6b and D12; model v0.1 from the research summary (`code/model_v0_1/`, D13) and its checks V3; benchmark E7 and the v0.1 default D14; the short-vs-long suite E8 (`experiments/e8_run_length.py`), D15 and O6; model v0.2, E11, and the rank-2 diagnosis E11b (`experiments/e11b_rank2_diagnosis.py`); the O7 fix; E12 (relax-and-round duel, `experiments/e12_relax.py`) and the synthetic held-out generator (`experiments/make_heldout.py`); the check of the status review against the logs, the Track A plan, and model v0.1.1 (D20); the machine registry rule (`code/machine.py`); E17 (L-BFGS memory, `experiments/e17_lbfgs_memory.py`); the D21 port into v0.1.1 (`regime.choose_after`) and its re-check E18 (`experiments/e18_d21_check.py`) and the noise-aware re-check E18b (`experiments/e18b_d21_noise.py`); the review of open research leads, the E19/E20 plans, the synthetic-data rationale in NOTES.md, and the coordination of two parallel Claude Code sessions that wrote the E19 (Track A2) and E20 (Track B) code (2026-11-23); the E19 review and revision (A/A arm, affected points) and its run; the ideas-queue cleanup ("Tested directions" in NOTES.md) |
| eytanezer | Claude Code (Claude Opus 5.5) | project scope review; baseline implementations (`code/baselines.py`, `core.py`), benchmark and plotting harness (`bench.py`, `plot_bench.py`, `make_values.py`), instance statistics (S0); the v2 baselines (complex64, fair λ_max, D11) with checks V1/V2; experiments B0, B1 and G1; NOTES.md baseline/official sections; these work_process entries; paper citations in the model v0.1 docstrings; the E8 report cross-regret fix; the O6 diagnosis E9 (`experiments/o6_diagnose.py`); the leftover-time options (`run_lbfgs` double_on_stall/stop_on_stall, pipeline exploration, `spectral_start(keep=)`) and experiment E10, proposed D17; the regime study E13 (`model_v0_2/regime.py`, synthetic mixed instances `experiments/mixed_instances.py`, `experiments/e13_regimes.py`), proposed D19; the held-out check E14 (`experiments/e14_heldout.py`, `mixed_instances.HELDOUT`); window LNS and E15 (`model_v0_2/lns.py`, `experiments/e15_window_lns.py`); cheap relax-and-round and E16 (`after.py` relax_spec, `experiments/e16_fast_relax.py`); literature survey of local-minimum escape methods (`docs/literature_escape_survey.md`); setup of a second Mac (M4PRO) and the submission packaging (`code/solver.py`, `code/requirements.txt`) with its packed-zip grader check; the final run FR (`experiments/final_run.py`) |
| leeronmohaban | Claude Code (Claude Opus 5.5) | the independent O6 check E9b (`experiments/o6_hessian_check.py`, θ-Hessian at the stall point, `docs/O6_LBFGS_STALL_DIAGNOSIS.md`); reading E8 and the comparisons of algorithm and start budget; reviewing E10 against the proposed follow-up; the start-budget experiment E25 (`experiments/e12_init_budget.py`) |
| _(add yours)_ | | |


## 7. Method note: input types and how the solver detects them (for the interview; 2026-11-25, elalgil)
This section explains, in one place, the input-type detection behind D22: which kinds of interference exist (from
the radar literature), what the solver is given, how it infers the type of an instance, why the thresholds are what
they are, what it costs, and what it does not guarantee. Evidence: E21a, E21b, E22 (§3); data tables: `NOTES.md` →
"Input types" and "Results: E21a / E21b / E22"; plan: `docs/E21_regime_detection_plan.md`.

### 7.1 Why the solver looks at the input at all
* The 24 hidden instances are unknown, and 4 of them mix types. Until E21 the solver adapted only to **time**
  (D19: SDR multistart when ≥ 100 local solves fit; D21: relax_spec when ≥ 3 s are left), which is measured and
  machine-aware.
* The instructor's suggestion was to identify the type of input and adapt the algorithm. We do it by **measuring
  the input**, never by its label `param.kind` (forbidden, AGENTS.md; not even listed in the package README, and
  meaningless for mixed instances).
* E21a showed why it matters: every B/C/D-sized instance we had (public and synthetic) was tone-dominated and
  full-band, and the default was 50–60% above the best known value on inputs with a few dominant sources.

### 7.2 What the solver is given (the documented interface)
`radar_package/README.md` (lines 26–36), the course package's own documentation, lists the data of an instance:
* `param.A` (N × N Hermitian): A = Σ_i c_i c_iᴴ − Σ_j s_j s_jᴴ;
* the **source parameters**: `param.freq, tau, width, chirp, amp` (K each) = f_i, τ_i, L_i, β_i, a_i of each
  interference source c_i[n] = a_i · exp(−((n − τ_i)/L_i)²/2) · exp(2πi (f_i n + β_i n²/2)), a Gaussian-windowed burst
  centred at time τ_i, of width L_i, at frequency f_i (cycles/sample), with chirp rate β_i;
* `param.s_freq, s_chirp, s_amp` (J each) = g_j, η_j, b_j of each wanted chirp s_j;
* `param.N, K, J`, `param.x0`.
The handout (`Project_handout.md`, line 51) adds: "inside your method you may use anything". So the source
parameters are legitimate input data. Since A is built from exactly these sources, they describe A directly, at no
cost, where an eigen-analysis of A would cost O(N³) (≈ 7 s at N = 2048, ≈ 55 s at N = 4096).

### 7.3 The kinds of interference in the literature, and where they sit in this model
The radar / RFI literature classifies interference qualitatively (no numeric thresholds for a model like ours):
narrowband (CW) vs wideband; spot, sweep and barrage jamming; pulsed and frequency-hopping emitters; spectrally
crowded bands with reserved gaps. Mapped onto the burst model:

| class | real-world sources | in this model (τ, L, f, β, a, K) | expected structure of A | covered by our instances |
|---|---|---|---|---|
| Narrowband / CW (the most common RFI in SAR) | communication carriers, CW emitters | long L (≈ N), fixed f | rank ~1 per tone, along one frequency | yes, as part of barrage |
| **Spot** jamming | a jammer on one frequency | a few strong long tones in a narrow band | very ill-conditioned (λ_max ≫ 1), large free part of the band | only A (N = 64); generated T3 |
| **Barrage** jamming / broadband noise | wideband jammers, a dense spectrum | many similar sources over the whole band | ~10% quiet subspace, many local minima | **public B/C/D**, H sets, generated T1 |
| **Partial-band**, crowded with gaps (spectrum sharing; Aubry, De Maio et al. 2014) | licensed / reserved bands | full-band tones except free gaps | exact null space from the gaps | generated T2 |
| **Pulsed** / bursty | other pulsed radars, TDMA bursts | short L (4–16), many τ | interference localized in time | generated T4 |
| Frequency hopping | hopping radios / radars | short bursts at random f | like pulsed, over the band | (as pulsed) |
| **Swept** / chirp (LFM) | sweep jamming, FMCW "crossing" interferers, LFM radars | large \|β\|·L | quiet regions along time-frequency diagonals | H sets (72–81% chirped), generated T5 |
| **Dominant** emitters | a few strong sources over a weak background | high dynamic range, few effective sources | very ill-conditioned (λ_max 583–702 vs 14 for B) | generated T6 |
| Wanted signals (an axis, not interference) | the echo the pulse should match | J, N·b² | strong → negative eigenvalue, easy | A, C (weak), H7 |

Sources: Aubry, De Maio, Piezzo, Farina, IEEE TAES 50(2), 2014 (course reference); Farina, NATO STO EN-SET-216-03;
spot / sweep / barrage jamming (Wikipedia "Radar jamming and deception"); SAR RFI models (MDPI Remote Sensing
16(6):1013; DIFNet arXiv 2403.02894; pulsed LFM RFI arXiv 2509.08693); FMCW crossing / parallel chirp interferers
(TI SWRA662). Full links: `NOTES.md` → "Input types".

### 7.4 The measured features (`model_v0_1_1/regime.py`, `input_features`)
Each source's energy is taken as **e_i = a_i² · min(L_i, N)** (amplitude squared times how long it lasts inside the
pulse; ‖c_i‖² up to a constant). Then:

| feature | definition | what it detects |
|---|---|---|
| φ_tone | share of energy with L ≥ N/4 | long, narrowband tones (CW) |
| φ_burst | share of energy with L ≤ 16 samples | short, wideband bursts (pulsed, hopping) |
| φ_chirp | share of energy with \|β\|·min(L, N) > 0.05 (cycles/sample swept during the burst) | swept / chirp interference |
| spread_f | entropy of the energy over 64 frequency bins, normalized to [0, 1] | 1 = spread over the whole band (barrage); low = concentrated (spot) |
| q_free | share of the 64 bins holding < 20% of the mean bin energy | free gaps (partial-band) |
| n_eff | participation ratio (Σ e)² / Σ e² | how many sources effectively hold the energy (thousands = barrage; a handful = dominant) |
| w_wanted | N · max_j b_j² | the most one wanted signal can lower f (strong → easy) |

A second, time-based label comes after the main L-BFGS (`time_label`): **many-solves** (≥ 100 more local solves fit),
**iteration-limited** (≤ 0.3 s left: the descent used the budget), else **converging**. It is the quantity D19/D21
already switch on. Every run logs the combined label, e.g. `barrage/converging`, in `best.info["regime_label"]`.

### 7.5 The decision rule (`input_label`) and why the order
The first matching rule wins:
1. w_wanted ≥ 0.5 → **solved-wanted** (first, because a strong wanted signal makes every method reach the same f;
   there is nothing to gain by any other path);
2. spread_f < 0.6 → **spot**;
3. n_eff < 50 → **dominant** (2 and 3 before the others because their mechanism, ill-conditioning by a few strong
   sources, dominates whatever else the interference contains: it makes the instance iteration-limited);
4. φ_burst ≥ 0.5 → **pulsed**; 5. φ_chirp ≥ 0.5 → **swept**;
6. at least two of (φ_burst ≥ 0.25, φ_chirp ≥ 0.25, q_free ≥ 0.2) → **mixed**;
7. q_free ≥ 0.2 → **partial-band**;
8. otherwise → **barrage** (the public B/C/D).

### 7.6 Where the thresholds come from (honest provenance)
None was tuned on results: all were fixed in code before E21a ran. Only one comes from experiments; the others are
definitions or placed in the gaps between our measured instances.

| threshold | value | provenance |
|---|---|---|
| W_SOLVED | N·b² ≥ 0.5 | **experiments**: E13 (4.0: every method ties), E19 (0.5 on F2/F6: every arm ties); C's 0.035 behaves like B |
| SPREAD_SPOT | spread_f < 0.6 | **measured gap**: A 0.38–0.47 vs every B/C/D/H instance 0.88–0.99 |
| N_EFF_DOMINANT | n_eff < 50 | **definition + measured gap**, then **checked by E23**: the path's gain crosses from +15–28% (n_eff ≤ 26) to harmful (n_eff ≈ 100); 50 is at the crossover's geometric middle |
| MAJOR / MINOR | 0.5 / 0.25 | definition: a majority / a substantial quarter of the energy |
| TONE_FRAC, BURST_L | N/4, 16 samples | our choice (lasts a large part of the pulse / matches short bursts of 4–16 samples) |
| CHIRP_SWEEP | 0.05 cycles/sample | our choice (a small fraction of the band; the public instances come out 13% chirped) |
| FREE_BIN | 20% of the mean | our choice |

The literature gave the **features** (which properties distinguish the classes), not the **cut-offs**.

### 7.7 Real values

| instance | spread_f | n_eff | φ_tone | φ_chirp | w_wanted | label |
|---|---|---|---|---|---|---|
| public A_1–A_3 | 0.38–0.47 | 3–6 | 0.86–0.92 | 0.07–0.23 | 4.0 | solved-wanted (rule 1) |
| public B_1–B_3 | 0.99 | 653–664 | 0.95 | 0.12–0.13 | 0 | barrage |
| public C_1–C_3 | 0.99 | 673–699 | 0.95–0.96 | 0.13 | 0.035 | barrage |
| public D_1–D_3 | 0.99 | 1280–1340 | 0.96 | 0.13–0.15 | 0 | barrage |
| synthetic H1–H6, H8 | 0.88–0.99 | 56–770 | 0.83–0.86 | 0.72–0.81 | ≤ 0.07 | swept |
| generated T3 spot | 0.40–0.50 | 6–15 | 1.0 | 0 | 0 | spot |
| generated T6 dominant | 0.52–0.77 | 2.5–12 | 1.0 | 0 | 0 | dominant (spot when spread_f < 0.6) |

The public B/C/D are far from both D22 thresholds (spread 0.99 vs 0.6; n_eff in the hundreds to thousands vs 50).

### 7.8 How the label is used, and what it costs
* **D22:** `REGIME_MAP_E22 = {dominant, spot: inits spectral + tone + path}`. On those labels the start portfolio
  also tries the quiet-path start (dynamic programming through the free time-frequency cells), which routes the
  pulse around the strong sources; every other label runs the D21 code unchanged.
* **Safety by construction:** all 12 public instances are labeled barrage or solved-wanted, so the D22 solver runs
  exactly D21's code on them (checked by `e22_regime_switch.py labels` and re-checked by every E22 run).
* **Cost:** 0.1–0.3 ms per solve (measured at N = 2048–4096; one O(K) pass over the sources, a 64-bin histogram),
  against 4.5 s / 18 s. A time-spread feature (5–19 ms) is kept out of the solver and computed only offline.
* **Robustness:** no random draw (seeded runs are unchanged); any exception sets the label to "unknown" and the
  solver takes the default path; if a hidden instance lacked the source fields, D22 simply would not fire.

### 7.9 What it does not guarantee (and the open TODO)
* The classes and the generator are ours: the hidden generator is unknown. D22 only changes the score if some
  hidden instances have dominant or concentrated interference.
* The thresholds sit in the gaps of the instances we know; the generator was designed with them, so "every
  generated instance gets its intended label" shows consistency, not validation.
* Behaviour **near the thresholds** is untested (E22's T6 k2, labeled spot at spread 0.52, gained only +0.8% / −1.9%).
* **spread_f uses each source's starting frequency f_i** (its frequency at n = 0). For tones that is the frequency;
  for chirps (instantaneous frequency f_i + β_i n) it is only where they start, so spread_f understates how far
  chirps spread (found while drawing `docs/input_types_illustrated.html`, 2026-11-27).
* **Generated partial-band gaps are not fully empty:** the generator starts chirped sources outside the gaps, but they
  then sweep into them (visible as diagonal streaks in the illustrated document).
* **E23 (2026-11-27), threshold sensitivity:** the dominance threshold 50 lies in the middle of the measured
  crossover (the path helps by 15–28% at n_eff ≤ 26 and hurts at n_eff ≈ 100); spectral concentration alone
  (many sources in a narrow band) gives no gain, so the spot rule is harmless but not what drives D22. See §3 E23.

### 7.10 Likely interview questions (short answers)
* *Why not `param.kind`?* Forbidden, not part of the documented field list, and meaningless for mixed instances.
* *Why the source parameters and not A?* They are documented input data, A is built from them, and they cost
  microseconds where an eigen-analysis of A costs seconds (O(N³)).
* *How were the thresholds chosen?* One from experiments (wanted strength), the others from the class definitions
  and the gaps between our measured instances, fixed before any E21 run; not tuned on results; tuning is E23.
* *Can it hurt the public instances?* No: they are labeled barrage / solved-wanted, so the code path is D21's
  exactly; differences between single grader runs are timing noise (E18b A/A).
* *What does it cost?* 0.1–0.3 ms per solve.
* *What if a hidden instance sits near a threshold?* Untested; E23 is planned for that.
