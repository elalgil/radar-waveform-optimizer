# AGENTS.md: instructions for AI agents working in this repo

This is a 3-person university project: *radar waveform design under interference*, Optimization 67731, topic
`radar`. The deadline is **Sunday 6 December 2026, 23:00**. 80% of the grade is an interview in which **every
member must explain every method and result**. So your job is not only to make the solver better, but to leave a
clear record of what was done and why.

## 1. Read before you do anything
Read these in order. Do not propose or run work that these files show is already done, decided or ruled out.

1. `radar_project.md`: the project scope. It covers the problem, the instance types, the baselines, the
   submission, the grading and the timing rules.
2. `Project_handout.md`: the official course rules (deliverables, slides, the AI-usage slide, grading).
3. `radar_package/README.md`: the grading interface and the data in `param`.
4. `work_process.md`: **the decision log and the experiment log.** It says what was decided and why, which
   experiments were run and what they showed, the current best solver, the open issues and the next steps.
   This is the most important file for continuing the work.
5. `NOTES.md`: the lab notebook. It holds the environment, the package facts, the full instance statistics and
   the baseline tables.
6. `docs/BASELINE_REVIEW.md`: the analysis of the baselines and of why the problem is hard. It is a snapshot;
   its header lists the corrections.
7. `code/improved_baseline/PLAN.md` and `README.md`: the staged improvement plan, and the stage 1 code
   (starting points).

When you start, state in one or two lines which stage the work is in and which open issues apply to your task,
so the human can check that you read the history.

## 2. Hard rules (grading)
* The interface is `solver(param, max_time) -> x`. The packed solver must run with
  `python test_solver.py solver.py` inside `radar_package/`, with no changes.
* Time runs from the `solver()` call. **Return by 0.9·max_time**: 4.5 s in the short run, 18 s in the long run.
  A late return scores 0 on that instance. Importing the module is not timed, so do heavy imports at module level.
* Grading uses one CPU core. Benchmark with `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`
  and `VECLIB_MAXIMUM_THREADS` all set to 1 (`bench.py` and the experiment scripts already do this).
* **Never branch on `param.kind`.** 4 of the 24 hidden instances mix types. Decide from N, J, the spectrum and
  the measured matvec time.
* Always keep the best feasible point seen so far, and fall back to it (or to x0) on any exception.
* **Never modify `radar_package/`**, the course package, and especially not `radar_package/common/`.
* Any library is allowed (NumPy, SciPy, PyTorch, JAX; CPU only). Anything beyond NumPy and SciPy must go into
  `requirements.txt` **with its version**.

## 3. How to work
* **Before an experiment:** check `work_process.md` §3, in case it was already run.
* **After an experiment:**
  * save the raw output to `code/results/<name>.{json,log}`;
  * add an entry to `work_process.md` §3 (question, setup, result, conclusion, files);
  * also break the result down **per input type** (B-, C-, D-like, mixed, solved), as an analysis view only: the
    decision stays pooled and by mechanism, and the solver never branches on `param.kind`;
  * put large tables in `NOTES.md`;
  * update `work_process.md` §4 (Current state).
* **Decisions:** add a numbered entry to `work_process.md` §2 (what, why, evidence, status). Never silently change
  a default that a decision set. To overturn a decision, add a new one that marks the old one *superseded*.
* **Timing discipline:**
  * Timing noise is about ±10% even on an idle machine, and it shows directly in the objective, because B, C and
    D are iteration-limited.
  * Compare solvers **back to back in one session**.
  * **Do not run two benchmarks at the same time.**
  * Record the machine and the load with every result (see the next point).
* **Machine of every result (the team uses different machines):**
  * The machine IDs are in `NOTES.md` → "Machines" (currently `M4` and `WIN-I5-120U`). Before you run anything on
    a machine that is not listed, add a row for it.
  * Set the environment variable `RADAR_MACHINE` to your ID. Every new script writes
    `"machine": machine_info()` (from `code/machine.py`) into its JSON and prints `machine_tag()` as the first line
    of its log. Scripts written before this rule have no such field, so the work_process entry is the record for
    them.
  * Every `work_process.md` §3 entry states the machine ID in its Setup, and the §3 index has a **machine**
    column. Also state the load (idle, kept awake, other apps), the thread setting and the date.
  * **Compare only like with like:** a claimed improvement needs both sides run on the same machine, back to back.
    Never compare a number from one machine with a number from another, including `results/values.json` (M4)
    against a laptop run. Cross-machine differences are reported as machine effects.
  * A default change should be checked on the slower machine too, because the grader's CPU is unknown. A stage
    that only triggers with idle time may never trigger there (E11, E12).
* **Slow data:** loading a D instance takes 30–100 s (not timed). Reuse loaded instances inside one script,
  and use B_1 or C_1 for quick checks.
* **Code style:**
  * Every module and function gets a docstring that says what it does, what its parameters and return values
    are, and **why it is designed that way** (the interview will ask).
  * Prefer methods the team can explain over opaque tricks.
  * Put shared helpers in `code/core.py` or `code/improved_baseline/utils.py`.
* **Git:**
  * Do not commit, push, or rewrite history unless the human asks.
  * Never commit secrets, and never commit large binaries other than result plots.
  * Two teammates work in parallel, so pull before you edit shared files (`NOTES.md`, `work_process.md`,
    `bench.py`).
* **AI-usage slide:** add a row to `work_process.md` §6 saying which tool and model was used, and for what.

## 4. Known pitfalls (already paid for; do not repeat)
* A full `eigh` takes ~3.5–7 s at N = 2048 and ~42–58 s at N = 4096. A subset `eigh` is not faster.
* `eigsh(which="SA")` and shift-invert `eigsh` ran > 10 min at N = 4096. Use LOBPCG for bottom eigenvectors.
* SciPy's `lobpcg` has no time limit or callback, and a `maxiter` derived from timing overshot its budget by up
  to 80× (O1). Always use `init_spectral.lobpcg_timed`, which runs chunks and checks the clock between them
  (D10). It uses ≤ 0.93 of its budget, except that the first chunk always runs (~0.4 s on D).
* Importing SciPy inside the timed window cost 0.9 s once. Import at module level.
* **The laptop's standby ruins timings.** `time.perf_counter` keeps counting while the machine is in standby. One
  E8 run "took" 491 s, and the E6b slowdowns were standby too (Windows power log, events 506/507). Disable sleep,
  or keep the machine awake, for any experiment longer than a few minutes, and check for late rows.
* `eigsh` for λ_max at its default tolerance costs 0.8–1.4 s on D. A 1% upper estimate (`baselines.lam_max_upper`,
  tol=1e-3) costs 0.22 s and is enough for a monotone MM step (D11).
* `code/baselines.py` is shared by the baselines **and** the stage 1 solver. Changing it changes both (O5). Log such a change
  as a decision, and re-check the solvers that depend on it.
* Peak memory on D is ~1.3 GB, set by `problem.load` (A + C + temporaries), not by the solver (G1).
* Type A is already solved to global optimality by the baselines (`work_process.md` D6). Improvements must come
  from B, C and D.
* The power-method baseline is projected gradient with step 1/λ_max, which is far too short. GD beats it
  everywhere on B, C and D.

## 5. Repo map
```
AGENTS.md            this file
work_process.md      decisions + experiment log + current state + open issues + AI usage   <- keep updated
NOTES.md             lab notebook: environment, facts, instance stats, baseline tables
radar_project.md     project scope       Project_handout.md   course rules
docs/                BASELINE_REVIEW.md (baseline analysis, difficulties, literature, starting points)
radar_package/       course package: problem.py, test_solver.py, public/*.npz   (DO NOT MODIFY)
code/
  core.py            Clock (0.9·max_time), Best (best-so-far + history), phase, fval, grad_theta
  baselines.py       baseline 1 (GD on phases) and baseline 2 (power-method MM), v2 = complex64 (D11); baseline_*.py wrappers
  bench.py           in-process benchmark (1 thread, histories) -> results/*.json; plot_bench.py
  make_values.py     results/bench.json -> results/values.json (the test_solver.py --compare file); rerun after each bench
  improved_baseline/ stage 1: spectral and SDR starting points + baseline local solvers (see its README, PLAN)
  model_v0_1/        research-summary algorithms (D13): quiet tone/path starts, portfolio, coordinate descent,
                     L-BFGS, Gershgorin MM, pipeline + v01_* configurations (see its README; checks V3). Frozen (D18)
  model_v0_2/        v0.1 + after-convergence strategies and rank-2 research (E11, E12; Track B)
  model_v0_1_1/      the production line (D20): copy of v0.2, default D19 = solver_v011.py (Track A goes here)
  experiments/       one-off experiment scripts (instance_stats.py, stage1_init.py, o1_lobpcg_timing.py,
                     check_gradient.py, check_power_monotone.py)
  results/           raw results: json + log + png
```
