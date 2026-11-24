# model_v0_1_1: the production line (Track A). Default: D22 on D21 on D19 (input-type switch, adopted after E22)

**Versioning (D20).**
* This package started as an exact copy of `code/model_v0_2` at commit `a075300`. Only the package name and the
  configuration prefix were renamed (`model_v0_2` → `model_v0_1_1`, `v02_*` → `v011_*`).
* Why a copy of v0.2 and not of v0.1: the chosen base, D19 (`regime.run_regime`), is built on v0.2's
  after-convergence strategies (`after.py`). Its evidence (E13, E14) was measured on exactly this code, and shipping
  the same code keeps that evidence valid.
* `model_v0_1` (tag `model-v0.1`) and `model_v0_2` are not changed. v0.2 stays the rank-2 research line (Track B,
  v0.2.1).
* Every Track A upgrade (`docs/research_status_review_21_11_2026.md` §5) goes here, and only after it passes a
  decision rule fixed before its experiment.

**Default, `solver_v011.py`: D21 on D19** (`run_regime(start_cap=None, after="d21")`). History (2026-11-23): default,
reverted when E18 failed its rule on same-code noise, adopted again when the noise-aware E18b passed (+4.74% where
D21 acts in the long run, 11/2/0 instances). The plan:

1. spectral start (LOBPCG, 0.35 of the budget);
2. L-BFGS in complex64, then complex128 when it stalls, then stop;
3. `regime.choose_after(t_main, left)`, from the measured time of step 2 and the time left:
   * ≥ 100 more local solves fit (small N): **D19 unchanged**: "starts" (D17: L-BFGS from the spectral runners-up,
     the tone and the path starts), then "auto" (SDR multistart there);
   * else ≥ 3 s left: **`relax_spec` (D21, E16)** until the deadline: rank-2 relaxation warm-started from the next
     pair of spectral candidates, at most 200 block products, rounding, L-BFGS polish of the best rounding, repeat;
   * else: D19 unchanged ("starts", then perturbation).

No branch on `param.kind`, N or max_time. `solver_v011_regime.py` keeps D19 alone (`after=("starts", "auto")`),
for comparisons.

**Changes made only in v0.1.1:**

| where | what | why |
|---|---|---|
| `regime.sdr_multistart` | accept a polished rounding on its exact objective (`param.objective`), not on L-BFGS's value | O7: that value may be complex64 (error up to ~2e-6) when a run ends before its complex128 continuation, while the incumbent is exact. This is the same fix as `after._Tracker`, and it costs one complex128 matvec per solve, only where solves are cheap. |
| `solver_v011.py` | the default wrapper | marks the default (D21 since E18b, 2026-11-23; D19 before) |
| `regime.choose_after`, `run_regime(after="d21")` | D21: relax_spec in the leftover time when ≥ 3 s are left and < 100 solves fit | E16 (+1.6% over starts at R = 3 s, +2.5% at 6 s, M4, N ≥ 2048). The first test keeps D19's SDR multistart on small N, which E16 never tested and E13/E14 showed wins there. |
| `after.py`, `escape.py`, `lns.py` | brought up to `model_v0_2` after E15/E16 (renames only) | relax_spec and the `max_evals` cap are needed by D21; old strategies unchanged (new options default to None) |

**Check:** official grader on all 12 public instances, both runs: D19 (`code/results/v011_grader_check.log`, `WIN-I5-120U`, 2026-11-21): all 24 runs `ok` (latest 4.53 s / 18.11 s); **D21 default** (`code/results/v011_d21_grader_check.log`, `WIN-I5-120U`, 2026-11-23): all 24 runs `ok` (latest 4.51 s / 18.02 s); **D22 default** (`code/results/v011_d22_grader_check.log`, `WIN-I5-120U`, 2026-11-24): all 24 runs `ok` (latest 4.51 s / 18.02 s). Type A at its certified optimum in both.

Running, from `radar_package/`:
```
python test_solver.py ../code/model_v0_1_1/solver_v011.py --run both
```

---

## Inherited from model v0.2 (unchanged apart from the renames)

**New in v0.2** (the research is in `docs/local_minima_research.md`, the experiment is E11):

| module | what | why |
|---|---|---|
| `escape.py` | `escape_vectors`: lowest eigenvectors of S = A − Diag(y) (timed LOBPCG, warm start) · `rank2_escape`: lift along u, descend in rank 2, round back · `guided_kick_candidates` · `window_kick` | V4: at the stuck point λ_min(S) < 0, so a rank-2 escape direction exists (Boumal's Riemannian staircase). The direction is localized in time. |
| `after.py` | `run_after(name, …)`: strategies for the time left after L-BFGS is stuck. `none`, `starts` (E10), `perturb` (E10), `rank2`, `guided`, `window`, `rank2_starts`, `relax_lift`, `relax_rand` | E11 compares them from identical frozen stuck points; E12 the relax-and-round pair at fixed budgets |
| `escape.py` (E12) | `solve_rank_lbfgs` (L-BFGS on the rank-r relaxation), `lift_rank`, `round_candidates` | E11b: the rank-2 escape failed only because its relaxed solve was not converged (0.8 s of GD) |

Checked by `python experiments/e11_escape.py selftest` (B_1):
* The rank-2 lift along the lowest eigenvector of S lowers the relaxed objective for small steps:
  F(Y_t) − f* = −4.4e-7, −4.8e-6, −3.1e-5 at t = 0.003, 0.01, 0.03. That is the theorem's strict descent. It goes
  uphill from t ≈ 0.1, hence the line search over t in `rank2_escape`.
* Every strategy runs, never returns worse than x*, and stays within its budget.

The rest of this README describes the inherited v0.1 code (names now `v011_*`).

---

## Inherited from model v0.1

This folder implements the algorithms proposed in `docs/radar_waveform_research_summary.md` (sections 5–7) on
top of stage 1 (`improved_baseline/`). In v0.1 everything was implemented and checked for correctness (V3).

**Default: `v011_lbfgs_spec`, the spectral start + L-BFGS, init_frac 0.35** (`pipeline.DEFAULT_CONFIG`, wrapper
`solver_v011_lbfgs_spec.py`; decision D15, experiment E8).
* E8 compared 16 start × algorithm × budget combinations in both run lengths. This one is best in **both** the
  5 s and the 20 s run, so the solver does not branch on max_time.
* The previous default (D14, E7: the portfolio of starts + L-BFGS, `v011_lbfgs`) gained 17–48% over the GD
  baseline and 4–47% over stage 1. The spectral-only variant is ~1.5% better on average and simpler.
* The summary's §7 pipeline loses by 22% on D_1 short, because its Gershgorin-MM exploration uses 60% of the time.
* **Known issue O6:** in the long run on N = 2048, L-BFGS stops early (at 8.7–12.1 s of 18 s) and leaves time
  unused.

**Time-dependent workflows** (`workflows.py`, D16):
* `run_by_time` picks the short workflow for max_time ≤ 10 s and the long one otherwise. Grading wrapper:
  `solver_v011_timed.py`.
* Both are spectral + L-BFGS for now.
* The long workflow has an after-convergence slot, `LONG_AFTER`, for using the time L-BFGS leaves idle.
* Every run reports `info["t_unused"]`.

## What comes from where

| research summary | here | notes |
|---|---|---|
| 5.1 minimal eigenvector | reused: `improved_baseline.init_spectral.spectral_start` | LOBPCG on a time budget (D5, D10). The summary's power iteration on λI − A converges far too slowly on our clustered spectrum. |
| 5.2 quiet tone | `inits.quiet_tone_starts` | analytic occupancy from the source parameters, ~0.01 s |
| 5.3 quiet path (DP) | `inits.tf_density`, `quiet_path`, `path_to_pulse` | Viterbi over a T × F time-frequency grid, smoothness penalty on jumps, ~0.3–0.45 s at N ≥ 2048 |
| 5.4 portfolio | `inits.portfolio` | every start scored exactly with **one** block product, best first |
| 6 coordinate descent | `local_cd.run_cd` | exact per-coordinate minimizer, incremental A x with an in-place BLAS axpy |
| 6 L-BFGS | `local_lbfgs.run_lbfgs` | scipy L-BFGS-B on θ; the clock is checked inside the objective |
| 6 Gershgorin-weighted MM | `local_mm.run_gmm` | x ← phase(D x − A x), D_n = Σ_k \|A_nk\| |
| 7 pipeline | `pipeline.run_pipeline`, configuration `v011_summary` | portfolio → explore → local → polish |
| 4.2 bound via `eigsh(which="SA")` | not used | ran > 10 min at N = 4096 (AGENTS.md pitfalls) |
| 4.3 Burer–Monteiro | not used | already measured as a start in stage 1 and dropped (D9) |

## Configurations (`pipeline.CONFIGS`)

| name | starts | local solver |
|---|---|---|
| `v011_gd` | chirp, tone, path, spectral | GD baseline (v2): isolates the effect of the new starts |
| `v011_cd` | same | coordinate descent |
| `v011_lbfgs` | same | L-BFGS |
| `v011_gmm` | same | Gershgorin MM |
| `v011_cd_lbfgs` | same | CD, then an L-BFGS polish on the last 30% |
| `v011_summary` | chirp, spectral, tone (+ path if N ≤ 1024) | the summary's §7: Gershgorin MM from the top 4 starts for 60% of the time, then L-BFGS |

The portfolio gets 35% of the budget (D12). The analytic starts run first, and the spectral start gets what is
left. One complex64 copy of A is shared by all stages. On any exception the pipeline returns the best point
found so far (x0 at worst).

## Correctness check V3 (`experiments/check_v01.py`, results in `results/check_v01.{json,log}`)

* **Coordinate descent:**
  * f never increases between sweeps (up to float32 rounding, ~1e-7 relative);
  * it ends at a coordinate-wise fixed point on A;
  * on A_1 it reaches the certified global optimum (gap 4e-9).
* **Gershgorin MM:**
  * D − A ⪰ 0 checked by dense eigvalsh;
  * f never increases.
  * D_n / λ_max ≈ 1.1 on A_1, but **4.3–6.5 on B/C**. So on B/C/D its steps are ~5× shorter than the power
    baseline's, and it is expected to lose to it there. Summary experiment 3 asked exactly this, and V3
    already answers it.
* **L-BFGS:** returns within its budget, and f(best) ≤ f(start).
* **Every configuration** returns by 4.51 s in the short run (on A, B and C).
* **Two bugs found and fixed while checking:**
  1. Merging the stage histories after the deadline cost ~0.1 s on A (300k entries). Fix: thin each
     history first (`utils.merge_best`).
  2. The quiet path was worse than the chirp: B_1 1.16–1.73, D_1 6.7. Causes: a frequency grid coarser than the
     long-tone interferers, and a width floor that ignored coherent accumulation. Both are explained in the
     `inits.tf_density` docstring. After the fix the path is the best start on B_1 (0.196).

First single-run indications (short run, possibly busy machine, **not a ranking**):
* Every configuration with L-BFGS (`v011_lbfgs`, `v011_summary`, `v011_cd_lbfgs`) reaches 0.0142–0.0152 on B_1/C_1,
  against ~0.017 for stage 1 and 0.018 for the GD baseline.
* CD alone reaches 0.016–0.019, GD from the portfolio 0.020–0.021, and Gershgorin MM 0.027–0.038.

## Running

From `code/`:
```
python experiments/check_v01.py                                     # V3 correctness checks
python bench.py --solvers gd spec_gd v011_gd v011_cd v011_lbfgs v011_cd_lbfgs v011_summary --only B_1.npz --runs short
```
Official check, from `radar_package/`:
```
python test_solver.py ../code/model_v0_1_1/solver_v011_lbfgs.py --run short
```

## Next
1. ~~Back-to-back benchmark to choose the default~~: done (E7 → D14: v011_lbfgs). Still to do: confirm on all 9
   public B/C/D instances and on type A with the official grader.
2. Ablation of the starts (summary experiment 1): with L-BFGS fixed, chirp only, spectral only, tone only,
   path only, and the full portfolio.
3. L-BFGS memory (5, 10, 20), and whether the CD → L-BFGS split beats L-BFGS alone.
4. Speed: complex64 is already used. Numba for the CD inner loop would remove the Python overhead (a sweep is
   27 ms against 3 ms for a matvec on B_1), but it adds a dependency, which must go into `requirements.txt`.

## Regime-aware candidate (E13, D19 proposed)
* `regime.py`: `features` (block-product time, wanted-signal strength N·max b², rank ratio, measured inside the
  call) and `run_regime`: D17's pipeline, then, once the starts list is used up, **SDR multistart** (one
  Burer–Monteiro solve, Gaussian roundings, each polished by L-BFGS) if ≥ 100 more local solves fit, else perturb.
  Optional `start_cap` (in block products) was tested and rejected in E13.
* `solver_v011_regime.py`: grading wrapper (`start_cap=None`). Official grader check:
  `results/e13_regime_grader_check.log`.
* Synthetic mixed instances for held-out checks: `experiments/mixed_instances.py`.
