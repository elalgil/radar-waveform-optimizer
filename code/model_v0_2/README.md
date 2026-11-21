# model_v0_2: model v0.1 + escapes from local minima

**Versioning (D18).** This package started as an exact copy of `code/model_v0_1` at git tag `model-v0.1`. Only
the package name and the configuration prefix were renamed (`v01_*` → `v02_*`). `model_v0_1` stays frozen; to go
back to it, use its own wrappers (`code/model_v0_1/solver_v01_*.py`) or `git checkout model-v0.1`. New work goes
into v0.2 only.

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

The rest of this README describes the inherited v0.1 code (names now `v02_*`).

---

## Inherited from model v0.1

This folder implements the algorithms proposed in `docs/radar_waveform_research_summary.md` (sections 5–7) on
top of stage 1 (`improved_baseline/`). In v0.1 everything was implemented and checked for correctness (V3).

**Default: `v02_lbfgs_spec`, the spectral start + L-BFGS, init_frac 0.35** (`pipeline.DEFAULT_CONFIG`, wrapper
`solver_v02_lbfgs_spec.py`; decision D15, experiment E8).
* E8 compared 16 start × algorithm × budget combinations in both run lengths. This one is best in **both** the
  5 s and the 20 s run, so the solver does not branch on max_time.
* The previous default (D14, E7: the portfolio of starts + L-BFGS, `v02_lbfgs`) gained 17–48% over the GD
  baseline and 4–47% over stage 1. The spectral-only variant is ~1.5% better on average and simpler.
* The summary's §7 pipeline loses by 22% on D_1 short, because its Gershgorin-MM exploration uses 60% of the time.
* **Known issue O6:** in the long run on N = 2048, L-BFGS stops early (at 8.7–12.1 s of 18 s) and leaves time
  unused.

**Time-dependent workflows** (`workflows.py`, D16):
* `run_by_time` picks the short workflow for max_time ≤ 10 s and the long one otherwise. Grading wrapper:
  `solver_v02_timed.py`.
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
| 7 pipeline | `pipeline.run_pipeline`, configuration `v02_summary` | portfolio → explore → local → polish |
| 4.2 bound via `eigsh(which="SA")` | not used | ran > 10 min at N = 4096 (AGENTS.md pitfalls) |
| 4.3 Burer–Monteiro | not used | already measured as a start in stage 1 and dropped (D9) |

## Configurations (`pipeline.CONFIGS`)

| name | starts | local solver |
|---|---|---|
| `v02_gd` | chirp, tone, path, spectral | GD baseline (v2): isolates the effect of the new starts |
| `v02_cd` | same | coordinate descent |
| `v02_lbfgs` | same | L-BFGS |
| `v02_gmm` | same | Gershgorin MM |
| `v02_cd_lbfgs` | same | CD, then an L-BFGS polish on the last 30% |
| `v02_summary` | chirp, spectral, tone (+ path if N ≤ 1024) | the summary's §7: Gershgorin MM from the top 4 starts for 60% of the time, then L-BFGS |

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
* Every configuration with L-BFGS (`v02_lbfgs`, `v02_summary`, `v02_cd_lbfgs`) reaches 0.0142–0.0152 on B_1/C_1,
  against ~0.017 for stage 1 and 0.018 for the GD baseline.
* CD alone reaches 0.016–0.019, GD from the portfolio 0.020–0.021, and Gershgorin MM 0.027–0.038.

## Running

From `code/`:
```
python experiments/check_v01.py                                     # V3 correctness checks
python bench.py --solvers gd spec_gd v02_gd v02_cd v02_lbfgs v02_cd_lbfgs v02_summary --only B_1.npz --runs short
```
Official check, from `radar_package/`:
```
python test_solver.py ../code/model_v0_2/solver_v02_lbfgs.py --run short
```

## Next
1. ~~Back-to-back benchmark to choose the default~~: done (E7 → D14: v02_lbfgs). Still to do: confirm on all 9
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
* `solver_v02_regime.py`: grading wrapper (`start_cap=None`). Official grader check:
  `results/e13_regime_grader_check.log`.
* Synthetic mixed instances for held-out checks: `experiments/mixed_instances.py`.
