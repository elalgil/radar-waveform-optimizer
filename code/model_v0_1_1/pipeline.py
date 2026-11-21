"""Model v0.1 pipeline: portfolio of starts -> (exploration) -> main local solver -> (polish).

    1. portfolio   every requested start, scored exactly with one block product   (inits.portfolio)
    2. explore     optional: a short run of `explore` from each of the top-k starts; the winner goes on
    3. local       the main local solver on the best point so far
    4. polish      optional: a second local solver for the last share of the time

The time split is in shares of the remaining budget: `init_frac` of it for the portfolio, `explore_frac` for
the exploration (split equally over the k starts), and `polish_frac` of what is left after that for the polish.
Every stage runs on a utils.SubClock inside one core.Clock (deadline 0.9 * max_time). One complex64 copy of A is
made once and shared by all stages. The result is one core.Best with a merged history and `.info` per stage.

Local solvers (all have the signature run(param, max_time, x_init, clock, ...) -> core.Best):
    gd     baselines.run_gd (v2, complex64; D11). The stage 1 local solver.
    power  baselines.run_power (v2).
    cd     local_cd.run_cd: coordinate descent, exact per coordinate (summary 6).
    gmm    local_mm.run_gmm: Gershgorin-weighted MM (summary 6).
    lbfgs  local_lbfgs.run_lbfgs: L-BFGS on the phases (summary 6).

Named configurations (CONFIGS) are what bench.py and the solver_*.py wrappers run:
    v011_gd        all starts + GD: stage 1 plus the new starts. This isolates the effect of the portfolio.
    v011_cd        all starts + coordinate descent.
    v011_lbfgs     all starts + L-BFGS.
    v011_gmm       all starts + Gershgorin MM (summary experiment 3).
    v011_cd_lbfgs  all starts + CD, then an L-BFGS polish on the last 30%.
    v011_summary   the research summary's section 7 as written: chirp, eigenvector and tone starts (plus the
                  path when N <= 1024), Gershgorin MM from every start for 60% of the time, then L-BFGS.
None of these is the decided default yet: that is for the experiments (README.md, "Next").
"""
import traceback

import numpy as np

from baselines import run_gd, run_power
from core import Best, Clock

from .inits import ALL_INITS, portfolio
from .local_cd import run_cd
from .local_lbfgs import run_lbfgs
from .local_mm import run_gmm
from .utils import SubClock, as_c64, merge_best

LOCALS = {"gd": run_gd, "power": run_power, "cd": run_cd, "gmm": run_gmm, "lbfgs": run_lbfgs}
_TAKES_A64 = {"cd", "gmm", "lbfgs"}          # the baselines make their own complex64 copy (D11, unchanged)


def _run_local(name, param, x, clock, A64, lbfgs_kw=None):
    fn = LOCALS[name]
    if name == "lbfgs" and lbfgs_kw:
        return fn(param, None, x_init=x, clock=clock, A64=A64, **lbfgs_kw)
    if name in _TAKES_A64:
        return fn(param, None, x_init=x, clock=clock, A64=A64)
    return fn(param, None, x_init=x, clock=clock)


EXPLORE_MIN_LEFT = 0.3     # seconds: do not start another exploration run with less time than this left


def _exploration_starts(param, kind, best_x, spectral_cands, used_label, rng, sigma):
    """Generator of (label, x) starting points for the leftover-time exploration (E10).

    kind "starts":  the runners-up of the spectral start (other bottom eigenvectors and random mixes of them,
                    best f first), then the quiet tone and quiet path starts. Each is a different place on the
                    torus, so L-BFGS from it can end in a different local minimum (E9: two LOBPCG seeds ended
                    2.1% apart on C_1; E8: tone/path beat the spectral start on D_1 short).
    kind "perturb": iterated local search. Each start is the current best point with Gaussian phase noise of
                    standard deviation `sigma` radians: far enough to leave the current basin, close enough to keep
                    most of its structure. Unlimited (the loop stops on time).
    """
    if kind == "starts":
        for f, lab, x in sorted(spectral_cands, key=lambda c: c[0]):
            if lab != used_label and lab != "x0":
                yield f"spectral:{lab}", x
        from .inits import quiet_path_starts, quiet_tone_starts      # cheap analytic starts, computed lazily
        for lab, x in quiet_tone_starts(param)[:1] + quiet_path_starts(param)[:1]:
            yield lab, x
    elif kind == "perturb":
        k = 0
        while True:
            k += 1
            yield f"perturb{k}", best_x() * np.exp(1j * sigma * rng.standard_normal(param.N))
    else:
        raise ValueError(kind)


def run_pipeline(param, max_time, inits=ALL_INITS, init_frac=0.35, local="cd",
                 explore=None, explore_top=1, explore_frac=0.0, polish=None, polish_frac=0.0,
                 seed=0, spectral_kw=None, lbfgs_kw=None, explore_left=None, explore_sigma=1.0):
    """Run the whole pipeline (see the module docstring). Returns a core.Best with `.info`.

    Parameters
    ----------
    inits : starts for the portfolio. init_frac : share of the budget for the portfolio (D12: 0.35 for the
        spectral start; the analytic starts cost little on top).
    local : main local solver (a key of LOCALS).
    explore, explore_top, explore_frac : if `explore` is set, run it from each of the explore_top best starts
        with explore_frac of the remaining time split equally, then continue from the best result.
    polish, polish_frac : if `polish` is set, it gets polish_frac of the time left after the explore stage.
    seed : random seed (LOBPCG block, CD sweep order).
    lbfgs_kw : extra arguments for every L-BFGS run (local_lbfgs.run_lbfgs), e.g. double_on_stall=True.
    explore_left, explore_sigma : leftover-time exploration (E10). If the main local solver returns with time left
        (it stalled: E9), run L-BFGS again from other starting points until the time is up, and keep the best.
        "starts" uses the spectral runners-up, then the tone and path starts; "perturb" uses random phase
        perturbations of the best point (sigma radians). Triggered by time left, not by max_time, so on an
        instance where the main solver uses the whole budget (D) it does nothing.
    """
    clock = Clock(max_time)
    rng = np.random.default_rng(seed)
    N = param.N
    info = {}
    b0 = Best(clock, N)
    b0.offer(np.asarray(param.x0, dtype=complex), param.objective(param.x0))   # safety net: x0 is always there
    parts = [b0]
    try:
        A64 = as_c64(param.A)

        # 1. portfolio
        spectral_cands = []                             # filled by spectral_start: runners-up for exploration
        skw = dict(spectral_kw or {})
        if explore_left == "starts":
            skw["keep"] = spectral_cands
        cands, info["portfolio"] = portfolio(param, init_frac * clock.left(), rng, inits=inits, A64=A64,
                                             spectral_kw=skw)
        f0, lab0, x = cands[0]
        info["start"] = {"label": lab0, "f": f0}
        bs = Best(clock, N)
        bs.offer(x, f0)
        parts.append(bs)

        # 2. exploration
        if explore is not None and explore_frac > 0:
            top = cands[:max(1, explore_top)]
            each = explore_frac * clock.left() / len(top)
            results = []
            for f_c, lab, xc in top:
                b = _run_local(explore, param, xc, SubClock(clock, each), A64)
                results.append((b.f, lab, b))
                parts.append(b)
            results.sort(key=lambda r: r[0])
            x = results[0][2].x
            info["explore"] = {"local": explore, "per_start": {lab: fv for fv, lab, _ in results},
                               "winner": results[0][1]}

        # 3. main local solver, leaving polish_frac of the time for stage 4
        main_time = clock.left() * (1.0 - (polish_frac if polish else 0.0))
        b = _run_local(local, param, x, SubClock(clock, main_time), A64, lbfgs_kw)
        parts.append(b)
        info["local"] = getattr(b, "info", {"local": local})
        x = b.x

        # 3b. leftover-time exploration (E10): only when the main solver returned with time left
        if explore_left is not None and clock.left() > EXPLORE_MIN_LEFT:
            def best_x():
                return min((p for p in parts if p.x is not None), key=lambda p: p.f).x
            # the spectral candidate the main run started from ("spectral(v1)" -> "v1"), not to be repeated
            used = next((lab[len("spectral("):-1] for _, lab, _ in cands if lab.startswith("spectral(")), None)
            runs = []
            for lab, xs in _exploration_starts(param, explore_left, best_x, spectral_cands, used, rng,
                                               explore_sigma):
                if clock.left() <= EXPLORE_MIN_LEFT:
                    break
                be = _run_local(local, param, xs, clock, A64, lbfgs_kw)
                parts.append(be)
                runs.append({"start": lab, "f": be.f, "t_end": clock.elapsed()})
            info["explore_left"] = {"kind": explore_left, "runs": runs}

        # 4. polish
        if polish is not None and clock.left() > 0:
            bp = _run_local(polish, param, x, clock, A64)
            parts.append(bp)
            info["polish"] = getattr(bp, "info", {"local": polish})
    except Exception:                       # never fail: return the best point found before the error
        info["error"] = traceback.format_exc(limit=4)

    best = merge_best(clock, N, parts)
    best.info = info
    return best


CONFIGS = {
    "v011_gd": dict(local="gd"),
    "v011_cd": dict(local="cd"),
    "v011_lbfgs": dict(local="lbfgs"),
    "v011_gmm": dict(local="gmm"),
    "v011_cd_lbfgs": dict(local="cd", polish="lbfgs", polish_frac=0.3),
    # The research summary, section 7: explore with Gershgorin MM from each start (60% of the budget), then
    # L-BFGS. Starts: chirp, eigenvector, tone, plus the quiet path only when N <= 1024 (as written there).
    "v011_summary": dict(local="lbfgs", explore="gmm", explore_top=4, explore_frac=0.6),
    # Spectral start only + L-BFGS: the winner of both run lengths in E8 (D15).
    "v011_lbfgs_spec": dict(local="lbfgs", inits=("spectral",)),
    # E10 candidates (O6 fix): the same, plus a complex128 continuation when complex64 L-BFGS stalls (E9) ...
    "v011_spec_f64": dict(local="lbfgs", inits=("spectral",), lbfgs_kw=dict(double_on_stall=True)),
    # ... plus leftover-time exploration from the spectral runners-up, then the tone and path starts ...
    "v011_spec_f64_starts": dict(local="lbfgs", inits=("spectral",), explore_left="starts",
                                lbfgs_kw=dict(double_on_stall=True, stop_on_stall=True)),
    # ... or from random phase perturbations of the best point (iterated local search). sigma = 1 rad from the
    # E10 pilot (results/e10_sigma_pilot.log, one seed, long run): with 0.1 and 0.3 every perturbed run fell back
    # into the same local minimum; with 1.0 it found 0.01315 on B_1 and 0.01096 on C_1 (vs 0.01358 / 0.01166).
    "v011_spec_f64_perturb": dict(local="lbfgs", inits=("spectral",), explore_left="perturb", explore_sigma=1.0,
                                 lbfgs_kw=dict(double_on_stall=True, stop_on_stall=True)),
}

# The v0.1 default.
#   D14 (E7): the full portfolio + L-BFGS ("v011_lbfgs").
#   D15 (E8, 16 combinations x both run lengths): the spectral start alone + L-BFGS is best in *both* the 5 s and
#   the 20 s run (mean regret 2.4% / 0.9%, vs 4.0% / 2.5% for the portfolio), so the solver does not branch on
#   max_time. Wrapper: solver_v011_lbfgs_spec.py.
DEFAULT_CONFIG = "v011_lbfgs_spec"


def run_config(param, max_time, name, **overrides):
    """Run a named configuration (CONFIGS), with optional overrides of its parameters."""
    kw = dict(CONFIGS[name])
    if name == "v011_summary":
        kw["inits"] = ("chirp", "spectral", "tone") + (("path",) if param.N <= 1024 else ())
    kw.update(overrides)
    return run_pipeline(param, max_time, **kw)


def _runner(name):
    def run(param, max_time):
        return run_config(param, max_time, name)
    run.__name__ = f"run_{name}"
    run.__doc__ = f"bench.py form of configuration {name!r}: returns core.Best."
    return run


def _solver(name):
    def solver(param, max_time):
        return run_config(param, max_time, name).x
    solver.__name__ = f"solver_{name}"
    solver.__doc__ = f"Grading interface for configuration {name!r}: returns x."
    return solver


RUNNERS = {name: _runner(name) for name in CONFIGS}
SOLVERS = {name: _solver(name) for name in CONFIGS}
# Module-level names, so bench.py can refer to "model_v0_1_1.pipeline:run_v011_cd" and the wrappers can import
# solver_v011_cd: run_v011_gd, solver_v011_gd, run_v011_cd, solver_v011_cd, ...
globals().update({f"run_{n}": f for n, f in RUNNERS.items()})
globals().update({f"solver_{n}": f for n, f in SOLVERS.items()})
