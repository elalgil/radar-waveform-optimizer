"""Regime-aware solver (E13; the default of model v0.1.1, D19/D20): measure the instance, then size each stage to it.

Why
---
The four public types behave differently for reasons we can *measure* inside the timed call, without looking at
`param.kind` (AGENTS.md: 4 of the 24 hidden instances mix types):

  * **Cost of one iteration** (one block product A @ X, measured once, ~1-50 ms). It decides whether L-BFGS
    converges inside the budget (A: in milliseconds; B/C, N = 2048: in ~1-3 s; D, N = 4096: not in 5 s, and
    only at ~11-12 s in the long run, E10). When it converges early, the rest of the time is for exploration;
    when it does not, every second spent elsewhere is lost descent.
  * **Strength of the wanted signals**, w = N max_j b_j^2: the most one wanted signal can lower f (the interference
    is scaled to f ~ 1). A: w = 4.0, so the optimum is the wanted chirp bent around the interference, the SDP is
    tight and every start reaches the global optimum (D6). C: w = 0.035, so C behaves like B (NOTES.md).
  * **Rank ratio** (K + J) / N: A has 17 sources for 64 samples (A is low rank, 75% zero eigenvalues), B/C/D
    have K = 2N.

Two stage sizes follow from the first quantity, and both scale with N on their own:

  1. **Start budget** = min(init_frac * T, start_cap * t_bp), t_bp = time of one N x 8 block product. The spectral
     start reaches its plateau after ~20-30 LOBPCG iterations (E5: B_1 at 0.4 s, D_1 at ~1.35 s on the laptop),
     but the fixed share 0.35 gives it 1.6 s (short) and 6.3 s (long). In the long run that is ~4-5 s spent past
     the plateau (E9b). A cap in *block products* rather than seconds follows the machine speed and N.
  2. **After convergence**: L-BFGS (complex64 -> complex128 -> stop, the E10 setting), then the E10 "starts"
     list (spectral runners-up, tone, path), then **iterated local search (perturb) until the deadline**. The
     "starts" list is finite (~13 points): on small N it is used up in milliseconds and the solver idled for the
     rest of the budget. Perturbation never runs out.

Everything is decided by time and measured cost, never by max_time or the instance type.
"""
import time

import numpy as np

from core import Best, Clock, phase
from improved_baseline.init_sdr import solve_burer_monteiro

from .after import run_after
from .inits import portfolio
from .local_lbfgs import run_lbfgs
from .utils import as_c64, merge_best

N_BP_COLS = 8          # columns of the timing block product (the spectral start uses blocks of 4-13 columns)


def features(param, A64, rng):
    """Cheap instance features, measured inside the timed call. Returns a dict.

    t_bp      seconds for one A64 @ X with X of N x 8 (best of 2: the first touch of A64 may be cold).
    w_wanted  N * max_j b_j^2: the largest decrease of f that one wanted signal can give (0 if J = 0).
    rank_ratio (K + J) / N.
    """
    N = param.N
    X = (rng.standard_normal((N, N_BP_COLS)) + 1j * rng.standard_normal((N, N_BP_COLS))).astype(np.complex64)
    ts = []
    for _ in range(2):
        t = time.perf_counter()
        A64 @ X
        ts.append(time.perf_counter() - t)
    b = np.asarray(getattr(param, "s_amp", np.zeros(0)), dtype=float)
    return {"N": N, "t_bp": min(ts), "w_wanted": float(N * np.max(b ** 2)) if b.size else 0.0,
            "rank_ratio": (param.K + param.J) / N}


MANY_SOLVES = 100      # if at least this many more local solves fit, explore by sampling (sdr), else by kicks
BM_RANK = 16           # rank of the Burer-Monteiro factor for the SDR multistart (E4 used r = 16 at N = 64)


def choose_explore(t_solve, left):
    """The exploration move for the time left, from the measured time of one local solve (L-BFGS to its stall).

    Why: on small N (~10 ms per solve, hundreds fit) the best local minimum is hit by only 0.2-5% of starts
    (E13 pilot, mix AB), and kicking the best point (perturb) stays near one basin: fresh diverse starts win.
    Fresh starts need a cheap good distribution, and at small N the SDP relaxation itself is cheap. On N >= 2048
    (~1 s per solve, ~5-15 fit) a few solves cannot sample a distribution; kicks from the best point keep its
    structure (E10: perturb -2.9% in the long run). No branch on N or type: only on how many solves fit.
    """
    if t_solve is not None and t_solve > 0 and left / t_solve >= MANY_SOLVES:
        return "sdr"
    return "perturb"


def sdr_multistart(param, x_star, clock, A64, rng, r=BM_RANK, bm_frac=0.2, bm_max=1.0):
    """Goemans-Williamson style sampling: solve the rank-r SDP factorization once (Burer-Monteiro), then round
    Gaussian draws V g to unimodular points and polish each with L-BFGS until the deadline. Keeps the best.

    Cost: the Burer-Monteiro solve gets min(bm_frac * time left, bm_max) seconds; every rounding is one local
    solve. Only chosen when >= MANY_SOLVES solves fit (small N), where the SDP is cheap.
    Returns core.Best with `.info` like model_v0_1_1.after (n_attempts, n_improved).
    """
    best = Best(clock, param.N)
    best.offer(np.asarray(x_star, dtype=complex), param.objective(x_star))
    f_star = best.f
    V = solve_burer_monteiro(param.A, min(r, param.N), min(bm_frac * clock.left(), bm_max), rng)[0]
    n, n_imp = 0, 0
    while clock.left() > 0.05:
        g = (rng.standard_normal(V.shape[1]) + 1j * rng.standard_normal(V.shape[1])) / np.sqrt(2.0)
        b = run_lbfgs(param, None, x_init=phase(V @ g), clock=clock, A64=A64, double_on_stall=True,
                      stop_on_stall=True)
        n += 1
        # O7 (v0.1.1): b.f may be a complex64 value (relative error up to ~2e-6) when the run ended out of time
        # before its complex128 continuation, while best.f is exact. Compare exact values only, as
        # after._Tracker does. One complex128 matvec per solve; this stage runs only where solves are cheap.
        f_end = None if b.x is None else float(param.objective(b.x))
        if f_end is not None and f_end < best.f * (1 - 1e-9):
            best.offer(b.x, f_end)
            n_imp += 1
    best.info = {"strategy": "sdr", "f_star": f_star, "n_attempts": n, "n_improved": n_imp}
    return best


def run_regime(param, max_time, init_frac=0.35, start_cap=None, after=("starts", "auto"), seed=0):
    """Spectral start + L-BFGS + after-convergence stages, with the start budget capped in block products.

    Parameters
    ----------
    init_frac : share of the budget the spectral start may use at most (D12/D15: 0.35).
    start_cap : if set, the spectral start gets at most start_cap * t_bp seconds (see the module docstring).
        None reproduces the fixed share of D15/D17.
    after : after-convergence stages, run in order while time is left: names of model_v0_1_1.after strategies,
        "sdr" (sdr_multistart), or "auto" (choose_explore: sdr if >= MANY_SOLVES more solves fit, else
        perturb). ("starts",) is the E10 / D17 setting.
    seed : random seed (LOBPCG block, random mixes, perturbations).

    Returns core.Best with `.info`: features, start budget, start, L-BFGS info, and per after-stage summaries.
    """
    clock = Clock(max_time)
    rng = np.random.default_rng(seed)
    N = param.N
    info = {}
    b0 = Best(clock, N)
    b0.offer(np.asarray(param.x0, dtype=complex), param.objective(param.x0))     # safety net
    parts = [b0]
    try:
        A64 = as_c64(param.A)
        feats = features(param, A64, rng)
        info["features"] = feats

        # 1. spectral start, budget capped by the measured cost
        budget = init_frac * clock.left()
        if start_cap is not None:
            budget = min(budget, start_cap * feats["t_bp"])
        cands = []
        port, pinfo = portfolio(param, budget, rng, inits=("spectral",), A64=A64, spectral_kw={"keep": cands})
        f0, lab0, x = port[0]
        info["start"] = {"label": lab0, "f": f0, "budget": budget, "t_end": clock.elapsed()}
        bs = Best(clock, N)
        bs.offer(x, f0)
        parts.append(bs)

        # 2. main L-BFGS: complex64, complex128 when it stalls, stop when that stalls too (E10)
        b = run_lbfgs(param, None, x_init=x, clock=clock, A64=A64, double_on_stall=True, stop_on_stall=True)
        parts.append(b)
        info["local"] = dict(b.info, t_end=clock.elapsed(), f=b.f)

        # 3. after convergence, in order, while time is left. "auto" picks the exploration move from the measured
        #    cost of one local solve in the previous stage (see choose_explore).
        used = lab0[len("spectral("):-1] if lab0.startswith("spectral(") else None
        info["after"] = []
        t_solve = None
        for name in after:
            if clock.left() <= 0.3:
                break
            if name == "auto":
                name = choose_explore(t_solve, clock.left())
            x_star = min((p for p in parts if p.x is not None), key=lambda p: p.f).x
            t_a = clock.elapsed()
            if name == "sdr":
                ba = sdr_multistart(param, x_star, clock, A64, rng)
            else:
                ba = run_after(name, param, x_star, clock, A64, rng, cands=cands, used_label=used)
            parts.append(ba)
            ai = ba.info
            if ai["n_attempts"]:
                t_solve = (clock.elapsed() - t_a) / ai["n_attempts"]
            info["after"].append({"strategy": name, "n_attempts": ai["n_attempts"], "n_improved": ai["n_improved"],
                                  "f": ba.f, "t_end": clock.elapsed(), "t_solve": t_solve})
    except Exception as e:                      # never fail: return the best point found before the error
        info["error"] = f"{type(e).__name__}: {e}"
    best = merge_best(clock, N, parts)
    info["t_end"] = clock.elapsed()
    best.info = info
    return best


def solver(param, max_time):
    """Grading interface, the v0.1.1 default (D19): no start cap (E13 rejected it), starts then auto."""
    return run_regime(param, max_time, start_cap=None).x
