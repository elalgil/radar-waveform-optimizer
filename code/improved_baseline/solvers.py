"""Stage 1 solvers: a better starting point, then the unchanged baseline local solver.

    x_start = <init>(param, init_frac * time_left)      # "spectral" or "sdr" (or "chirp" = baseline start)
    best    = <local>(param, x_init=x_start, same clock)  # baselines.run_gd or baselines.run_power

Both stages share one `core.Clock`. The total stays within 0.9 * max_time, exactly as for the baselines, and
the local solver gets whatever time the start did not use.

Two forms of each solver:
  * run_<init>_<local>(param, max_time) -> core.Best. This form is for code/bench.py: it keeps the history
    (time, best f) for plots. `best.info` holds the start's diagnostics (see init_spectral / init_sdr).
  * solver_<init>_<local>(param, max_time) -> x. This is the grading interface, used by the wrappers
    solver_*.py.

Robustness: if the start raises for any reason, we fall back to the chirp x0, so a solver never fails because
of the start.
"""
import functools
import traceback

import numpy as np

from baselines import run_gd, run_power
from core import Clock

from .init_sdr import sdr_start
from .init_spectral import spectral_start

INIT_FRAC = 0.35         # default fraction of the time budget given to the starting point.
                         # E3 chose 0.3; E6/E6b (after the O1 fix) found 0.35 best in the short run and the long
                         # run flat over 0.1-0.5, so 0.35 was adopted (work_process.md D12)


def chirp_start(param, budget, rng):
    """The baseline start: the linear chirp param.x0 (no work)."""
    return np.asarray(param.x0, dtype=complex).copy(), {"init": "chirp", "t_init": 0.0}


INITS = {"chirp": chirp_start, "spectral": spectral_start, "sdr": sdr_start}
LOCALS = {"gd": run_gd, "power": run_power}


def run_init_local(param, max_time, init="spectral", local="gd", init_frac=INIT_FRAC, seed=0, init_kw=None):
    """Compute a starting point with `init`, then run the baseline `local` solver from it.

    Parameters
    ----------
    param, max_time : as in the grading interface.
    init : "chirp", "spectral" or "sdr". local : "gd" or "power".
    init_frac : fraction of the remaining time budget that the start may use.
    seed : seed of the random generator (LOBPCG block, rounding draws), for reproducible experiments.
    init_kw : extra keyword arguments for the init function, e.g. {"k": 8} or {"r": 16, "m": 64}.

    Returns
    -------
    core.Best with the best point, its value, the history (start included), and `.info` (start diagnostics).
    """
    clock = Clock(max_time)
    rng = np.random.default_rng(seed)
    budget = init_frac * clock.left()
    try:
        x_start, info = INITS[init](param, budget, rng, **(init_kw or {}))
    except Exception:                                    # never fail because of the start
        x_start, info = chirp_start(param, budget, rng)
        info["init_error"] = traceback.format_exc(limit=3)
    info["t_after_init"] = clock.elapsed()
    best = LOCALS[local](param, max_time, x_init=x_start, clock=clock)
    best.info = info
    return best


def _make(init, local):
    run = functools.partial(run_init_local, init=init, local=local)
    run.__name__ = f"run_{init}_{local}"
    return run


run_spectral_gd = _make("spectral", "gd")
run_spectral_power = _make("spectral", "power")
run_sdr_gd = _make("sdr", "gd")
run_sdr_power = _make("sdr", "power")


def solver_spectral_gd(param, max_time):
    """Grading interface: spectral start + GD baseline."""
    return run_spectral_gd(param, max_time).x


def solver_spectral_power(param, max_time):
    """Grading interface: spectral start + power-method baseline."""
    return run_spectral_power(param, max_time).x


def solver_sdr_gd(param, max_time):
    """Grading interface: low-rank SDR + randomization start + GD baseline."""
    return run_sdr_gd(param, max_time).x


def solver_sdr_power(param, max_time):
    """Grading interface: low-rank SDR + randomization start + power-method baseline."""
    return run_sdr_power(param, max_time).x
