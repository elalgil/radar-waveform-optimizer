"""Separate workflows for the short (5 s) and the long (20 s) run (work_process.md D16).

The grader calls solver(param, max_time) with max_time = 5 or 20, and we may use max_time to choose a method
(radar_package/README.md). E8 found the same best combination for both runs: the spectral start + L-BFGS,
init_frac 0.35 (D15). So both workflows start out identical. They are kept apart because their development
diverges from here on:
  * the **long** workflow has time left after L-BFGS converges: 6-11 s of 18 s on N = 2048 (O6, E8, E9). That time
    goes to an *after-convergence* stage (`LONG_AFTER`, empty for now; see "Next" in model_v0_1_1/README.md).
  * the **short** workflow is iteration-limited (D3). Its development is about converging faster.

Dispatch: `max_time <= SHORT_MAX_TIME` (10 s, between the two official run lengths) -> short, otherwise long. The
two workflows can also be forced by name (`run_short`, `run_long`), which experiments need: e.g. the long workflow
at max_time = 5, to see what its extra stages cost.

Every workflow returns a core.Best whose `.info` has:
  * "workflow": the name;
  * "t_end": the time when it returned;
  * "t_unused": our own deadline minus t_end, i.e. the time it left idle. This is the quantity O6 is about.
"""
from core import Clock

from .pipeline import run_pipeline

SHORT_MAX_TIME = 10.0       # max_time <= this -> short workflow (official runs: 5 s and 20 s)

# The main stage of each workflow: arguments of pipeline.run_pipeline. Both are the E8 winner (D15) for now.
SHORT_MAIN = dict(inits=("spectral",), local="lbfgs", init_frac=0.35)
LONG_MAIN = dict(inits=("spectral",), local="lbfgs", init_frac=0.35)

# After-convergence stages of the long workflow: functions (param, best, clock) -> core.Best, each run in order
# while time is left. They start from best.x. Empty until a candidate wins an experiment (README, "Next").
LONG_AFTER = []


def _finish(best, name, max_time):
    """Record which workflow ran and how much time it left unused (core.Clock deadline = 0.9 * max_time)."""
    clock = Clock(max_time, t0=best.clock.t0)
    info = dict(best.info or {})
    info.update({"workflow": name, "t_end": clock.elapsed(), "t_unused": max(0.0, clock.left())})
    best.info = info
    return best


def run_short(param, max_time):
    """Short workflow: spectral start + L-BFGS (D15). Returns core.Best."""
    best = run_pipeline(param, max_time, **SHORT_MAIN)
    return _finish(best, "short", max_time)


def run_long(param, max_time):
    """Long workflow: spectral start + L-BFGS (D15), then the after-convergence stages in LONG_AFTER (none yet).

    The main stage runs on its own clock (started inside run_pipeline). The after stages share the same start
    time, because best.clock.t0 is the time of the solver call, so they stop at the same 0.9 * max_time deadline.
    """
    best = run_pipeline(param, max_time, **LONG_MAIN)
    clock = Clock(max_time, t0=best.clock.t0)
    for stage in LONG_AFTER:
        if clock.left() <= 0:
            break
        try:
            b = stage(param, best, clock)
            if b is not None and b.x is not None and b.f < best.f:
                best.x, best.f = b.x, b.f
                best.hist.extend(b.hist)
        except Exception:                       # never lose the main stage's result to an after stage
            pass
    return _finish(best, "long", max_time)


def run_by_time(param, max_time):
    """Choose the workflow from max_time (see SHORT_MAX_TIME). This is what the grading wrapper calls."""
    if max_time <= SHORT_MAX_TIME:
        return run_short(param, max_time)
    return run_long(param, max_time)


def solver(param, max_time):
    """Grading interface: x from the workflow that max_time selects."""
    return run_by_time(param, max_time).x
