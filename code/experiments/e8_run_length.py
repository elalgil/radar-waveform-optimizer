"""E8: should the solver behave differently in the 5 s and the 20 s run?

Question: for each run length, which combination of (starting point, main algorithm, start budget) is best? Is
the best short-run combination different from the best long-run one by more than the noise? If it is, the final
solver should branch on max_time (allowed: the solver receives max_time, README of radar_package). If not, one
combination for both is simpler to explain.

Why it could differ: in the short run (4.5 s, ~150-1000 L-BFGS evaluations) every second spent on a start is
taken from the main algorithm. In the long run (18 s) a better start or a slower-but-steadier method may pay off.
Stage 1 already saw a hint (E6: init_frac curve sharp in the short run, flat in the long run).

Usage, from code/:
    python experiments/e8_run_length.py selftest                 # every combination, 1 s runs, A_1 + B_1: runs and is on time?
    python experiments/e8_run_length.py run [--preset full|quick] [--instances ...] [--repeats R] [--runs short long]
    python experiments/e8_run_length.py report [--file results/e8_run_length.json]

Combinations (`--preset full`, 16 of them; a combination is "local|start|init_frac"):
    references   gd|chirp (= GD baseline v2, inside the pipeline), gd|spectral|0.35 (= stage 1)
    main x start {lbfgs, cd} x {chirp, spectral, tone, path, portfolio}, init_frac 0.35 (the start budget only
                 matters for starts that include the spectral one; the analytic starts cost ~0.01-0.45 s)
    polish       cd_lbfgs|spectral, cd_lbfgs|portfolio (CD for 70% of the main time, then L-BFGS)
    start budget lbfgs|spectral|0.15, lbfgs|portfolio|0.15 (does L-BFGS prefer less start time?)
`--preset quick` (6): gd|chirp, gd|spectral, lbfgs|{chirp, spectral, portfolio}, cd|portfolio.

Protocol (AGENTS.md timing discipline): one process, back to back; every instance is loaded once; each repeat
runs all combinations, the odd repeats in reverse order (machine drift does not favour one end); seed = repeat.
Every row records f, time, and a health count (L-BFGS evaluations / CD sweeps / GD history length), so slowed
runs can be spotted. Results are appended to results/e8_run_length.json (re-running adds repeats).

Report (per run length): mean f per instance, mean regret (% above the best combination of that row, averaged
over instances), mean rank, repeat spread; then the best short and the best long combination, and the *cross
regret*: how much worse the long-run winner is in the short run and vice versa. A cross regret within the
repeat spread means "no need to branch on max_time".
"""
import os
import sys

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
PKG = os.path.abspath(os.path.join(CODE, "..", "radar_package"))
sys.path.insert(0, CODE)
sys.path.insert(1, PKG)
import problem  # noqa: E402
from model_v0_1.inits import ALL_INITS  # noqa: E402
from model_v0_1.pipeline import run_pipeline  # noqa: E402

RUNS = {"short": 5.0, "long": 20.0}
START_SETS = {"chirp": ("chirp",), "spectral": ("spectral",), "tone": ("tone",), "path": ("path",),
              "portfolio": ALL_INITS}
LOCAL_SETS = {"gd": dict(local="gd"), "lbfgs": dict(local="lbfgs"), "cd": dict(local="cd"),
              "cd_lbfgs": dict(local="cd", polish="lbfgs", polish_frac=0.3)}


TIE = 1e-4      # the grader's tie rule: values within 0.01% count as equal (common/points.py)


def combo(local, start, frac=0.35):
    """Key of a combination in the results file: "local|start|init_frac"."""
    return f"{local}|{start}|{frac:g}"


def show(label):
    """Display form for markdown tables, where '|' would split the cell: 'lbfgs / chirp / 0.35'."""
    return label.replace("|", " / ")


def presets():
    full = [combo("gd", "chirp"), combo("gd", "spectral")]
    full += [combo(loc, s) for loc in ("lbfgs", "cd") for s in ("chirp", "spectral", "tone", "path", "portfolio")]
    full += [combo("cd_lbfgs", "spectral"), combo("cd_lbfgs", "portfolio")]
    full += [combo("lbfgs", "spectral", 0.15), combo("lbfgs", "portfolio", 0.15)]
    quick = [combo("gd", "chirp"), combo("gd", "spectral"), combo("lbfgs", "chirp"), combo("lbfgs", "spectral"),
             combo("lbfgs", "portfolio"), combo("cd", "portfolio")]
    return {"full": full, "quick": quick}


def run_combo(p, T, label, seed):
    """Run one combination once. Returns (core.Best, elapsed seconds)."""
    local, start, frac = label.split("|")
    kw = dict(LOCAL_SETS[local])
    t0 = time.perf_counter()
    best = run_pipeline(p, T, inits=START_SETS[start], init_frac=float(frac), seed=seed, **kw)
    return best, time.perf_counter() - t0


def health(best):
    """A per-run speed signal: L-BFGS evaluations, CD sweeps, or GD history length (thinned in the merge)."""
    info = best.info or {}
    for stage in ("polish", "local"):
        s = info.get(stage) or {}
        if "evals" in s:
            return int(s["evals"])
        if "sweeps" in s:
            return int(s["sweeps"])
    return len(best.hist)


def cmd_run(a):
    labels = presets()[a.preset]
    path = os.path.join(CODE, "results", a.out)
    res = json.load(open(path)) if os.path.exists(path) else {}
    for name in a.instances:
        t = time.perf_counter()
        p = problem.load(os.path.join(PKG, "public", name))
        print(f"--- {name}: N={p.N} (load {time.perf_counter() - t:.0f} s)", flush=True)
        out = res.setdefault(name, {})
        done = {r: len(next(iter(out.get(r, {}).values()), [])) for r in a.runs}   # repeats already stored
        for rep in range(a.repeats):
            order = labels if rep % 2 == 0 else labels[::-1]
            for run in a.runs:
                for lab in order:
                    best, el = run_combo(p, RUNS[run], lab, seed=done[run] + rep)
                    f = float(problem.objective(problem.project(best.x, p), p))
                    row = {"f": f, "time": el, "health": health(best),
                           "start": (best.info.get("start") or {}).get("label"), "error": best.info.get("error")}
                    out.setdefault(run, {}).setdefault(lab, []).append(row)
                    flag = "  LATE" if el > 0.9 * RUNS[run] + 0.05 else ""
                    flag += "  ERROR" if row["error"] else ""
                    print(f"  rep{rep} {run:5s} {lab:22s} f={f:.6f} t={el:5.2f}s health={row['health']:6d} "
                          f"start={row['start']}{flag}", flush=True)
                    json.dump(res, open(path, "w"), indent=1)


def cmd_report(a):
    res = json.load(open(os.path.join(CODE, "results", a.file)))
    insts = sorted(res)
    lines = []
    # Drop runs that returned late: on this laptop they come from standby / sleep (E8: one run took 491 s while the
    # Windows power log shows the machine in standby). A solver that hangs would show up here too, so the dropped
    # rows are listed and must be explained before a conclusion is drawn.
    dropped = []
    for i in insts:
        for run, combos in res[i].items():
            for lab, rows in combos.items():
                keep = [r for r in rows if r["time"] <= 0.9 * RUNS[run] + 0.5]
                dropped += [(i, run, lab, r["time"]) for r in rows if r not in keep]
                combos[lab] = keep or rows
    if dropped:
        lines.append("Dropped (returned late): " + "; ".join(f"{i} {run} {show(l)} {t:.0f}s" for i, run, l, t in dropped))
    # Runs that returned well before the deadline: the method stopped by itself and left time unused.
    early = [(i, run, show(lab), r["time"]) for i in insts for run, combos in res[i].items()
             for lab, rows in combos.items() for r in rows if r["time"] < 0.9 * RUNS[run] - 0.5]
    if early:
        lines.append(f"Returned early (time left unused): {len(early)} runs, e.g. "
                     + "; ".join(f"{i} {run} {l} {t:.1f}s" for i, run, l, t in early[:6]))
    winners = {}
    tables = {}
    for run in ("short", "long"):
        labels = sorted({lab for i in insts for lab in res[i].get(run, {})})
        if not labels:
            continue
        mean = {(i, l): np.mean([r["f"] for r in res[i][run][l]]) for i in insts for l in labels if l in res[i][run]}
        spread = {(i, l): (np.ptp([r["f"] for r in res[i][run][l]]) / max(mean[(i, l)], 1e-12)
                           if len(res[i][run][l]) > 1 else np.nan) for (i, l) in mean}
        best_row = {i: min(mean[(i, l)] for l in labels if (i, l) in mean) for i in insts}
        regret = {l: np.mean([(mean[(i, l)] - best_row[i]) / abs(best_row[i]) for i in insts if (i, l) in mean])
                  for l in labels}
        ranks = {l: [] for l in labels}
        for i in insts:                 # rank = 1 + number of combinations clearly better (grader's 0.01% tie rule)
            present = [l for l in labels if (i, l) in mean]
            for l in present:
                ranks[l].append(1 + sum(mean[(i, m)] < mean[(i, l)] - TIE * max(abs(mean[(i, l)]), 1e-12)
                                        for m in present))
        tables[run] = (labels, mean, regret)
        lines.append(f"\n### {run} run ({RUNS[run]:g} s)\n")
        lines.append("| combination | " + " | ".join(i[:3] for i in insts) + " | mean regret | mean rank | max repeat spread |")
        lines.append("|---|" + "---|" * (len(insts) + 3))
        for l in sorted(labels, key=lambda l: regret[l]):
            cells = [f"{mean[(i, l)]:.5f}" if (i, l) in mean else "-" for i in insts]
            sp = np.nanmax([spread.get((i, l), np.nan) for i in insts]) if any(
                not np.isnan(spread.get((i, l), np.nan)) for i in insts) else np.nan
            lines.append(f"| {show(l)} | " + " | ".join(cells) + f" | {100 * regret[l]:.1f}% | {np.mean(ranks[l]):.1f} | "
                         + (f"{100 * sp:.1f}%" if not np.isnan(sp) else "-") + " |")
        winners[run] = min(labels, key=lambda l: regret[l])
    if len(winners) == 2:
        lines.append("\n### Short vs long\n")
        for run, other in (("short", "long"), ("long", "short")):
            # Cross regret: how much worse the other run's winner is than *this* run's winner, per instance
            # (mean over instances). Not regret[w_other], which is measured against the best combination of each
            # row and is not 0 when both runs have the same winner.
            labels, mean, regret = tables[run]
            w, w_other = winners[run], winners[other]
            rel = [(mean[(i, w_other)] - mean[(i, w)]) / abs(mean[(i, w)])
                   for i in insts if (i, w) in mean and (i, w_other) in mean]
            r_other = float(np.mean(rel)) if rel else np.nan
            same = " (the same combination)" if w == w_other else ""
            lines.append(f"* best {run}: **{show(w)}**; the best {other}-run combination ({show(w_other)}){same} "
                         f"would be {100 * r_other:.1f}% worse here (cross regret).")
        lines.append("* Branch on max_time only if these cross regrets clearly exceed the repeat spread.")
    print("\n".join(lines))


def cmd_selftest(a):
    """Every combination of the full preset, with 1 s runs on A_1 and B_1: does it run, return on time, and
    report a start and a health count? This is a correctness check of the suite, not a measurement."""
    labels = presets()["full"]
    ok = True
    for name in ("A_1.npz", "B_1.npz"):
        p = problem.load(os.path.join(PKG, "public", name))
        for lab in labels:
            best, el = run_combo(p, 1.0, lab, seed=0)
            f = float(problem.objective(problem.project(best.x, p), p))
            bad = el > 0.9 + 0.05 or best.info.get("error") or not np.isfinite(f)
            ok &= not bad
            print(f"  {name} {lab:22s} f={f:.6f} t={el:.2f}s health={health(best)} "
                  f"start={(best.info.get('start') or {}).get('label')}" + ("  FAIL" if bad else ""), flush=True)
            if best.info.get("error"):
                print(best.info["error"])
    print("SELFTEST", "PASSED" if ok else "FAILED")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--preset", choices=["full", "quick"], default="full")
    r.add_argument("--instances", nargs="+", default=["B_1.npz", "C_1.npz", "D_1.npz"])
    r.add_argument("--repeats", type=int, default=2)
    r.add_argument("--runs", nargs="+", default=["short", "long"], choices=list(RUNS))
    r.add_argument("--out", default="e8_run_length.json")
    rp = sub.add_parser("report")
    rp.add_argument("--file", default="e8_run_length.json")
    sub.add_parser("selftest")
    a = ap.parse_args()
    {"run": cmd_run, "report": cmd_report, "selftest": cmd_selftest}[a.cmd](a)


if __name__ == "__main__":
    main()
