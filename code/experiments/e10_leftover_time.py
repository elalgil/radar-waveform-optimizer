"""E10: what should the solver do with the time L-BFGS leaves unused (O6)?

E9 showed that the default (v01_lbfgs_spec, D15) stops when complex64 L-BFGS can no longer see a decrease
(float32 resolution), returning at 6-8 s of an 18 s long run on N = 2048. This compares, back to back:

    v01_lbfgs_spec         the current default (D15): complex64 L-BFGS, 20 restarts, return
    v01_spec_f64           + a complex128 continuation when complex64 stalls (E9: 0.2-1.1% on B_1)
    v01_spec_f64_starts    + then, with the time left, L-BFGS from the spectral runners-up, tone and path starts
    v01_spec_f64_perturb   + then, with the time left, iterated local search: L-BFGS from the best point with
                           N(0, 1 rad) phase noise, keep the best (sigma from results/e10_sigma_pilot.log)

All four use the same start (spectral, init_frac 0.35); the extra stages only run when the main L-BFGS returns
with time left, so none of them branches on max_time or on the instance type.

Protocol (AGENTS.md timing discipline): one process, every instance loaded once, all 9 public B/C/D instances,
both runs, R repeats; each repeat runs the configurations in a rotated order (drift does not favour one), seed =
repeat. The value is the grader's: problem.objective(problem.project(x)). Every row records the time and the
L-BFGS evaluation counts (health check: a slowed run shows fewer evaluations). Results are saved after every run
(results/e10_leftover_time.json), so an interrupted run can be resumed with --resume.

Note on noise: the spectral start is itself time-dependent (LOBPCG runs as many chunks as fit, D10), so two
runs with the same seed can start in different basins. Only differences that hold across instances and repeats
count.

    python experiments/e10_leftover_time.py run [--repeats 3] [--only B_1.npz ...] [--runs short long] [--resume]
    python experiments/e10_leftover_time.py report
"""
import os
import sys

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse  # noqa: E402
import glob  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
PKG = os.path.abspath(os.path.join(CODE, "..", "radar_package"))
sys.path.insert(0, CODE)
sys.path.insert(1, PKG)
import problem  # noqa: E402
from model_v0_1.pipeline import run_config  # noqa: E402

RUNS = {"short": 5.0, "long": 20.0}
CONFIGS = ["v01_lbfgs_spec", "v01_spec_f64", "v01_spec_f64_starts", "v01_spec_f64_perturb"]
BASE = CONFIGS[0]
TIE = 1e-4                       # the grader's "practically equal" (relative)
OUT = os.path.join(CODE, "results", "e10_leftover_time.json")


def cmd_run(a):
    """Run every (instance, run, repeat, configuration) not yet in the json, saving after each one."""
    files = sorted(glob.glob(os.path.join(PKG, "public", "[BCD]_*.npz")))
    if a.only:
        files = [f for f in files if os.path.basename(f) in a.only]
    res = json.load(open(OUT)) if (a.resume and os.path.exists(OUT)) else {}
    res.setdefault("_meta", {"machine": platform.platform(), "configs": CONFIGS, "started": time.ctime()})
    for f in files:
        name = os.path.basename(f)
        t = time.perf_counter()
        p = problem.load(f)
        print(f"== {name} N={p.N} (load {time.perf_counter() - t:.0f} s)", flush=True)
        for run in a.runs:
            for rep in range(a.repeats):
                order = CONFIGS[rep % len(CONFIGS):] + CONFIGS[:rep % len(CONFIGS)]    # rotate per repeat
                for c in order:
                    rows = res.setdefault(name, {}).setdefault(run, {}).setdefault(c, [])
                    if any(r["rep"] == rep for r in rows):
                        continue
                    np.random.seed(rep)
                    t0 = time.perf_counter()
                    best = run_config(p, RUNS[run], c, seed=rep)
                    el = time.perf_counter() - t0
                    val = float(problem.objective(problem.project(best.x, p), p))
                    loc = best.info.get("local", {})
                    ex = best.info.get("explore_left", {}).get("runs", [])
                    rows.append({"rep": rep, "f": val, "time": el, "evals": loc.get("evals"),
                                 "evals128": loc.get("evals128"), "t_stall64": loc.get("t_stall64"),
                                 "t_stall128": loc.get("t_stall128"), "n_explore": len(ex),
                                 "explore_best": min([r["f"] for r in ex], default=None),
                                 "start": best.info.get("start", {}).get("label"),
                                 "error": best.info.get("error")})
                    print(f"{name} {run:5s} rep{rep} {c:22s} f={val:.8f} t={el:5.2f} evals={loc.get('evals')} "
                          f"n_explore={len(ex)}{'  LATE' if el > 0.9 * RUNS[run] + 0.05 else ''}"
                          f"{'  ERROR' if best.info.get('error') else ''}", flush=True)
                    json.dump(res, open(OUT, "w"))
    res["_meta"]["finished"] = time.ctime()
    json.dump(res, open(OUT, "w"))


def cmd_report(a):
    """Tables: mean f per instance and configuration, change vs the default, and a summary per run."""
    res = json.load(open(OUT))
    insts = sorted(k for k in res if not k.startswith("_"))
    lines = [f"# E10 report ({res['_meta'].get('machine')}, {res['_meta'].get('started')})", ""]
    late = [(i, r, c, x["time"]) for i in insts for r in res[i] for c in res[i][r] for x in res[i][r][c]
            if x["time"] > 0.9 * RUNS[r] + 0.05]
    errs = [(i, r, c) for i in insts for r in res[i] for c in res[i][r] for x in res[i][r][c] if x.get("error")]
    lines.append(f"Late runs: {late or 'none'}. Runs with an exception: {errs or 'none'}.")
    for run in ("short", "long"):
        lines += ["", f"## {run} run ({RUNS[run]:g} s)", "",
                  "Mean f over repeats; in brackets the change against the default (negative = better); "
                  "spread = (max - min) / mean over the repeats.", "",
                  "| instance | " + " | ".join(CONFIGS) + " | default spread |",
                  "|---|" + "---|" * (len(CONFIGS) + 1)]
        deltas = {c: [] for c in CONFIGS}
        wins = {c: [0, 0, 0] for c in CONFIGS}            # better / tie / worse than the default, per instance
        for i in insts:
            rows = res[i].get(run, {})
            if BASE not in rows:
                continue
            m = {c: np.mean([x["f"] for x in rows[c]]) for c in CONFIGS if c in rows}
            fb = [x["f"] for x in rows[BASE]]
            spread = np.ptp(fb) / abs(np.mean(fb)) if len(fb) > 1 else float("nan")
            cells = []
            for c in CONFIGS:
                if c not in m:
                    cells.append("-")
                    continue
                d = (m[c] - m[BASE]) / abs(m[BASE])
                deltas[c].append(d)
                wins[c][0 if d < -TIE else (1 if d <= TIE else 2)] += 1
                cells.append(f"{m[c]:.6f}" + ("" if c == BASE else f" ({100 * d:+.2f}%)"))
            lines.append(f"| {i} | " + " | ".join(cells) + f" | {100 * spread:.1f}% |")
        lines += ["", "| configuration | mean change vs default | better / tie / worse (instances) |", "|---|---|---|"]
        for c in CONFIGS[1:]:
            if deltas[c]:
                lines.append(f"| {c} | {100 * np.mean(deltas[c]):+.2f}% | {wins[c][0]} / {wins[c][1]} / {wins[c][2]} |")
        lines += ["", "Return times and exploration (mean over instances of each type):", "",
                  "| type | configuration | time | complex64 stall at | explore runs |", "|---|---|---|---|---|"]
        for ty in "BCD":
            for c in CONFIGS:
                xs = [x for i in insts if i.startswith(ty) for x in res[i].get(run, {}).get(c, [])]
                if not xs:
                    continue
                st = [x["t_stall64"] for x in xs if x.get("t_stall64")]
                lines.append(f"| {ty} | {c} | {np.mean([x['time'] for x in xs]):.1f} s | "
                             f"{(f'{np.mean(st):.1f} s ({len(st)}/{len(xs)})' if st else '-')} | "
                             f"{np.mean([x['n_explore'] for x in xs]):.1f} |")
    text = "\n".join(lines)
    print(text)
    open(os.path.join(CODE, "results", "e10_leftover_time_report.md"), "w").write(text + "\n")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--repeats", type=int, default=3)
    r.add_argument("--only", nargs="*")
    r.add_argument("--runs", nargs="+", default=["short", "long"], choices=list(RUNS))
    r.add_argument("--resume", action="store_true")
    sub.add_parser("report")
    a = ap.parse_args()
    {"run": cmd_run, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
