"""E12: does the spectral start need its current time budget, or is that time wasted?

Background:
  * E5: the quality of the spectral start (its f) stops improving after ~1.5-2 s of LOBPCG.
  * D12/D15: the start gets init_frac = 0.35 of the budget, i.e. ~1.6 s of the short run and ~6.3 s of the long.
  * E9b: in the long run ~4 s go to a start that no longer improves, and L-BFGS then converges in ~1 s.
Question: with the default solver (spectral start + L-BFGS, D15), how does the start budget change
  (a) the start (its f), (b) the local minimum L-BFGS converges to, (c) the time at which L-BFGS ends?
If (a) and (b) do not get worse with a shorter start, the time is wasted, and the freed time can go to
optimisation (for example the exploration of E10/D17).

Configurations (model v0.1 only, frozen by D18; the solver is unchanged, only `init_frac` is overridden):
    frac035  v01_lbfgs_spec, init_frac 0.35 (the current default, D15), the reference
    cap2     the same, start capped at 2.0 s
    cap1     the same, start capped at 1.0 s
    cap05    the same, start capped at 0.5 s
A cap of c seconds is init_frac = min(0.35, c / (0.9 max_time)): the pipeline gives the start init_frac of the
time left at its start, which is 0.9 max_time. In the short run (4.5 s) 0.35 is 1.6 s, so cap2 = frac035 there (a
free noise check). A deployed version would be min(0.35 * left, c): a cap, not a branch on max_time.

Per row: the grader's f, the return time, the start's f and time (`info["portfolio"]`), and the L-BFGS
evaluation count (health: a slowed run has fewer).

Protocol (AGENTS.md): one process, each instance loaded once, all 9 public B/C/D, both runs, R repeats, the
configuration order rotated per repeat, seed = repeat. Saved after every row (--resume continues).

    python experiments/e12_init_budget.py run [--repeats 3] [--only B_1.npz ...] [--runs short long] [--resume]
                                              [--out results/e12_init_budget.json]
    python experiments/e12_init_budget.py report [--out ...]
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
# label: (v0.1 configuration, start cap in seconds or None for init_frac 0.35)
CONFIGS = {"frac035": ("v01_lbfgs_spec", None), "cap2": ("v01_lbfgs_spec", 2.0),
           "cap1": ("v01_lbfgs_spec", 1.0), "cap05": ("v01_lbfgs_spec", 0.5)}
LABELS = list(CONFIGS)
REF = "frac035"
TIE = 1e-4                       # the grader's "practically equal" (relative)
DEFAULT_OUT = os.path.join(CODE, "results", "e12_init_budget.json")


def init_frac_for(cap, max_time):
    """init_frac that gives the start min(0.35 * T, cap) seconds, with T = 0.9 max_time (the pipeline's budget)."""
    return 0.35 if cap is None else min(0.35, cap / (0.9 * max_time))


def cmd_run(a):
    files = sorted(glob.glob(os.path.join(PKG, "public", "[BCD]_*.npz")))
    if a.only:
        files = [f for f in files if os.path.basename(f) in a.only]
    res = json.load(open(a.out)) if (a.resume and os.path.exists(a.out)) else {}
    res.setdefault("_meta", {"machine": platform.platform(), "configs": {k: list(map(str, v)) for k, v in CONFIGS.items()},
                             "started": time.ctime()})
    for f in files:
        name = os.path.basename(f)
        t = time.perf_counter()
        p = problem.load(f)
        print(f"== {name} N={p.N} (load {time.perf_counter() - t:.0f} s)", flush=True)
        for run in a.runs:
            T = RUNS[run]
            for rep in range(a.repeats):
                order = LABELS[rep % len(LABELS):] + LABELS[:rep % len(LABELS)]       # rotate per repeat
                for lab in order:
                    rows = res.setdefault(name, {}).setdefault(run, {}).setdefault(lab, [])
                    if any(r["rep"] == rep for r in rows):
                        continue
                    cfg, cap = CONFIGS[lab]
                    frac = init_frac_for(cap, T)
                    np.random.seed(rep)
                    t0 = time.perf_counter()
                    best = run_config(p, T, cfg, seed=rep, init_frac=frac)
                    el = time.perf_counter() - t0
                    val = float(problem.objective(problem.project(best.x, p), p))
                    info = best.info
                    loc = info.get("local", {})
                    rows.append({"rep": rep, "f": val, "time": el, "init_frac": frac,
                                 "t_start": info.get("portfolio", {}).get("t_portfolio"),
                                 "f_start": info.get("start", {}).get("f"),
                                 "start": info.get("start", {}).get("label"),
                                 "evals": loc.get("evals"), "message": loc.get("message"), "error": info.get("error")})
                    r = rows[-1]
                    print(f"{name} {run:5s} rep{rep} {lab:8s} f={val:.7f} t={el:5.2f}s start {r['t_start']:.2f}s "
                          f"f_start={r['f_start']:.4f} evals={r['evals']} unused={0.9 * T - el:4.1f}s"
                          f"{'  LATE' if el > 0.9 * T + 0.05 else ''}{'  ERROR' if r['error'] else ''}", flush=True)
                    json.dump(res, open(a.out, "w"))
    res["_meta"]["finished"] = time.ctime()
    json.dump(res, open(a.out, "w"))


def cmd_report(a):
    res = json.load(open(a.out))
    insts = sorted(k for k in res if not k.startswith("_"))
    m = res["_meta"]
    lines = [f"# E12 report ({m.get('machine')}, {m.get('started')} - {m.get('finished', 'unfinished')})", ""]
    rows_all = [(i, r, c, x) for i in insts for r in res[i] for c in res[i][r] for x in res[i][r][c]]
    late = [(i, r, c, round(x["time"], 2)) for i, r, c, x in rows_all if x["time"] > 0.9 * RUNS[r] + 0.05]
    errs = [(i, r, c) for i, r, c, x in rows_all if x.get("error")]
    lines.append(f"Late runs: {late or 'none'}. Runs with an exception: {errs or 'none'}.")
    for run in ("short", "long"):
        lines += ["", f"## {run} run ({RUNS[run]:g} s)", "",
                  f"Mean grader f over repeats; in brackets the change against {REF} (negative = better). "
                  f"Last column: {REF}'s spread over repeats, (max - min) / mean.", "",
                  "| instance | " + " | ".join(LABELS) + f" | {REF} spread |", "|---|" + "---|" * (len(LABELS) + 1)]
        deltas = {c: [] for c in LABELS}
        wins = {c: [0, 0, 0] for c in LABELS}
        for i in insts:
            rows = res[i].get(run, {})
            if REF not in rows:
                continue
            mean = {c: np.mean([x["f"] for x in rows[c]]) for c in LABELS if c in rows}
            fr = [x["f"] for x in rows[REF]]
            spread = np.ptp(fr) / abs(np.mean(fr)) if len(fr) > 1 else float("nan")
            cells = []
            for c in LABELS:
                if c not in mean:
                    cells.append("-")
                    continue
                d = (mean[c] - mean[REF]) / abs(mean[REF])
                deltas[c].append(d)
                wins[c][0 if d < -TIE else (1 if d <= TIE else 2)] += 1
                cells.append(f"{mean[c]:.6f}" + ("" if c == REF else f" ({100 * d:+.2f}%)"))
            lines.append(f"| {i} | " + " | ".join(cells) + f" | {100 * spread:.1f}% |")
        lines += ["", f"| configuration | mean change of the final f vs {REF} | better / tie / worse (instances) |",
                  "|---|---|---|"]
        for c in LABELS[1:]:
            if deltas[c]:
                lines.append(f"| {c} | {100 * np.mean(deltas[c]):+.2f}% | {wins[c][0]} / {wins[c][1]} / {wins[c][2]} |")
        lines += ["", "Where the time goes (mean over the instances of each type and the repeats). "
                  "L-BFGS time = return - start time; unused = 0.9 max_time - return.", "",
                  "| type | configuration | start time | f_start | L-BFGS time | return | unused | final f |",
                  "|---|---|---|---|---|---|---|---|"]
        T = 0.9 * RUNS[run]
        for ty in "BCD":
            for c in LABELS:
                xs = [x for i in insts if i.startswith(ty) for x in res[i].get(run, {}).get(c, [])]
                if not xs:
                    continue
                g = lambda k: np.mean([x[k] for x in xs if x.get(k) is not None])  # noqa: E731
                lines.append(f"| {ty} | {c} | {g('t_start'):.2f} s | {g('f_start'):.4f} | "
                             f"{g('time') - g('t_start'):.2f} s | {g('time'):.1f} s | {T - g('time'):.1f} s | "
                             f"{g('f'):.6f} |")
    text = "\n".join(lines)
    print(text)
    open(os.path.splitext(a.out)[0] + "_report.md", "w").write(text + "\n")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--repeats", type=int, default=3)
    r.add_argument("--only", nargs="*")
    r.add_argument("--runs", nargs="+", default=["short", "long"], choices=list(RUNS))
    r.add_argument("--resume", action="store_true")
    r.add_argument("--out", default=DEFAULT_OUT)
    rp = sub.add_parser("report")
    rp.add_argument("--out", default=DEFAULT_OUT)
    a = ap.parse_args()
    {"run": cmd_run, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
