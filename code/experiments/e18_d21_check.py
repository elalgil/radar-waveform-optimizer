"""E18: re-check of D21 (relax_spec in the leftover time) as the v0.1.1 default, against D19, on this machine.
From code/:

    python experiments/e18_d21_check.py run    [--data ...]   # both arms x points x both runs (resumable)
    python experiments/e18_d21_check.py report [--data ...]   # applies the rule -> results/e18_report*.md

Question: does the full v0.1.1 solver with D21 (regime.choose_after: relax_spec when >= 3 s are left and fewer than
100 more local solves fit, else D19's starts -> auto) beat D19 in complete grading-path runs, on the slower machine?
E16's evidence came from the after-stage alone (frozen 20 s stuck points, R = 2/3/6 s), on M4, on N = 2048-4096 only.
Three things E16 could not show, and E18 checks:
  1. the full solver: the after stage starts wherever the main L-BFGS leaves it, with the time really left;
  2. the second machine (WIN-I5-120U), where less time is left after the main stage (AGENTS.md: check a default
     change on the slower machine);
  3. instances E16 never saw, including N = 64-1024, where D21's switch interacts with D19's SDR multistart.

Setup:
  * Arms: d19 = run_regime(after=("starts", "auto")) (the previous default) and d21 = run_regime(after="d21")
    (the new default, solver_v011.py). Both start_cap=None, same seed: same spectral start and main L-BFGS, so the
    arms differ by the after stage (and timing noise). Order alternated per seed.
  * T = 5 s and 20 s, fresh complete calls; f exact (problem.objective of the projected x, as the grader).
  * Points, seeds 0-2:
      public    B_1-3, C_1-3, D_1-3 (E16's instances; a machine re-check, not held out)
      e12       H1-H8 (results/heldout; E16's synthetic instances; not held out)
      e14       H01-H12 (experiments/mixed_instances.HELDOUT, N = 64-2048, mixed types): **never used by E16**,
                so this is D21's held-out set.
    A_1 is a sanity point (both arms, seed 0: must stay at -3.650098). 29 instances x 3 seeds x 2 runs x 2 arms
    = 348 runs, about 75 min.
  * Machine recorded in the JSON (code/machine.py); one thread, kept awake, nothing else running.

Decision rule (fixed before the run; work_process E18). Paired gain g = (f_d19 - f_d21) / max(|f_d19|, 1e-3),
per-instance means over the seeds, an instance tied when |its mean g| < 0.1%.
  Long run (T = 20 s), where D21 is meant to act:
    (a) mean g over all instances >= +0.5%;
    (b) better on >= 2/3 of the non-tied instances;
    (c) worst instance mean >= -1%;
    (d) public mean > 0, and the held-out e14 mean >= -0.1% (D21 must not hurt the instances it was not built on);
  Short run (T = 5 s), where little time is left and D21 mostly does not trigger:
    (a') mean g >= -0.1%; (c) worst instance mean >= -1%; (d') e14 mean >= -0.1%;
  Both runs: (e) no run returned after 0.9 T + 0.1 s, and no errors.
Adoption: D21 stays the default only if both runs pass. Otherwise solver_v011.py goes back to D19 and D21 stays
proposed, with E18's result.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e11_escape as E  # noqa: E402  (1-thread environment, import paths, keep_awake)

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

import problem  # noqa: E402
from machine import machine_info, machine_tag  # noqa: E402
from mixed_instances import HELDOUT as E14_SET, make_heldout  # noqa: E402
from model_v0_1_1.regime import run_regime  # noqa: E402

RES = os.path.join(E.CODE, "results")
OUT = os.path.join(RES, "e18_d21_check.json")
REPORT = os.path.join(RES, "e18_report.md")
ARMS = {"d19": ("starts", "auto"), "d21": "d21"}
REF, NEW = "d19", "d21"
RUNS = {"short": 5.0, "long": 20.0}
PUBLIC = [f"{t}_{i}" for t in "BCD" for i in (1, 2, 3)]
E12_SET = [f"H{i}" for i in range(1, 9)]
E14 = list(E14_SET)
SEEDS = (0, 1, 2)
SANITY = "A_1"
FLOOR, TIE = 1e-3, 1e-3
DATA = ("public", "synthetic", "all")


def group(name):
    """'public', 'e12' (H1-H8, E16's synthetic instances) or 'e14' (H01-H12, D21's held-out set)."""
    if not name.startswith("H"):
        return "public"
    return "e14" if name in E14_SET else "e12"


def source(name):
    """'public' or 'synthetic' (the --data convention of E12/E17)."""
    return "public" if group(name) == "public" else "synthetic"


def instances(data):
    """Decision instances in run order: cheap held-out first, then public, then E12's H (two N = 4096 ones last)."""
    names = E14 + PUBLIC + E12_SET
    return [n for n in names if data == "all" or source(n) == data]


def load_inst(name):
    t = time.perf_counter()
    if name in E14_SET:
        p = make_heldout(name)
    elif name.startswith("H"):
        p = problem.load(os.path.join(RES, "heldout", name + ".npz"))
    else:
        p = problem.load(os.path.join(E.PKG, "public", name + ".npz"))
    print(f"--- {name}: N={p.N} J={p.J} ({group(name)}; load {time.perf_counter() - t:.0f} s)", flush=True)
    return p


def run_one(p, name, arm, T, seed):
    """One complete solver call. f is exact: problem.objective of the projected x, as the grader computes it."""
    t0 = time.perf_counter()
    b = run_regime(p, T, start_cap=None, after=ARMS[arm], seed=seed)
    el = time.perf_counter() - t0
    f = float(problem.objective(problem.project(b.x, p), p))
    info = b.info
    loc = info.get("local", {})
    t_main = loc.get("t_end", 0.0) - info.get("start", {}).get("t_end", 0.0)
    return {"f": f, "time": el, "T": T, "arm": arm, "seed": seed, "group": group(name), "N": p.N,
            "t_main": t_main, "left_after_main": 0.9 * T - loc.get("t_end", 0.0),
            "plan": info.get("after_plan"),
            "after": [(a["strategy"], a["n_attempts"], a["n_improved"]) for a in info.get("after", [])],
            "error": info.get("error")}


def _load():
    return json.load(open(OUT)) if os.path.exists(OUT) else {"machine": machine_info(), "runs": {}}


def cmd_run(a):
    E.keep_awake()
    print("machine:", machine_tag(), flush=True)
    res = _load()
    mid = machine_info()["id"]
    if res["machine"]["id"] != mid:
        raise SystemExit(f"results file is from machine {res['machine']['id']}, this is {mid}: like with like only")
    arms = list(ARMS)
    for name in [SANITY] + instances(a.data):
        seeds = (0,) if name == SANITY else SEEDS
        if all(f"{name}|{s}|{run}|{arm}" in res["runs"] for s in seeds for run in RUNS for arm in arms):
            continue
        p = load_inst(name)
        for s in seeds:
            for k_run, run in enumerate(RUNS):
                order = arms if (s + k_run) % 2 == 0 else arms[::-1]          # alternate (machine drift)
                for arm in order:
                    key = f"{name}|{s}|{run}|{arm}"
                    if key in res["runs"]:
                        continue
                    r = run_one(p, name, arm, RUNS[run], s)
                    res["runs"][key] = r
                    flag = ("  LATE" if r["time"] > 0.9 * r["T"] + 0.1 else "") + \
                           ("  ERROR " + r["error"] if r["error"] else "")
                    print(f"  {name} s{s} {run:5s} {arm} f={r['f']:.6f} t={r['time']:.2f}s t_main={r['t_main']:.2f}s "
                          f"left={r['left_after_main']:.2f}s plan={r['plan']} after={r['after']}{flag}", flush=True)
                    json.dump(res, open(OUT, "w"), indent=1)


def _gain(fr, fa):
    return (fr - fa) / max(abs(fr), FLOOR)


def cmd_report(a):
    res = json.load(open(OUT))
    R = res["runs"]
    names = instances(a.data)
    full = a.data == "all"
    fmt = lambda d: f"{100 * np.mean(d):+.2f}%" if len(d) else "-"  # noqa: E731
    L = [f"# E18 report (generated by `experiments/e18_d21_check.py report --data {a.data}`)\n",
         f"Machine: `{res['machine']['id']}` ({res['machine']['platform']}). Data: **{a.data}**. Paired gain of d21 "
         f"over d19: g = (f_d19 - f_d21) / max(|f_d19|, {FLOOR:g}); tie: |instance mean| < {100 * TIE:g}%.\n"]
    sane = [f"{k}: f={v['f']:.6f}, t={v['time']:.2f}s" for k, v in R.items() if k.startswith(SANITY + "|")]
    L.append("Sanity (A_1, must stay at -3.650098): " + ("; ".join(sane) or "not run") + "\n")
    passed = {}
    for run, T in RUNS.items():
        per, rows = {}, []
        for n in names:
            for s in SEEDS:
                r0, r1 = R.get(f"{n}|{s}|{run}|{REF}"), R.get(f"{n}|{s}|{run}|{NEW}")
                if r0 and r1:
                    per.setdefault(n, []).append((_gain(r0["f"], r1["f"]), r0, r1))
                    rows += [r0, r1]
        if not per:
            continue
        im = {n: float(np.mean([g for g, _, _ in v])) for n, v in per.items()}
        allg = [g for v in per.values() for g, _, _ in v]
        grp = {k: [g for n, v in per.items() if group(n) == k for g, _, _ in v] for k in ("public", "e12", "e14")}
        better = sum(v >= TIE for v in im.values())
        worse = sum(v <= -TIE for v in im.values())
        tied = len(im) - better - worse
        worst = min(im, key=im.get)
        late = sum(r["time"] > 0.9 * r["T"] + 0.1 for r in rows)
        errs = sum(bool(r["error"]) for r in rows)
        e = late == 0 and errs == 0
        if run == "long":
            ok = {"a": float(np.mean(allg)) >= 0.005,
                  "b": (better + worse) > 0 and better >= 2 / 3 * (better + worse),
                  "c": im[worst] >= -0.01,
                  "d": (bool(grp["public"]) and np.mean(grp["public"]) > 0 and bool(grp["e14"])
                        and np.mean(grp["e14"]) >= -0.001) if full else None,
                  "e": e}
        else:
            ok = {"a'": float(np.mean(allg)) >= -0.001,
                  "c": im[worst] >= -0.01,
                  "d'": (bool(grp["e14"]) and np.mean(grp["e14"]) >= -0.001) if full else None,
                  "e": e}
        passed[run] = all(v is not False for v in ok.values())
        L.append(f"\n## {run} run (T = {T:g} s)\n")
        L.append("| mean g | better/tied/worse | worst instance | public | e12 (H1-H8) | e14 (H01-H12, held out) | "
                 "late / errors | rule |")
        L.append("|---|---|---|---|---|---|---|---|")
        L.append(f"| {100 * np.mean(allg):+.2f}% | {better}/{tied}/{worse} | {worst} {100 * im[worst]:+.2f}% | "
                 f"{fmt(grp['public'])} | {fmt(grp['e12'])} | {fmt(grp['e14'])} | {late} / {errs} | "
                 + " ".join(f"{k}{ {True: '✓', False: '✗', None: ' n/a'}[v]}" for k, v in ok.items()) + " |")
        L.append("\n| instance | group | N | mean g | f d19 (mean) | f d21 (mean) | d21 plan (seeds) | "
                 "left after main (mean) |")
        L.append("|---|---|---|---|---|---|---|---|")
        for n in names:
            if n not in per:
                continue
            v = per[n]
            plans = sorted({"+".join(r1["plan"] or []) for _, _, r1 in v})
            L.append(f"| {n} | {group(n)} | {v[0][1]['N']} | {100 * im[n]:+.2f}% | "
                     f"{np.mean([r0['f'] for _, r0, _ in v]):.6f} | {np.mean([r1['f'] for _, _, r1 in v]):.6f} | "
                     f"{', '.join(plans)} | {np.mean([r1['left_after_main'] for _, _, r1 in v]):.2f} s |")
    L.append("\n## Decision (rule fixed in advance)\n")
    verdict = ("D21 passes in both runs: it stays the v0.1.1 default." if passed.get("short") and passed.get("long")
               else "D21 fails in " + ", ".join(r for r in RUNS if not passed.get(r)) +
               ": solver_v011.py goes back to D19, D21 stays proposed.")
    if not full:
        verdict += f" (Rule (d) was not checked: --data {a.data}. This is not the pre-registered rule.)"
    L.append(f"**{verdict}**")
    out = REPORT if full else REPORT.replace(".md", f"_{a.data}.md")
    open(out, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "report"])
    ap.add_argument("--data", choices=DATA, default="all",
                    help="decision points: public, synthetic (H1-H8 and H01-H12) or all (pre-registered)")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    {"run": cmd_run, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
