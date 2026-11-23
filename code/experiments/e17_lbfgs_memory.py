"""E17: L-BFGS memory sweep on the v0.1.1 default (Track A1; docs/research_status_review_21_11_2026.md, Direction 3a).
From code/:

    python experiments/e17_lbfgs_memory.py smoke                 # plumbing + timing only, B_1 short, not a result
    python experiments/e17_lbfgs_memory.py run   [--data ...]    # all arms x points x both runs (resumable)
    python experiments/e17_lbfgs_memory.py report [--data ...]   # applies the rule -> results/e17_report*.md

Question: does a larger L-BFGS memory m (scipy's maxcor) make the default solver D19 better? scipy's default
m = 10 was never tuned (D14). The problem is badly conditioned (curvature ~0.01 to ~14, D3), and the memory is
L-BFGS's only model of that curvature. One iteration costs one matvec, O(N^2), while the memory adds O(m N) vector
work, so a larger m is nearly free per iteration and may need fewer iterations. Whether that holds inside scipy's
L-BFGS-B (whose compact representation also does O(m^2) work per iteration) is measured too: seconds per function
evaluation per arm.

Setup:
  * Arms: m = 10 (reference, the current default), 20, 40, 80. Set through local_lbfgs.DEFAULT_MEMORY, which every
    L-BFGS run of the solver reads (main descent, "starts", perturbation, SDR multistart).
  * Every arm is a fresh, complete solver call `model_v0_1_1.regime.run_regime(param, T, start_cap=None, seed)`,
    the grading path of solver_v011.py, for T = 5 s and 20 s. Paired by (instance, seed, T): the same seed gives the
    same spectral start, so arms differ by the memory (and by timing noise).
  * Points: public B_1-3, C_1-3, D_1-3 (`source` public) and synthetic H1-H8 (results/heldout, make_heldout.py;
    `source` synthetic), seeds 0-2. 17 instances x 3 seeds x 2 runs x 4 arms = 408 runs. A_1 is a sanity point
    (m = 10 and 80, both runs: must stay at its certified optimum), not a decision point.
  * Machine: recorded in the JSON (code/machine.py). One process, one thread, kept awake, nothing else running.
    Arm order rotated per point (machine drift).

Decision rule (fixed before the run; work_process E17). For each run length T and each arm m != 10, with the
paired gain g = (f_10 - f_m) / max(|f_10|, 1e-3) (the floor stops instances with f near 0, like H5 and H8, from
dominating; E12 caveat) and per-instance means over the seeds:
  (a) mean g over all points >= +0.5%;
  (b) better on >= 2/3 of the non-tied instances, an instance being tied when |its mean g| < 0.1% (E12: ties at
      instances nobody can improve must not count as losses);
  (c) worst per-instance mean g >= -1%;
  (d) public-only mean > 0 and synthetic-only mean > 0 (n/a, and said so, when --data excludes one);
  (e) no run returned after T (a late return scores 0), and none after 0.9 T + 0.1 s.
Adoption: an m that qualifies in **both** run lengths (one setting for both, as D15); among several, the highest
mean g averaged over the two runs, except that a smaller m within 0.3% of it wins (cheaper, fewer surprises).
If no m qualifies in both runs, m = 10 stays; a qualifier in one run only is reported, not adopted.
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
from model_v0_1_1 import local_lbfgs  # noqa: E402
from model_v0_1_1.regime import run_regime  # noqa: E402

RES = os.path.join(E.CODE, "results")
HELDOUT = os.path.join(RES, "heldout")
OUT = os.path.join(RES, "e17_lbfgs_memory.json")
REPORT = os.path.join(RES, "e17_report.md")
ARMS = [10, 20, 40, 80]
REF = 10
RUNS = {"short": 5.0, "long": 20.0}
PUBLIC = [f"{t}_{i}" for t in "BCD" for i in (1, 2, 3)]
HELD = [f"H{i}" for i in range(1, 9)]
SEEDS = (0, 1, 2)
SANITY = ("A_1", (10, 80))
FLOOR, TIE = 1e-3, 1e-3
DATA = ("public", "synthetic", "all")


def source(name):
    """'synthetic' for our generated instances (H*), 'public' for the course's (same convention as E12)."""
    return "synthetic" if name.startswith("H") else "public"


def instances(data):
    """Decision instances for the data flag, in run order (cheap N = 2048 first, so a stopped run has B/C done)."""
    names = PUBLIC + HELD
    return [n for n in names if data == "all" or source(n) == data]


def load_inst(name):
    path = os.path.join(HELDOUT, name + ".npz") if name.startswith("H") else os.path.join(E.PKG, "public", name + ".npz")
    t = time.perf_counter()
    p = problem.load(path)
    print(f"--- {name}: N={p.N} J={p.J} (load {time.perf_counter() - t:.0f} s)", flush=True)
    return p


def run_one(p, name, m, T, seed):
    """One complete solver call with memory m. f is exact: problem.objective of the projected x, as the grader."""
    local_lbfgs.DEFAULT_MEMORY = m
    try:
        t0 = time.perf_counter()
        b = run_regime(p, T, start_cap=None, after=("starts", "auto"), seed=seed)   # D19, as run (D21 came later)
        el = time.perf_counter() - t0
    finally:
        local_lbfgs.DEFAULT_MEMORY = REF
    f = float(problem.objective(problem.project(b.x, p), p))
    info = b.info
    loc = info.get("local", {})
    t_local = loc.get("t_end", 0.0) - info.get("start", {}).get("t_end", 0.0)
    return {"f": f, "time": el, "T": T, "m": m, "seed": seed, "source": source(name),
            "evals": loc.get("evals"), "evals128": loc.get("evals128"), "memory_used": loc.get("memory"),
            "t_local": t_local, "s_per_eval": t_local / loc["evals"] if loc.get("evals") else None,
            "t_stall64": loc.get("t_stall64"), "after": [(a["strategy"], a["n_attempts"]) for a in info.get("after", [])],
            "error": info.get("error")}


def _load():
    return json.load(open(OUT)) if os.path.exists(OUT) else {"machine": machine_info(), "runs": {}}


def cmd_smoke(a):
    """Plumbing only: the memory reaches run_lbfgs, the call returns in time, f is exact. B_1 short, m = 10 and 80."""
    E.keep_awake()
    print("machine:", machine_tag(), flush=True)
    p = load_inst("B_1")
    ok = True
    for m in (10, 80):
        r = run_one(p, "B_1", m, 5.0, 0)
        bad = r["memory_used"] != m or r["time"] > 4.6 or r["error"]
        ok &= not bad
        print(f"  m={m}: f={r['f']:.6f} t={r['time']:.2f}s memory_used={r['memory_used']} evals={r['evals']} "
              f"s/eval={r['s_per_eval'] * 1e3 if r['s_per_eval'] else float('nan'):.2f} ms after={r['after']}"
              + ("  FAIL" if bad else ""), flush=True)
    print("SMOKE", "PASSED" if ok else "FAILED")


def cmd_run(a):
    E.keep_awake()
    print("machine:", machine_tag(), flush=True)
    res = _load()
    mid = machine_info()["id"]
    if res["machine"]["id"] != mid:
        raise SystemExit(f"results file is from machine {res['machine']['id']}, this is {mid}: like with like only")
    todo_names = [SANITY[0]] + instances(a.data)
    for name in todo_names:
        arms = SANITY[1] if name == SANITY[0] else ARMS
        seeds = (0,) if name == SANITY[0] else SEEDS
        keys = [(s, run, m) for s in seeds for run in RUNS for m in arms
                if f"{name}|{s}|{run}|{m}" not in res["runs"]]
        if not keys:
            continue
        p = load_inst(name)
        for s in seeds:
            for k_run, run in enumerate(RUNS):
                k = (s + k_run) % len(arms)
                for m in list(arms[k:]) + list(arms[:k]):                 # rotate the order (machine drift)
                    key = f"{name}|{s}|{run}|{m}"
                    if key in res["runs"]:
                        continue
                    r = run_one(p, name, m, RUNS[run], s)
                    res["runs"][key] = r
                    flag = ("  LATE" if r["time"] > 0.9 * r["T"] + 0.1 else "") + \
                           ("  ERROR " + r["error"] if r["error"] else "")
                    print(f"  {name} s{s} {run:5s} m={m:2d} f={r['f']:.6f} t={r['time']:.2f}s evals={r['evals']} "
                          f"s/eval={1e3 * (r['s_per_eval'] or float('nan')):.2f}ms after={r['after']}{flag}",
                          flush=True)
                    json.dump(res, open(OUT, "w"), indent=1)


def _gain(fr, fa):
    return (fr - fa) / max(abs(fr), FLOOR)


def cmd_report(a):
    res = json.load(open(OUT))
    R = res["runs"]
    names = instances(a.data)
    check_d = a.data == "all"
    L = [f"# E17 report (generated by `experiments/e17_lbfgs_memory.py report --data {a.data}`)\n",
         f"Machine: `{res['machine']['id']}` ({res['machine']['platform']}). Data: **{a.data}**. Paired gain over "
         f"m = 10: g = (f_10 - f_m) / max(|f_10|, {FLOOR:g}); tie: |instance mean| < {100 * TIE:g}%.\n"]
    sane = [f"{k}: f={v['f']:.6f}, t={v['time']:.2f}s" for k, v in R.items() if k.startswith(SANITY[0] + "|")]
    L.append("Sanity (A_1, must stay at its certified optimum -3.650098): " + ("; ".join(sane) or "not run") + "\n")
    qual, means = {}, {}
    for run, T in RUNS.items():
        L.append(f"\n## {run} run (T = {T:g} s)\n")
        L.append("| m | mean g | instances better/tied/worse | worst instance | public mean | synthetic mean | "
                 "late (> T / > 0.9T+0.1) | s per eval (median) | rule (a,b,c,d,e) |")
        L.append("|---|---|---|---|---|---|---|---|---|")
        per = {m: {} for m in ARMS}
        for n in names:
            for s in SEEDS:
                ref = R.get(f"{n}|{s}|{run}|{REF}")
                if ref is None:
                    continue
                for m in ARMS:
                    r = R.get(f"{n}|{s}|{run}|{m}")
                    if r is not None:
                        per[m].setdefault(n, []).append((_gain(ref["f"], r["f"]), r))
        for m in ARMS:
            rows = [r for v in per[m].values() for _, r in v]
            if not rows:
                continue
            late_hard = sum(r["time"] > r["T"] for r in rows)
            late_soft = sum(r["time"] > 0.9 * r["T"] + 0.1 for r in rows)
            spe = np.median([r["s_per_eval"] for r in rows if r["s_per_eval"]]) * 1e3
            if m == REF:
                L.append(f"| {m} | (reference) | | | | | {late_hard} / {late_soft} | {spe:.2f} ms | |")
                continue
            g = [x for v in per[m].values() for x, _ in v]
            im = {n: float(np.mean([x for x, _ in v])) for n, v in per[m].items()}
            better = sum(v >= TIE for v in im.values())
            worse = sum(v <= -TIE for v in im.values())
            tied = len(im) - better - worse
            worst = min(im, key=im.get)
            pub = [x for n, v in per[m].items() if source(n) == "public" for x, _ in v]
            syn = [x for n, v in per[m].items() if source(n) == "synthetic" for x, _ in v]
            ok = (float(np.mean(g)) >= 0.005,
                  (better + worse) > 0 and better >= 2 / 3 * (better + worse),
                  im[worst] >= -0.01,
                  (bool(pub) and bool(syn) and np.mean(pub) > 0 and np.mean(syn) > 0) if check_d else None,
                  late_hard == 0 and late_soft == 0)
            qual.setdefault(m, {})[run] = all(x is not False for x in ok)
            means.setdefault(m, {})[run] = float(np.mean(g))
            fmt = lambda d: f"{100 * np.mean(d):+.2f}%" if d else "-"  # noqa: E731
            L.append(f"| {m} | {100 * np.mean(g):+.2f}% | {better}/{tied}/{worse} | {worst} {100 * im[worst]:+.2f}% | "
                     f"{fmt(pub)} | {fmt(syn)} | {late_hard} / {late_soft} | {spe:.2f} ms | "
                     + " ".join({True: "✓", False: "✗", None: "n/a"}[x] for x in ok) + " |")
        L.append("\nPer instance, mean g over seeds:\n")
        L.append("| instance | source | " + " | ".join(f"m={m}" for m in ARMS if m != REF) + " |")
        L.append("|---|---|" + "---|" * (len(ARMS) - 1))
        for n in names:
            cells = [f"{100 * np.mean([x for x, _ in per[m][n]]):+.2f}%" if per[m].get(n) else "-"
                     for m in ARMS if m != REF]
            L.append(f"| {n} | {source(n)} | " + " | ".join(cells) + " |")
    L.append("\n## Decision (rule fixed in advance)\n")
    both = [m for m, q in qual.items() if q.get("short") and q.get("long")]
    for m, q in qual.items():
        L.append(f"* m = {m}: qualifies in " + (", ".join(r for r in RUNS if q.get(r)) or "no run"))
    if not both:
        verdict = "No m qualifies in both runs: m = 10 stays."
    else:
        avg = {m: np.mean([means[m]["short"], means[m]["long"]]) for m in both}
        best = max(avg, key=avg.get)
        cheaper = [m for m in both if m < best and avg[m] >= avg[best] - 0.003]
        pick = min(cheaper) if cheaper else best
        verdict = f"Adopt m = {pick} (mean of the two runs {100 * avg[pick]:+.2f}%)."
    if not check_d:
        verdict += f" (Rule (d) was not checked: --data {a.data}. This is not the pre-registered rule.)"
    L.append(f"\n**{verdict}**")
    out = REPORT if a.data == "all" else REPORT.replace(".md", f"_{a.data}.md")
    open(out, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["smoke", "run", "report"])
    ap.add_argument("--data", choices=DATA, default="all",
                    help="decision points: public (course instances), synthetic (our H1-H8) or all (pre-registered)")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    {"smoke": cmd_smoke, "run": cmd_run, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
