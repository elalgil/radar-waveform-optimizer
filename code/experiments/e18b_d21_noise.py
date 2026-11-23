"""E18b: noise-aware re-check of D21 against D19, with a same-code (A/A) control. From code/:

    python experiments/e18b_d21_noise.py run    [--only NAME ...] [--seeds 3 4 5] [--out PATH]   # resumable
    python experiments/e18b_d21_noise.py report [--out PATH]                                     # -> e18b_report.md

Why (work_process.md E18, E18b): E18 failed its rule on points where D21 runs the *same code* as D19. D21 chooses its
plan after the main L-BFGS, from time alone (regime.choose_after), and at small N, at N = 4096 and in most short runs
it chooses D19's own plan. Those points differ only by timing noise: LOBPCG and L-BFGS stop on the clock, so the
start and the basin move, ~6-7% per run. Where D21 ran relax_spec it gained +2.05% (long, 26/2 points), but that
split was not in E18's rule. E18b tests it with a rule fixed before the run, on new seeds and fresh instances.

Setup:
  * Arms, same seed, order rotated over the 3! orders: d19 = run_regime(after=("starts", "auto")); d19b = the same
    call again (A/A control: measures the same-code noise at every point); d21 = run_regime(after="d21").
    T = 5 s and 20 s, fresh complete calls, f exact (problem.objective of the projected x, as the grader).
  * Acting point = (instance, seed, run) where the d21 run's recorded plan is ["relax_spec"]. The plan is fixed
    before the after stage (time left and measured main-solve time), so selecting on it does not select on the
    after stage's result. Only acting points decide; the others are reported (same code).
  * Instances: the 14 where D21 acted in E18 (B_1-3, C_1-3; H1, H2, H3, H6, H7 of E12; H09, H10, H11 of E14), with
    new seeds 3-5 (E18 used 0-2); and 6 fresh instances K1-K6 (make_instance, seeds 300-305, never used before),
    N = 512-3072, where D21 can act on this machine. A_1 is a sanity point (d19 and d21, seed 3).

Decision rule (fixed before the run; work_process E18b). g = (f_d19 - f_d21) / max(|f_d19|, 1e-3) and the A/A gain
a = (f_d19 - f_d19b) / max(|f_d19|, 1e-3) per point; instance means over that instance's acting points; tie
|mean| < 0.1%.
  Validity, first: over all points, |mean a| <= max(0.5%, 2 SE of a) (no order or drift bias beyond chance: with
  ~7% per-run noise and ~120 points the SE alone is ~0.6%); else E18b decides nothing.
  Long run, acting points only:
    (a) mean g >= +0.5% and mean g >= 2 standard errors (sd(g) / sqrt(n));
    (b) better on >= 2/3 of the non-tied instances;
    (c) worst instance mean g >= min(-1%, worst instance mean a over the same acting points);
    (d) fresh K1-K6: >= 3 acting points and their mean g > 0;
    (e) no return after 0.9 T + 0.1 s, no errors in any arm, A_1 at -3.650098.
  Short run: with >= 6 acting points, (a') mean g >= -0.1% and (c); otherwise only (e).
  Adoption: long passes (a)-(e) and short passes its tests -> D21 becomes the v0.1.1 default. Otherwise D19 stays.
Change during the run (2026-11-23, team, to save time): stopped after H7 (H09-H11 not run) and only K2, K3 of the
fresh set run (chosen by size: K2 N = 1024 acts in both runs, K3 N = 1536 unseen size, D-like). Rule unchanged.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e11_escape as E  # noqa: E402  (1-thread environment, import paths, keep_awake)

import argparse  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

import problem  # noqa: E402
from machine import machine_info, machine_tag  # noqa: E402
from mixed_instances import HELDOUT as E14_SET, make_heldout, make_instance  # noqa: E402
from model_v0_1_1.regime import run_regime  # noqa: E402

RES = os.path.join(E.CODE, "results")
OUT = os.path.join(RES, "e18b_d21_noise.json")
ARMS = {"d19": ("starts", "auto"), "d19b": ("starts", "auto"), "d21": "d21"}
ORDERS = list(itertools.permutations(ARMS))          # 6 orders, rotated over (seed, run)
RUNS = {"short": 5.0, "long": 20.0}
SEEN = ["B_1", "B_2", "B_3", "C_1", "C_2", "C_3", "H1", "H2", "H3", "H6", "H7", "H09", "H10", "H11"]
# Fresh instances, never used before E18b. Sizes where D21 can act on WIN-I5-120U (E18: N = 512-3072).
K_SET = {
    "K1": dict(N=512, src="B_2", seed=300),
    "K2": dict(N=1024, src="C_1", wanted="weak", wanted_src="C_3", seed=301),
    "K3": dict(N=1536, src="D_1", seed=302),
    "K4": dict(N=2048, src="B_3", wanted="weak", wanted_src="C_2", seed=303),
    "K5": dict(N=2048, src="D_2", seed=304),
    "K6": dict(N=3072, src="C_2", wanted="weak", wanted_src="C_1", seed=305),
}
SEEDS = (3, 4, 5)
SANITY = "A_1"
FLOOR, TIE = 1e-3, 1e-3
A1_OPT = -3.650098


def group(name):
    if name in K_SET:
        return "fresh"
    if name in E14_SET:
        return "e14"
    return "e12" if name.startswith("H") else "public"


def load_inst(name):
    t = time.perf_counter()
    if name in K_SET:
        p = make_instance(name=name, **K_SET[name])
    elif name in E14_SET:
        p = make_heldout(name)
    elif name.startswith("H"):
        p = problem.load(os.path.join(RES, "heldout", name + ".npz"))
    else:
        p = problem.load(os.path.join(E.PKG, "public", name + ".npz"))
    print(f"--- {name}: N={p.N} J={p.J} ({group(name)}; load {time.perf_counter() - t:.0f} s)", flush=True)
    return p


def run_one(p, name, arm, T, seed):
    """One complete solver call; f exact, as the grader computes it."""
    t0 = time.perf_counter()
    b = run_regime(p, T, start_cap=None, after=ARMS[arm], seed=seed)
    el = time.perf_counter() - t0
    f = float(problem.objective(problem.project(b.x, p), p))
    info = b.info
    loc = info.get("local", {})
    return {"f": f, "time": el, "T": T, "arm": arm, "seed": seed, "group": group(name), "N": p.N,
            "t_main": loc.get("t_end", 0.0) - info.get("start", {}).get("t_end", 0.0),
            "left_after_main": 0.9 * T - loc.get("t_end", 0.0), "plan": info.get("after_plan"),
            "after": [(a["strategy"], a["n_attempts"], a["n_improved"]) for a in info.get("after", [])],
            "error": info.get("error")}


def cmd_run(a):
    E.keep_awake()
    print("machine:", machine_tag(), flush=True)
    res = json.load(open(a.out)) if os.path.exists(a.out) else {"machine": machine_info(), "runs": {}}
    if res["machine"]["id"] != machine_info()["id"]:
        raise SystemExit(f"results file is from machine {res['machine']['id']}, this is {machine_info()['id']}")
    names = a.only or ([SANITY] + SEEN + list(K_SET))
    k = 0
    for name in names:
        seeds = (a.seeds[0],) if name == SANITY else a.seeds
        arms = ("d19", "d21") if name == SANITY else tuple(ARMS)
        if all(f"{name}|{s}|{r}|{m}" in res["runs"] for s in seeds for r in RUNS for m in arms):
            continue
        p = load_inst(name)
        for s in seeds:
            for run in RUNS:
                order = [m for m in ORDERS[k % len(ORDERS)] if m in arms]
                k += 1
                for arm in order:
                    key = f"{name}|{s}|{run}|{arm}"
                    if key in res["runs"]:
                        continue
                    r = run_one(p, name, arm, RUNS[run], s)
                    res["runs"][key] = r
                    flag = ("  LATE" if r["time"] > 0.9 * r["T"] + 0.1 else "") + \
                           ("  ERROR " + r["error"] if r["error"] else "")
                    print(f"  {name} s{s} {run:5s} {arm:4s} f={r['f']:.6f} t={r['time']:.2f}s "
                          f"left={r['left_after_main']:.2f}s plan={r['plan']}{flag}", flush=True)
                    json.dump(res, open(a.out, "w"), indent=1)


def _gain(fr, fa):
    return (fr - fa) / max(abs(fr), FLOOR)


def _pct(x):
    return f"{100 * x:+.2f}%"


def cmd_report(a):
    res = json.load(open(a.out))
    R = res["runs"]
    L = [f"# E18b report (generated by `experiments/e18b_d21_noise.py report`)\n",
         f"Machine: `{res['machine']['id']}` ({res['machine']['platform']}). g = (f_d19 - f_d21) / max(|f_d19|, "
         f"{FLOOR:g}) (D21's gain), a = (f_d19 - f_d19b) / max(|f_d19|, {FLOOR:g}) (A/A: same code twice). "
         f"Acting point: the d21 run's plan is relax_spec. Tie: |instance mean| < {100 * TIE:g}%.\n"]
    sane = {k: v for k, v in R.items() if k.startswith(SANITY + "|")}
    sane_ok = all(abs(v["f"] - A1_OPT) < 1e-5 for v in sane.values())
    L.append("Sanity (A_1 at -3.650098): " + ("; ".join(f"{k}: {v['f']:.6f}" for k, v in sane.items()) or "not run")
             + ("" if sane_ok else "  **FAILED**") + "\n")
    pts = {}
    for k, v in R.items():
        n, s, run, arm = k.split("|")
        if n != SANITY:
            pts.setdefault((n, s, run), {})[arm] = v
    full = {k: v for k, v in pts.items() if len(v) == len(ARMS)}
    rows_all = [r for v in full.values() for r in v.values()] + list(sane.values())
    late = sum(r["time"] > 0.9 * r["T"] + 0.1 for r in rows_all)
    errs = sum(bool(r["error"]) for r in rows_all)
    e_ok = late == 0 and errs == 0 and sane_ok and bool(sane)
    aa_all = [_gain(v["d19"]["f"], v["d19b"]["f"]) for v in full.values()]
    se_aa = float(np.std(aa_all, ddof=1) / np.sqrt(len(aa_all))) if len(aa_all) > 1 else 0.0
    valid = bool(aa_all) and abs(float(np.mean(aa_all))) <= max(0.005, 2 * se_aa)
    L.append(f"Validity: mean A/A gain over all {len(aa_all)} points = {_pct(np.mean(aa_all)) if aa_all else '-'} "
             f"(sd {100 * np.std(aa_all):.2f}%, bound max(0.5%, 2 SE) = {_pct(max(0.005, 2 * se_aa))}) -> "
             f"{'valid' if valid else '**INVALID: E18b decides nothing**'}. "
             f"Late: {late}, errors: {errs}.\n")
    passed = {}
    for run, T in RUNS.items():
        P = {k: v for k, v in full.items() if k[2] == run}
        act = {k: v for k, v in P.items() if (v["d21"]["plan"] or []) == ["relax_spec"]}
        same = {k: v for k, v in P.items() if k not in act}
        g = [_gain(v["d19"]["f"], v["d21"]["f"]) for v in act.values()]
        aa = [_gain(v["d19"]["f"], v["d19b"]["f"]) for v in act.values()]
        L.append(f"\n## {run} run (T = {T:g} s): {len(act)} acting points of {len(P)}\n")
        L.append("| points | n | mean g (D21) | sd | mean a (A/A) | sd a |\n|---|---|---|---|---|---|")
        for lab, D in (("acting (D21 ran relax_spec)", act), ("same code (D21 plan = D19's)", same)):
            gg = [_gain(v["d19"]["f"], v["d21"]["f"]) for v in D.values()]
            ga = [_gain(v["d19"]["f"], v["d19b"]["f"]) for v in D.values()]
            if gg:
                L.append(f"| {lab} | {len(gg)} | {_pct(np.mean(gg))} | {100 * np.std(gg):.2f}% | {_pct(np.mean(ga))} | "
                         f"{100 * np.std(ga):.2f}% |")
        ok = {}
        if g:
            ig, ia = {}, {}
            for (n, s, _), v in act.items():
                ig.setdefault(n, []).append(_gain(v["d19"]["f"], v["d21"]["f"]))
                ia.setdefault(n, []).append(_gain(v["d19"]["f"], v["d19b"]["f"]))
            im = {n: float(np.mean(x)) for n, x in ig.items()}
            iam = {n: float(np.mean(x)) for n, x in ia.items()}
            better = sum(x >= TIE for x in im.values())
            worse = sum(x <= -TIE for x in im.values())
            worst = min(im, key=im.get)
            bound = min(-0.01, min(iam.values()))
            se = float(np.std(g, ddof=1) / np.sqrt(len(g))) if len(g) > 1 else float("inf")
            fresh = [x for (n, _, _), v in act.items() if group(n) == "fresh"
                     for x in [_gain(v["d19"]["f"], v["d21"]["f"])]]
            if run == "long":
                ok = {"a": float(np.mean(g)) >= 0.005 and float(np.mean(g)) >= 2 * se,
                      "b": (better + worse) > 0 and better >= 2 / 3 * (better + worse),
                      "c": im[worst] >= bound,
                      "d": len(fresh) >= 3 and float(np.mean(fresh)) > 0,
                      "e": e_ok}
            elif len(g) >= 6:
                ok = {"a'": float(np.mean(g)) >= -0.001, "c": im[worst] >= bound, "e": e_ok}
            else:
                ok = {"e": e_ok}
            L.append(f"\nActing points: mean g {_pct(np.mean(g))}, 2 SE {_pct(2 * se)}; instances better/tied/worse "
                     f"{better}/{len(im) - better - worse}/{worse}; worst {worst} {_pct(im[worst])} vs bound "
                     f"{_pct(bound)} (min(-1%, worst A/A instance)); fresh acting points {len(fresh)}, mean "
                     f"{_pct(np.mean(fresh)) if fresh else '-'}.\n")
            L.append("| instance | group | N | acting seeds | mean g (D21) | mean a (A/A) |\n|---|---|---|---|---|---|")
            for n in sorted(im, key=lambda n: (group(n), n)):
                L.append(f"| {n} | {group(n)} | {next(v['d21']['N'] for (m, _, _), v in act.items() if m == n)} | "
                         f"{len(ig[n])} | {_pct(im[n])} | {_pct(iam[n])} |")
        else:
            ok = {"a": False} if run == "long" else {"e": e_ok}
            L.append("\nNo acting points.\n")
        passed[run] = valid and all(ok.values())
        L.append("\nRule: " + " ".join(f"{k} {'✓' if v else '✗'}" for k, v in ok.items()) + "\n")
    L.append("\n## Decision (rule fixed in advance)\n")
    if not valid:
        verdict = "E18b is invalid (A/A bias beyond max(0.5%, 2 SE)): it decides nothing."
    elif passed.get("long") and passed.get("short"):
        verdict = "D21 passes: it becomes the v0.1.1 default (new decision entry; solver_v011.py -> after=\"d21\")."
    else:
        verdict = "D21 fails in " + ", ".join(r for r in RUNS if not passed.get(r)) + ": D19 stays the default."
    L.append(f"**{verdict}**")
    out = os.path.join(RES, "e18b_report.md") if a.out == OUT else a.out.replace(".json", "_report.md")
    open(out, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "report"])
    ap.add_argument("--only", nargs="*", help="instance names (smoke tests)")
    ap.add_argument("--seeds", nargs="*", type=int, default=list(SEEDS))
    ap.add_argument("--out", default=OUT, help="results JSON (use another path for smoke tests)")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    {"run": cmd_run, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
