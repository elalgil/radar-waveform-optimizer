"""E20: two upgrades of relax_spec (E16 / D21) - phase-sweep rounding and a polish-fit cap - vs relax_spec itself.
From code/, with RADAR_MACHINE set (one process per command, nothing else running, laptop kept awake):

    python experiments/e20_relax_upgrades.py freeze [--data ...]   # stuck points (resumable): the 12 fresh ones, and
                                                                  # the 51 seen ones only if not frozen on this machine
    python experiments/e20_relax_upgrades.py duel   [--data ...]   # 5 arms x R = 2/3/6 s x 63 points (resumable)
    python experiments/e20_relax_upgrades.py report [--data ...]   # applies the rule -> results/e20_report*.md
    (add --smoke to any of the three: B_1 seed 0 only, R = 3 s, separate files; a correctness check, not a result)

Question (work_process.md §3 E20, plan and rule fixed before the code). Two cheap upgrades of relax_spec, each aimed
at a measured weakness:
  * sweep (review Direction 4.1): round with a deterministic grid of 32 rank-2 directions g(alpha, phi) =
    [cos alpha, e^{i phi} sin alpha], alpha in {pi/16, 3pi/16, 5pi/16, 7pi/16}, phi in {k pi/4}, scored with one
    N x 32 block product, then a diversity filter (escape.round_candidates(rounding="sweep")). Why: with
    per_relax = 1 only the best rounding is polished, so the rounding goes straight into f.
    Implementation note: the gauss path of relax_spec already scores a 65-direction grid that contains these 32,
    plus 64 Gaussian draws. So at equal Y the sweep never has a better rounded f; it is cheaper (32 instead of ~130
    scored columns, ~0.3 s per round at N = 4096) and adds the diversity filter. E20 measures whether that pays.
  * fit (D's weakness in E16): the relaxed solve gets min(max_evals products, time left - t_hat) with t_hat the
    measured time of the last polish in this run (round 0: half the time left), so a polish fits after it
    (after._relax(fit_polish=True); its docstring says what happens when no polish fits).

Design (E16's protocol, so the numbers are comparable):
  * Paired, from frozen 20 s stuck points (the E11/E12 main stage: spectral 0.35 + L-BFGS c64 -> c128 -> stop); the
    after stage alone; every arm gets a fresh clock of exactly R = 2, 3, 6 s.
  * Arms: relax_spec (reference, D21's settings = model_v0_1_1 regime.RELAX_SPEC: rank 2, rho 0.9, max_evals 200,
    per_relax 1), sweep, fit, sweep+fit (the same plus the option(s)), and starts (context only, not decided).
    All arms of one (point, R) share one rng seed (common random numbers), so a difference comes from the
    mechanism, not from a different draw. The arm order is rotated per (seed, R) (machine drift).
  * Points (63):
      public  B/C/D 1-3, seeds 1-3 (E16's points; seen)
      e12     H1-H8 (results/heldout, make_heldout.py), seeds 0-2 (E16's points; seen)
      fresh   seeds 0-2 of: E14's H10 (N = 1024) and H11 (N = 2048) from mixed_instances.HELDOUT, and two new
              N = 4096 instances built here with mixed_instances.make_instance (seeds >= 200, never used before):
              G1 D-like (sources resampled from D_1, J = 0), G2 C + D (sources from D_3, 16 weak C-like wanted
              signals from C_2). The 12 fresh points are the held-out set of rule (d).
  * Stuck points of this machine only. The seen points' stall files (results/e11_stalls, results/e12_stalls) carry
    no machine field (written before the machine rule). They were frozen by E11 and E12 on WIN-I5-120U
    (work_process E11/E12; the folders are .gitignored, so never moved between machines). E16 ran on M4 from M4's
    own freezes: its f* differ from the laptop files (e.g. D_1 seed 3: 0.011459 on M4, 0.011531 here). So:
    on LEGACY_MACHINE the seen points are read from those files; on any other machine they are re-frozen here into
    results/e20_stalls (with the machine id), like the fresh points. Every e20 stall file stores its machine id,
    and loading one from another machine is refused.
  * The results JSON stores machine_info(); a duel on another machine than the JSON's is refused (like with like).
  * About 63 points x 3 budgets x 5 arms = 945 runs: ~60 min of runs + instance loading, ~70 min in all.

Decision rule (fixed before the experiment; work_process E20). Per R, each arm against relax_spec:
  g = (f_ref - f_arm) / max(|f_ref|, 1e-3) per point; per-instance mean over the seeds; an instance is tied when
  |its mean| < 0.1%, better when >= +0.1%, worse when <= -0.1%.
    (a) mean g over all points >= +0.5%;
    (b) better on >= 2/3 of the non-tied instances (fails if every instance is tied);
    (c) worst instance mean >= -1%;
    (d) mean g over the 12 fresh points > 0;
    (e) no run of the arm returned after R + 0.1 s, and no errors.
  An arm qualifies if it passes (a)-(e) at R = 3 s and at R = 6 s.
  Pick among the qualifiers: the highest mean g over R = 3 and 6 s, except that a single change (sweep or fit)
  within 0.3% of sweep+fit wins (fewer moving parts). No qualifier: relax_spec stays (D21).
  Reported, not decided: R = 2 s, the N = 4096 points alone (fit's target), and starts vs relax_spec.
  If an arm qualifies, it is ported to model_v0_1_1 (regime.RELAX_SPEC) and confirmed by a full-solver re-check
  like E18 (E21) before any default changes.
--data public|synthetic|all (default all = the pre-registered design) restricts the points, as in E12/E18. A
subset report goes to results/e20_report_<data>.md; with --data public rule (d) cannot be checked (no fresh point
is public): it is marked n/a and the verdict says it is not the pre-registered rule.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e11_escape as E  # noqa: E402  (1-thread environment, import paths, main_stage, load_stall, keep_awake)
import e12_relax as E12  # noqa: E402  (H1-H8 loading, legacy stall files)

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

import problem  # noqa: E402
from core import Clock  # noqa: E402
from machine import machine_info, machine_tag  # noqa: E402
from mixed_instances import HELDOUT as E14_SET, make_heldout, make_instance  # noqa: E402
from model_v0_2.after import run_after  # noqa: E402
from model_v0_2.utils import as_c64  # noqa: E402

RES = os.path.join(E.CODE, "results")
STALLS20 = os.path.join(RES, "e20_stalls")
OUT = os.path.join(RES, "e20_relax_upgrades.json")
REPORT = os.path.join(RES, "e20_report.md")
SMOKE_OUT = os.path.join(RES, "e20_smoke.json")
SMOKE_REPORT = os.path.join(RES, "e20_smoke_report.md")
LEGACY_MACHINE = "WIN-I5-120U"           # where results/e11_stalls and results/e12_stalls were frozen (E11, E12)

BUDGETS = [2.0, 3.0, 6.0]
DECIDE = [3.0, 6.0]
REF_KW = {"rank": 2, "double": False, "rho": 0.9, "max_evals": 200, "per_relax": 1}     # D21 (regime.RELAX_SPEC)
ARMS = {
    "relax_spec": ("relax_spec", REF_KW),
    "sweep": ("relax_spec", {**REF_KW, "rounding": "sweep"}),
    "fit": ("relax_spec", {**REF_KW, "fit_polish": True}),
    "sweep+fit": ("relax_spec", {**REF_KW, "rounding": "sweep", "fit_polish": True}),
    "starts": ("starts", None),
}
REF = "relax_spec"
NEW = ["sweep", "fit", "sweep+fit"]
SINGLE = ["sweep", "fit"]
CONTEXT = "starts"

PUBLIC = [f"{t}_{i}" for t in "BCD" for i in (1, 2, 3)]
E12_SET = [f"H{i}" for i in range(1, 9)]
G_SET = {"G1": dict(N=4096, src="D_1", seed=200),                                     # D-like, new draw
         "G2": dict(N=4096, src="D_3", wanted="weak", wanted_src="C_2", seed=201)}    # C + D, new draw
FRESH = ["H10", "H11", "G1", "G2"]
SMOKE_POINT, SMOKE_R = ("B_1", 0), 3.0
FLOOR, TIE = 1e-3, 1e-3
DATA = ("public", "synthetic", "all")


def group(name):
    """'public' (course instances), 'e12' (H1-H8, E16's synthetic set) or 'fresh' (rule (d)'s held-out set)."""
    if name in FRESH:
        return "fresh"
    return "e12" if name in E12_SET else "public"


def source(name):
    """'public' or 'synthetic' (the --data convention of E12/E18)."""
    return "public" if group(name) == "public" else "synthetic"


def points(data, smoke=False):
    """The decision points (instance, seed) in run order: fresh first (they need a freeze), then public, then e12."""
    if smoke:
        return [SMOKE_POINT]
    pts = ([(n, s) for n in FRESH for s in (0, 1, 2)] + [(n, s) for n in PUBLIC for s in (1, 2, 3)]
           + [(n, s) for n in E12_SET for s in (0, 1, 2)])
    return [(n, s) for n, s in pts if data == "all" or source(n) == data]


def budgets(smoke):
    return [SMOKE_R] if smoke else BUDGETS


def load_inst(name):
    """A problem.Instance: fresh ones are generated (H10/H11 from mixed_instances.HELDOUT, G1/G2 from G_SET),
    the others loaded from disk (E12's loader: radar_package/public or results/heldout)."""
    if name not in FRESH:
        return E12.load_inst(name)
    t = time.perf_counter()
    p = make_heldout(name) if name in E14_SET else make_instance(name=name, **G_SET[name])
    print(f"--- {name}: N={p.N} J={p.J} (fresh; built in {time.perf_counter() - t:.0f} s)", flush=True)
    return p


def stall_path(name, seed, smoke=False):
    """Where this machine's stuck point lives. Seen points on LEGACY_MACHINE: E11/E12's files (frozen there).
    Everything else (fresh points, seen points on another machine, the smoke point): results/e20_stalls."""
    mid = machine_info()["id"]
    if smoke:
        return os.path.join(STALLS20, "smoke", f"{name}_long_s{seed}.npz")
    if name not in FRESH and mid == LEGACY_MACHINE:
        legacy = E12.stall_file(name, seed)
        if os.path.exists(legacy):
            return legacy
    return os.path.join(STALLS20, f"{name}_long_s{seed}.npz")


def load_point(name, seed, smoke=False):
    """The frozen stuck point (x*, f*, idle R, candidates, used label). An e20 stall file from another machine is
    refused: the after stage would start from another machine's x* (like with like, AGENTS.md)."""
    path = stall_path(name, seed, smoke)
    z = np.load(path, allow_pickle=False)
    if "machine" in z.files and str(z["machine"]) != machine_info()["id"]:
        raise SystemExit(f"{path} was frozen on {z['machine']}, this is {machine_info()['id']}: re-freeze it here")
    st = E.load_stall(path)
    st["path"] = os.path.relpath(path, E.CODE)
    return st


def run_arm(p, st, arm, R, seed, name):
    """One arm from one frozen point with exactly R seconds. f is exact (problem.objective after projection)."""
    strat, kw = ARMS[arm]
    clock = Clock(R, frac=1.0)
    rng = np.random.default_rng(2000 * seed + 17 * int(R))           # the same for every arm (common random numbers)
    t0 = time.perf_counter()
    b = run_after(strat, p, st["x"], clock, as_c64(p.A), rng, cands=st["cands"], used_label=st["used"], relax_kw=kw)
    el = time.perf_counter() - t0
    f = float(problem.objective(problem.project(b.x, p), p))
    i = b.info
    rr = i.get("relax_rounds") or []
    return {"f": f, "gain_star": (st["f"] - f) / abs(st["f"]), "time": el, "R": R, "N": p.N, "f_star": st["f"],
            "idle": st["R"],                                  # idle time of this point in its own 20 s run
            "n_attempts": i["n_attempts"], "n_improved": i["n_improved"], "t_first": i["t_first_improvement"],
            "error": i.get("error"), "n_rounds": len(rr), "evals": [r.get("evals") for r in rr[:3]],
            "t_solve": [r.get("t_solve") for r in rr[:3]], "n_cands": [r.get("n_cands") for r in rr[:3]],
            "fit": [r["fit"]["mode"] for r in rr if "fit" in r], "t_polish": [t for r in rr[:3] for t in r.get("t_polish", [])],
            "n_leftover": sum(r.get("n_leftover", 0) for r in rr), "group": group(name), "source": source(name),
            "stall": st["path"]}


# ---------------------------------------------------------------------------------------------------------------------
def check_ref():
    """Warn if D21's production settings moved away from REF_KW (then the reference would not be D21 any more)."""
    try:
        from model_v0_1_1.regime import RELAX_SPEC
        if dict(RELAX_SPEC) != REF_KW:
            print(f"WARNING: model_v0_1_1 regime.RELAX_SPEC = {RELAX_SPEC} differs from REF_KW = {REF_KW}", flush=True)
    except Exception as e:                                                       # informative only
        print(f"(could not compare with model_v0_1_1 regime.RELAX_SPEC: {e})", flush=True)


def cmd_freeze(a):
    E.keep_awake()
    print("machine:", machine_tag(), flush=True)
    mid = machine_info()["id"]
    os.makedirs(os.path.join(STALLS20, "smoke") if a.smoke else STALLS20, exist_ok=True)
    gi = os.path.join(STALLS20, ".gitignore")
    if not os.path.exists(gi):
        open(gi, "w").write("# E20 stuck points: large, machine-specific; regenerate with e20_relax_upgrades.py freeze\n*\n")
    pts = points(a.data, a.smoke)
    seen = [(n, s) for n, s in pts if n not in FRESH and not a.smoke]
    legacy = [(n, s) for n, s in seen if stall_path(n, s) == E12.stall_file(n, s)]
    print(f"seen points: {len(seen)}; read from E11/E12's files (frozen on {LEGACY_MACHINE}): {len(legacy)}; "
          f"to freeze here: {len(seen) - len(legacy)}" + ("" if mid == LEGACY_MACHINE else
                                                           f" (this machine is {mid}, not {LEGACY_MACHINE})"), flush=True)
    todo = [(n, s) for n, s in pts if (a.smoke or (n, s) not in legacy)]
    todo = [(n, s) for n, s in todo if a.smoke or not os.path.exists(stall_path(n, s))]
    names = sorted({n for n, _ in todo}, key=[n for n, _ in todo].index)
    for name in names:
        p = load_inst(name)
        for seed in [s for n, s in todo if n == name]:
            x, f, R, t_stall, cands, used = E.main_stage(p, 20.0, seed)
            np.savez(stall_path(name, seed, a.smoke), x=x, f=f, R=R, T=20.0, t_stall=t_stall, used=used,
                     cand_f=np.array([c[0] for c in cands]), cand_lab=np.array([c[1] for c in cands]),
                     cand_X=np.stack([c[2] for c in cands], axis=1).astype(np.complex64), machine=np.array(mid))
            print(f"  {name} seed {seed}: f*={f:.6f} stall at {t_stall:.2f}s (idle R={R:.2f}s), used={used}", flush=True)
    print(f"freeze done: {len(todo)} point(s) frozen", flush=True)


def _load(path):
    return json.load(open(path)) if os.path.exists(path) else {"machine": machine_info(), "ref_kw": REF_KW,
                                                               "arms": {k: v[1] for k, v in ARMS.items()}, "rows": {}}


def cmd_duel(a):
    E.keep_awake()
    print("machine:", machine_tag(), flush=True)
    check_ref()
    out = SMOKE_OUT if a.smoke else OUT
    res = _load(out)
    mid = machine_info()["id"]
    if res["machine"]["id"] != mid:
        raise SystemExit(f"results file is from machine {res['machine']['id']}, this is {mid}: like with like only")
    rows, arms, Rs = res["rows"], list(ARMS), budgets(a.smoke)
    pts = points(a.data, a.smoke)
    for name in sorted({n for n, _ in pts}, key=[n for n, _ in pts].index):
        seeds = [s for n, s in pts if n == name]
        if all(arm in rows.get(name, {}).get(str(s), {}).get(str(R), {}) for s in seeds for R in Rs for arm in arms):
            continue
        p = load_inst(name)
        for s in seeds:
            st = load_point(name, s, a.smoke)
            for R in Rs:
                k = (s + int(R)) % len(arms)
                for arm in arms[k:] + arms[:k]:                               # rotate the order (machine drift)
                    cell = rows.setdefault(name, {}).setdefault(str(s), {}).setdefault(str(R), {})
                    if arm in cell:
                        continue
                    row = run_arm(p, st, arm, R, s, name)
                    cell[arm] = row
                    flag = ("  LATE" if row["time"] > R + 0.1 else "") + (f"  ERROR {row['error']}" if row["error"] else "")
                    print(f"  {name} s{s} R={R:3.1f} {arm:10s} f={row['f']:.6f} gain/f* {100 * row['gain_star']:+.2f}% "
                          f"rounds {row['n_rounds']} evals {row['evals']} fit {row['fit'][:3]} leftover "
                          f"{row['n_leftover']} t={row['time']:.2f}s{flag}", flush=True)
                    json.dump(res, open(out, "w"), indent=1)


def _gain(fr, fa):
    return (fr - fa) / max(abs(fr), FLOOR)


def _evaluate(rows, arm, R, check_d):
    """The rule for one arm at one budget. rows: {(name, seed): {arm: row}} complete for REF and arm."""
    per = {}
    for (n, s), v in rows.items():
        per.setdefault(n, []).append(_gain(v[REF]["f"], v[arm]["f"]))
    im = {n: float(np.mean(g)) for n, g in per.items()}
    allg = [g for v in per.values() for g in v]
    grp = {k: [g for n, v in per.items() if group(n) == k for g in v] for k in ("public", "e12", "fresh")}
    big = [_gain(v[REF]["f"], v[arm]["f"]) for v in rows.values() if v[REF]["N"] == 4096]
    better = sum(x >= TIE for x in im.values())
    worse = sum(x <= -TIE for x in im.values())
    worst = min(im, key=im.get)
    late = sum(v[arm]["time"] > R + 0.1 for v in rows.values())
    errs = sum(bool(v[arm]["error"]) for v in rows.values())
    ok = {"a": float(np.mean(allg)) >= 0.005,
          "b": (better + worse) > 0 and better >= 2 / 3 * (better + worse),
          "c": im[worst] >= -0.01,
          "d": (bool(grp["fresh"]) and float(np.mean(grp["fresh"])) > 0) if check_d else None,
          "e": late == 0 and errs == 0}
    return {"mean": float(np.mean(allg)), "im": im, "grp": grp, "big": big, "better": better, "worse": worse,
            "tied": len(im) - better - worse, "worst": worst, "late": late, "errs": errs, "ok": ok,
            "pass": all(x is not False for x in ok.values())}


def cmd_report(a):
    out, rep = (SMOKE_OUT, SMOKE_REPORT) if a.smoke else (OUT, REPORT if a.data == "all" else
                                                           REPORT.replace(".md", f"_{a.data}.md"))
    res = json.load(open(out))
    pts = points(a.data, a.smoke)
    check_d = a.data != "public" and not a.smoke
    fmt = lambda d: f"{100 * np.mean(d):+.2f}%" if len(d) else "-"  # noqa: E731
    mark = {True: "✓", False: "✗", None: "n/a"}
    L = [f"# E20 report (generated by `experiments/e20_relax_upgrades.py report --data {a.data}"
         f"{' --smoke' if a.smoke else ''}`)\n",
         f"Machine: `{res['machine']['id']}` ({res['machine']['platform']}). Data: **{a.data}**. Reference: relax_spec "
         f"`{res['ref_kw']}` (D21). Paired gain of an arm over relax_spec: g = (f_ref - f_arm) / max(|f_ref|, {FLOOR:g}); "
         f"instance tied when |mean g| < {100 * TIE:g}%. starts is context only.\n"]
    if a.smoke:
        L.append("**Smoke run (B_1 seed 0, a pilot point, R = 3 s, one run per arm): a correctness check of the "
                 "script, not a result.**\n")
    ev = {arm: {} for arm in NEW + [CONTEXT]}
    for R in budgets(a.smoke):
        rows = {(n, s): res["rows"].get(n, {}).get(str(s), {}).get(str(R), {}) for n, s in pts}
        rows = {k: v for k, v in rows.items() if all(arm in v for arm in ARMS)}
        if not rows:
            continue
        occ = sum(v[REF]["idle"] >= R for v in rows.values())
        n_inst = len({n for n, _ in rows})
        tag = "decided" if R in DECIDE else "reported, not decided"
        L.append(f"\n## R = {R:g} s ({tag}; {len(rows)} points, {n_inst} instances; {occ} points had >= {R:g} s idle "
                 f"in their own 20 s run)\n")
        L.append("| arm | gain over f* | mean g vs relax_spec | better/tied/worse inst. | worst instance | public | "
                 "e12 (H1-H8) | fresh (12) | N = 4096 only | late / errors | rule (a,b,c,d,e) |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|")
        g_ref = [v[REF]["gain_star"] for v in rows.values()]
        L.append(f"| relax_spec | {fmt(g_ref)} | (reference) | | | | | | | "
                 f"{sum(v[REF]['time'] > R + 0.1 for v in rows.values())} / {sum(bool(v[REF]['error']) for v in rows.values())} | |")
        for arm in NEW + [CONTEXT]:
            e = _evaluate(rows, arm, R, check_d)
            ev[arm][R] = e
            L.append(f"| {arm} | {fmt([v[arm]['gain_star'] for v in rows.values()])} | {100 * e['mean']:+.2f}% | "
                     f"{e['better']}/{e['tied']}/{e['worse']} | {e['worst']} {100 * e['im'][e['worst']]:+.2f}% | "
                     f"{fmt(e['grp']['public'])} | {fmt(e['grp']['e12'])} | {fmt(e['grp']['fresh'])} | {fmt(e['big'])} | "
                     f"{e['late']} / {e['errs']} | " + " ".join(mark[x] for x in e["ok"].values())
                     + (" (context)" if arm == CONTEXT else "") + " |")
        L.append("\nPer instance, mean g over relax_spec (seeds); fit rounds / leftover polishes of the fit arm:\n")
        L.append("| instance | group | N | " + " | ".join(NEW + [CONTEXT]) + " | fit: floor rounds, leftover polishes |")
        L.append("|---|---|---|" + "---|" * (len(NEW) + 2))
        for n in sorted({n for n, _ in rows}, key=[n for n, _ in pts].index):
            vv = [v for (nn, _), v in rows.items() if nn == n]
            floor = sum(m == "floor" for v in vv for m in v["fit"]["fit"])
            left = sum(v["fit"]["n_leftover"] for v in vv)
            L.append(f"| {n} | {group(n)} | {vv[0][REF]['N']} | "
                     + " | ".join(f"{100 * ev[arm][R]['im'][n]:+.2f}%" for arm in NEW + [CONTEXT])
                     + f" | {floor}, {left} |")
    L.append("\n## Decision (rule fixed before the experiment)\n")
    qual = [arm for arm in NEW if all(R in ev[arm] and ev[arm][R]["pass"] for R in DECIDE)]
    m = {arm: float(np.mean([ev[arm][R]["mean"] for R in DECIDE if R in ev[arm]])) for arm in NEW
         if all(R in ev[arm] for R in DECIDE)}
    for arm in NEW:
        L.append(f"* {arm}: passes at " + (", ".join(f"{R:g} s" for R in budgets(a.smoke) if R in ev[arm]
                                                     and ev[arm][R]["pass"]) or "no budget")
                 + (f"; mean g over R = 3 and 6 s: {100 * m[arm]:+.2f}%" if arm in m else ""))
    if a.smoke:
        verdict = "Smoke run: no decision."
    elif not qual:
        verdict = "No arm qualifies: relax_spec (D21) stays as it is."
    else:
        pick = max(qual, key=m.get)
        if "sweep+fit" in qual:
            near = [s for s in SINGLE if s in qual and m[s] >= m["sweep+fit"] - 0.003]
            if near:
                pick = max(near, key=m.get)
        verdict = (f"{pick} qualifies and is picked ({100 * m[pick]:+.2f}% over relax_spec at R = 3/6 s). Next: port it "
                   f"to model_v0_1_1 (regime.RELAX_SPEC) and confirm with a full-solver re-check (E21) before the "
                   f"default changes.")
    if not check_d and not a.smoke:
        verdict += f" (Rule (d) was not checked: --data {a.data} has no fresh point. This is not the pre-registered rule.)"
    L.append(f"\n**{verdict}**")
    open(rep, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["freeze", "duel", "report"])
    ap.add_argument("--data", choices=DATA, default="all",
                    help="points: public, synthetic (H1-H8 and the fresh set) or all (pre-registered)")
    ap.add_argument("--smoke", action="store_true", help="B_1 seed 0 only, R = 3 s, separate files (not a result)")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    {"freeze": cmd_freeze, "duel": cmd_duel, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
