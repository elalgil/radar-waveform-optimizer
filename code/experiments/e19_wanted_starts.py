"""E19: wanted-signal starts (Track A2) on the v0.1.1 default, decision rule fixed in advance (work_process.md E19).
From code/, with RADAR_MACHINE set:

    python experiments/e19_wanted_starts.py run    [--data ...]   # both arms x points x both runs (resumable)
    python experiments/e19_wanted_starts.py report [--data ...]   # applies the rule -> results/e19_report*.md
    python experiments/e19_wanted_starts.py run --only C_1 --seeds 0 --runs short    # smoke -> e19_smoke.json

Question: when J > 0, do starting points built from the wanted signals, added to the spectral candidate pool, make
the default better? Mechanism: the wanted term lowers f by up to N b_j^2 along s_j, a direction the spectral start
(bottom eigenvectors of A) does not single out when the wanted signals are weak relative to the interference. Since
D21 the same pool feeds the main start (best f), "starts" and relax_spec's warm start, so one change reaches all
three. E13 found C's wanted signals weak (N b^2 = 0.035, "C behaves like B"): the expected gain is modest on C and
largest at intermediate strength, which the hidden mixed instances may have.

Method (model_v0_1_1.inits.wanted_signal_starts, behind regime.run_regime(wanted_starts=...)): only when J > 0;
  (i)  phase(S w_k), k = 1..min(J, 2), w_k the lowest generalized eigenvectors of (S^H A S, S^H S);
  (ii) phase(s_j*) for the wanted signal with the largest N b_j^2 (dropped when it equals a (i) candidate up to a
       global phase, i.e. when J = 1);
  each scored with exact f, label "wanted(k)", <= 3 candidates, nothing tuned.

Setup:
  * Arms: def = run_regime(p, T, start_cap=None, after=DEF_AFTER, seed=s), the v0.1.1 default when E19 runs
    ("D21 if E18 passes, else D19"). E18 failed, but the noise-aware E18b passed and made D21 the default
    (2026-11-23), so DEF_AFTER = "d21", set explicitly so the arm does not depend on regime.py's default; def+ws = the same with wanted_starts=True. Same seed; arm order alternated per (seed, run).
  * T = 5 s and 20 s, fresh complete calls; f exact: problem.objective(problem.project(x, p), p), as the grader.
  * Points (J > 0 only), seeds 0-2:
      public  C_1, C_2, C_3
      e12     H3, H5, H6, H7 (results/heldout, E12's synthetic instances)
      e14     H04, H06 (experiments/mixed_instances.HELDOUT)
      e13     AC, BA, CD (mixed_instances.make_mixed(mix, seed=0), E13's mixes)
      fresh   F2, F6 only (FRESH below: make_instance, never used in development). The plan had F1-F6; on
              2026-11-23, before the run, the team cut the fresh set to two to save run time. F2 and F6 are the
              intermediate-strength pair (N b^2 = 0.5, a strength neither public type has and no seen set covers;
              weak and strong are covered by C, H3/H5/H6, CD and AC/BA): F2 N = 1024 with 16 C-like chirps, F6
              N = 2048 with one A-like chirp. F1, F3-F5 stay defined but unused (still unseen).
    Development and smoke tests used only C_1, H7 and AC.
  * Sanity (seed 0, both runs, both arms): A_1 must stay at -3.650098 in both arms; B_1 (J = 0) must be the same
    run in both arms: the def+ws arm builds no wanted candidate (code path identical, no extra random draw), and
    its f is reported next to def's. A gap in B_1's f can only be timing noise (LOBPCG and L-BFGS stop on the
    clock), so it is printed, and flagged when above the tie threshold, but only a built candidate fails the
    sanity check.
  * 14 instances x 3 seeds x 2 runs x 2 arms = 168 runs + 8 sanity runs: ~45 s of solver time per (instance,
    seed) -> ~32 min, plus ~4-6 min of instance loading/building (H5, CD at N = 4096) -> ~38 min on
    WIN-I5-120U. One thread, kept awake, nothing else running; machine recorded in the JSON.

Decision rule (fixed before the code, work_process.md E19). Paired gain g = (f_def - f_ws) / max(|f_def|, 1e-3),
per-instance means over the seeds, an instance tied when |its mean g| < 0.1%. Per run (T = 5 s and T = 20 s):
  (a) mean g over the instances >= +0.5%;
  (b) better on >= 2/3 of the non-tied instances;
  (c) worst instance mean >= -1%;
  (d) fresh F-set mean > 0, and public mean >= -0.1%;
  (e) no run returned after 0.9 T + 0.1 s, no errors, and the sanity check holds.
Adoption: both runs pass -> wanted_starts=True becomes the v0.1.1 default (a new decision). Otherwise it stays off.
"""
import os
import sys

# One BLAS thread (grading uses one core), set before NumPy is imported. Done here rather than by importing
# e11_escape as E18 does: e11_escape imports model_v0_2, which Track B (E20) edits, and E19 must not depend on it.
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
PKG = os.path.abspath(os.path.join(CODE, "..", "radar_package"))
sys.path.insert(0, HERE)
sys.path.insert(0, CODE)
sys.path.insert(1, PKG)

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

import problem  # noqa: E402
from machine import machine_info, machine_tag  # noqa: E402
from mixed_instances import make_heldout, make_instance, make_mixed  # noqa: E402
from model_v0_1_1.regime import run_regime  # noqa: E402

RES = os.path.join(CODE, "results")
OUT = os.path.join(RES, "e19_wanted_starts.json")
SMOKE_OUT = os.path.join(RES, "e19_smoke.json")
REPORT = os.path.join(RES, "e19_report.md")
ARMS = {"def": False, "def+ws": True}          # arm -> run_regime(wanted_starts=...)
DEF_AFTER = "d21"                              # D21: the v0.1.1 default after E18b (see docstring)
REF, NEW = "def", "def+ws"
RUNS = {"short": 5.0, "long": 20.0}
SEEDS = (0, 1, 2)
FLOOR, TIE = 1e-3, 1e-3
DATA = ("public", "synthetic", "all")
A1_OPT = -3.650098                             # A_1's certified optimum (E4), the grader's 1e-4 tie

# Fresh held-out instances (E19 only; seeds >= 100, never used before). level = N b^2 of every wanted signal;
# wanted = the signal set ("weak": 16 C-like chirps, "strong": one A-like chirp; mixed_instances.make_instance).
W_WEAK, W_MID, W_STRONG = 0.035, 0.5, 4.0
FRESH = {
    "F1": dict(N=256, src="C_3", wanted="weak", wanted_src="C_2", level=W_WEAK, seed=101),
    "F2": dict(N=1024, src="B_1", wanted="weak", wanted_src="C_3", level=W_MID, seed=102),
    "F3": dict(N=2048, src="D_2", wanted="strong", wanted_src="A_2", level=W_STRONG, seed=103),
    "F4": dict(N=3072, src="B_3", wanted="weak", wanted_src="C_1", level=W_WEAK, seed=104),
    "F5": dict(N=4096, src="D_3", wanted="strong", wanted_src="A_3", level=W_STRONG, seed=105),
    "F6": dict(N=2048, src="C_1", wanted="strong", wanted_src="A_1", level=W_MID, seed=106),
}
GROUPS = {
    "public": ["C_1", "C_2", "C_3"],
    "e12": ["H3", "H5", "H6", "H7"],
    "e14": ["H04", "H06"],
    "e13": ["AC", "BA", "CD"],
    "fresh": ["F2", "F6"],          # team decision 2026-11-23: two intermediate-strength fresh instances only
}
SANITY = ["A_1", "B_1"]


def group(name):
    """The point's group: public, e12, e14, e13, fresh (or sanity)."""
    for g, names in GROUPS.items():
        if name in names:
            return g
    return "sanity"


def source(name):
    """'public' or 'synthetic' (the --data convention of E12/E17/E18)."""
    return "public" if group(name) in ("public", "sanity") else "synthetic"


def instances(data):
    """Decision instances in run order: small and cheap first, the N = 4096 ones last (so a partial run has the
    most instances); within that, groups interleaved, so machine drift does not line up with a group."""
    order = ["AC", "H04", "H06", "F2", "H7", "C_1", "BA", "C_2", "F6", "H3", "C_3", "H6", "H5", "CD"]
    assert sorted(order) == sorted(n for v in GROUPS.values() for n in v)
    return [n for n in order if data == "all" or source(n) == data]


def load_inst(name):
    """Load or build instance `name` (not timed: the solver clock starts inside run_regime)."""
    t = time.perf_counter()
    if name in FRESH:
        p = make_instance(name=name, **FRESH[name])
    elif name in GROUPS["e13"]:
        p = make_mixed(name, 0)
    elif name in GROUPS["e14"]:
        p = make_heldout(name)
    elif name in GROUPS["e12"]:
        p = problem.load(os.path.join(RES, "heldout", name + ".npz"))
    else:
        p = problem.load(os.path.join(PKG, "public", name + ".npz"))
    w = float(p.N * np.max(np.asarray(p.s_amp) ** 2)) if p.J else 0.0
    print(f"--- {name}: N={p.N} K={p.K} J={p.J} N*max b^2={w:.3g} ({group(name)}; load "
          f"{time.perf_counter() - t:.0f} s)", flush=True)
    return p


def keep_awake():
    """Ask Windows not to sleep while this process runs (SetThreadExecutionState; same as e11_escape.keep_awake).
    perf_counter keeps counting in standby, which once made a run "take" 491 s (AGENTS.md pitfalls). It changes no
    system setting, and the request ends with the process. No-op elsewhere."""
    if sys.platform == "win32":
        import ctypes
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)


def run_one(p, name, arm, T, seed):
    """One complete solver call. f is exact: problem.objective of the projected x, as the grader computes it."""
    t0 = time.perf_counter()
    b = run_regime(p, T, start_cap=None, after=DEF_AFTER, seed=seed, wanted_starts=ARMS[arm])
    el = time.perf_counter() - t0
    f = float(problem.objective(problem.project(b.x, p), p))
    info = b.info
    loc = info.get("local", {})
    st = info.get("start", {})
    wi = info.get("wanted", {})
    return {"f": f, "time": el, "T": T, "arm": arm, "seed": seed, "group": group(name), "N": p.N, "J": p.J,
            "start": st.get("label"), "f_start": st.get("f"),
            "n_wanted": wi.get("n", 0), "wanted_f": wi.get("f"), "wanted_kinds": wi.get("kinds"),
            "t_wanted": wi.get("t"),
            "t_main": loc.get("t_end", 0.0) - st.get("t_end", 0.0),
            "left_after_main": 0.9 * T - loc.get("t_end", 0.0),
            "plan": info.get("after_plan"),
            "after": [(a["strategy"], a["n_attempts"], a["n_improved"]) for a in info.get("after", [])],
            "error": info.get("error")}


def _load(path):
    return json.load(open(path)) if os.path.exists(path) else {"machine": machine_info(), "after": list(DEF_AFTER),
                                                                "runs": {}}


def cmd_run(a):
    keep_awake()
    print("machine:", machine_tag(), flush=True)
    out = a.out or (SMOKE_OUT if a.only else OUT)
    res = _load(out)
    mid = machine_info()["id"]
    if res["machine"]["id"] != mid:
        raise SystemExit(f"results file is from machine {res['machine']['id']}, this is {mid}: like with like only")
    arms = list(ARMS)
    runs = [r for r in RUNS if a.runs in (None, r)]
    names = a.only if a.only else SANITY + instances(a.data)
    for name in names:
        seeds = (0,) if name in SANITY else (tuple(a.seeds) if a.seeds else SEEDS)
        if all(f"{name}|{s}|{run}|{arm}" in res["runs"] for s in seeds for run in runs for arm in arms):
            continue
        p = load_inst(name)
        for s in seeds:
            for run in runs:
                k_run = list(RUNS).index(run)
                order = arms if (s + k_run) % 2 == 0 else arms[::-1]          # alternate (machine drift)
                for arm in order:
                    key = f"{name}|{s}|{run}|{arm}"
                    if key in res["runs"]:
                        continue
                    r = run_one(p, name, arm, RUNS[run], s)
                    res["runs"][key] = r
                    flag = ("  LATE" if r["time"] > 0.9 * r["T"] + 0.1 else "") + \
                           ("  ERROR " + r["error"] if r["error"] else "")
                    print(f"  {name} s{s} {run:5s} {arm:6s} f={r['f']:.6f} t={r['time']:.2f}s start={r['start']} "
                          f"f_start={r['f_start']:.6f} n_wanted={r['n_wanted']} t_wanted={r['t_wanted'] or 0:.3f}s "
                          f"left={r['left_after_main']:.2f}s plan={r['plan']} after={r['after']}{flag}", flush=True)
                    json.dump(res, open(out, "w"), indent=1)
        del p


def _gain(fr, fa):
    return (fr - fa) / max(abs(fr), FLOOR)


def _sanity(R):
    """(ok, lines). A_1: both arms at the certified optimum (grader tie 1e-4 relative). B_1 (J = 0): the def+ws arm
    built no wanted candidate (identical code path); the f gap is reported and flagged above the tie, not failed
    (it can only be timing noise, see the module docstring)."""
    ok, lines = True, []
    for run in RUNS:
        for arm in ARMS:
            r = R.get(f"A_1|0|{run}|{arm}")
            if r is None:
                ok = False
                lines.append(f"A_1 {run} {arm}: not run")
                continue
            good = abs(r["f"] - A1_OPT) <= 1e-4 * abs(A1_OPT)
            ok &= good
            lines.append(f"A_1 {run} {arm}: f={r['f']:.6f} start={r['start']} {'ok' if good else 'FAIL'}")
        r0, r1 = R.get(f"B_1|0|{run}|{REF}"), R.get(f"B_1|0|{run}|{NEW}")
        if r0 is None or r1 is None:
            ok = False
            lines.append(f"B_1 {run}: not run")
            continue
        path = r1["n_wanted"] == 0 and r1["start"] == r0["start"]
        ok &= r1["n_wanted"] == 0
        g = _gain(r0["f"], r1["f"])
        note = "" if abs(g) < TIE else "  (f gap above the tie: timing noise, the code path is identical)"
        lines.append(f"B_1 {run}: f def={r0['f']:.6f} def+ws={r1['f']:.6f} (g={100 * g:+.3f}%), start "
                     f"{r0['start']} / {r1['start']}, wanted candidates built in def+ws: {r1['n_wanted']} "
                     f"{'ok' if r1['n_wanted'] == 0 else 'FAIL'}{'' if path else ' (start label differs)'}{note}")
    return ok, lines


def cmd_report(a):
    res = json.load(open(a.out or OUT))
    R = res["runs"]
    names = instances(a.data)
    full = a.data == "all"
    fmt = lambda d: f"{100 * np.mean(d):+.2f}%" if len(d) else "-"  # noqa: E731
    L = [f"# E19 report (generated by `experiments/e19_wanted_starts.py report --data {a.data}`)\n",
         f"Machine: `{res['machine']['id']}` ({res['machine']['platform']}). Data: **{a.data}**. Paired gain of "
         f"def+ws over def: g = (f_def - f_ws) / max(|f_def|, {FLOOR:g}); tie: |instance mean| < {100 * TIE:g}%.\n"]
    sane, slines = _sanity(R)
    L.append("Sanity: **" + ("holds" if sane else "fails") + "**\n")
    L += [f"* {s}" for s in slines]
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
        rows += [r for k, r in R.items() if k.split("|")[0] in SANITY and k.split("|")[2] == run]
        im = {n: float(np.mean([g for g, _, _ in v])) for n, v in per.items()}
        grp = {k: [im[n] for n in im if group(n) == k] for k in GROUPS}
        better = sum(v >= TIE for v in im.values())
        worse = sum(v <= -TIE for v in im.values())
        tied = len(im) - better - worse
        worst = min(im, key=im.get)
        late = sum(r["time"] > 0.9 * r["T"] + 0.1 for r in rows)
        errs = sum(bool(r["error"]) for r in rows)
        complete = all(len(per.get(n, [])) == len(SEEDS) for n in names)
        ok = {"a": float(np.mean(list(im.values()))) >= 0.005,
              "b": (better + worse) > 0 and better >= 2 / 3 * (better + worse),
              "c": im[worst] >= -0.01,
              "d": (bool(grp["fresh"]) and np.mean(grp["fresh"]) > 0 and bool(grp["public"])
                    and np.mean(grp["public"]) >= -0.001) if full else None,
              "e": late == 0 and errs == 0 and sane}
        passed[run] = complete and all(v is not False for v in ok.values())
        L.append(f"\n## {run} run (T = {T:g} s)" + ("" if complete else " — INCOMPLETE (not all points/seeds run)")
                 + "\n")
        L.append("| mean g | better/tied/worse | worst instance | public | e12 | e14 | e13 | fresh (F2, F6) | "
                 "late / errors | rule |")
        L.append("|---|---|---|---|---|---|---|---|---|---|")
        L.append(f"| {100 * np.mean(list(im.values())):+.2f}% | {better}/{tied}/{worse} | {worst} "
                 f"{100 * im[worst]:+.2f}% | " + " | ".join(fmt(grp[k]) for k in GROUPS) + f" | {late} / {errs} | "
                 + " ".join(f"{k}{ {True: '✓', False: '✗', None: ' n/a'}[v]}" for k, v in ok.items()) + " |")
        L.append("\n| instance | group | N | J | mean g | f def (mean) | f def+ws (mean) | def+ws main start (seeds) | "
                 "best wanted f_start (mean) | f_start def (mean) | t_wanted (max) |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for n in names:
            if n not in per:
                continue
            v = per[n]
            starts = sorted({r1["start"] for _, _, r1 in v})
            wf = [min(r1["wanted_f"].values()) for _, _, r1 in v if r1.get("wanted_f")]
            L.append(f"| {n} | {group(n)} | {v[0][1]['N']} | {v[0][1]['J']} | {100 * im[n]:+.2f}% | "
                     f"{np.mean([r0['f'] for _, r0, _ in v]):.6f} | {np.mean([r1['f'] for _, _, r1 in v]):.6f} | "
                     f"{', '.join(starts)} | {np.mean(wf) if wf else float('nan'):.6f} | "
                     f"{np.mean([r0['f_start'] for _, r0, _ in v]):.6f} | "
                     f"{max(r1['t_wanted'] or 0 for _, _, r1 in v):.3f} s |")
    L.append("\n## Decision (rule fixed in advance)\n")
    verdict = ("def+ws passes in both runs: wanted_starts=True becomes the v0.1.1 default (new decision)."
               if passed.get("short") and passed.get("long")
               else "def+ws fails in " + (", ".join(r for r in RUNS if not passed.get(r)) or "-") +
               ": wanted_starts stays off (default unchanged).")
    if not full:
        verdict += f" (Rule (d) was not checked: --data {a.data}. This is not the pre-registered rule.)"
    L.append(f"**{verdict}**")
    out = REPORT if full else REPORT.replace(".md", f"_{a.data}.md")
    if a.out:
        out = os.path.splitext(a.out)[0] + "_report.md"
    open(out, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "report"])
    ap.add_argument("--data", choices=DATA, default="all",
                    help="decision points: public (C_1-3), synthetic (the rest) or all (pre-registered)")
    ap.add_argument("--only", nargs="+", default=None,
                    help="smoke: run only these instances (results go to results/e19_smoke.json unless --out)")
    ap.add_argument("--seeds", nargs="+", type=int, default=None, help="smoke: seeds to run (default 0 1 2)")
    ap.add_argument("--runs", choices=list(RUNS), default=None, help="smoke: only this run length")
    ap.add_argument("--out", default=None, help="results JSON (default results/e19_wanted_starts.json)")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    {"run": cmd_run, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
