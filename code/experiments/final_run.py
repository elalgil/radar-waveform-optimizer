"""Final run: the submitted solver (code/solver.py) on every instance we have, public and generated, graded exactly
as the course grades it.

    python experiments/final_run.py build      # rebuild the generated instances from their seeds -> .npz, check them
    python experiments/final_run.py run        # both runs on every instance (resumes from the JSON)
    python experiments/final_run.py report     # tables from the JSON

Why this design:
* **The grader's own runner.** Each run goes through `radar_package/common/runner.run`, the function
  `test_solver.py` calls: a fresh process, the instance loaded there (untimed), the clock started at the
  `solver()` call, status "late" past max_time, and the value of the projected x. So every number here is what
  grading would report on this machine. The package is only imported, never modified.
* **Generated instances as .npz files.** The runner takes an instance *file*. Every generator returns
  `problem.Instance(arrays, meta)`, built from the source parameters alone, so the parameters are saved with the
  package's own `save_npz`, loaded back with `problem.load`, and the rebuilt A is checked to equal the generator's A
  exactly. The files go to `results/final_instances/` (git-ignored; `build` recreates them in about a minute).
* **Which instances (team choice, 2026-11-27):** the 12 public ones, and every generated instance that some
  experiment actually ran (generated but never run: K1, K4-K6 of E18b and F1, F3-F5 of E19, left out):
  H1-H8 (E12), the E13 mixes AB, AB1, AC, BA, CD, H01-H12 (E14), K2, K3 (E18b), F2, F6 (E19), G1, G2 (E20),
  the E21 input types T2-T7 (instances 0, 1; T1 is public B_1/B_2), the 8 fresh E22 points and the 20 E23
  gradient instances. Each is built with the same call and seed as in its experiment.
* **One run per instance and length, solver seed 0,** as in grading (the solver has no seed argument there).
  This is a record of the final solver, not a comparison: no claim of improvement can come from it (AGENTS.md
  "compare only like with like"). Per-type views are for analysis only.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
PKG = os.path.abspath(os.path.join(CODE, "..", "radar_package"))
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[k] = "1"                      # one core, as in grading (inherited by the runner's child process)
sys.path.insert(0, HERE)
sys.path.insert(0, CODE)
sys.path.insert(1, PKG)

import argparse  # noqa: E402
import glob  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

import problem  # noqa: E402
from common.instances import save_npz  # noqa: E402
from common.runner import run, value  # noqa: E402
from machine import machine_info, machine_tag  # noqa: E402
from model_v0_1_1.regime import input_features, input_label  # noqa: E402

SOLVER = os.path.join(CODE, "solver.py")
INST_DIR = os.path.join(CODE, "results", "final_instances")
OUT = os.path.join(CODE, "results", "final_run.json")
RUNS = {"short": 5.0, "long": 20.0}          # radar_package/package.json
ARRAY_KEYS = ("freq", "tau", "width", "chirp", "amp", "s_freq", "s_chirp", "s_amp")


def generated():
    """[(set, name, build)] for every generated instance in the run, in a cheap-first order within each set.
    `build()` returns the problem.Instance exactly as its experiment built it (same function, arguments, seed)."""
    import make_heldout as MH
    import mixed_instances as MI
    import regime_instances as RI
    import e18b_d21_noise as E18B
    import e19_wanted_starts as E19
    import e20_relax_upgrades as E20
    import e22_regime_switch as E22
    import e23_thresholds as E23

    def from_arrays(arrays, meta):
        return lambda: problem.Instance(arrays, meta)

    out = []
    for h, spec in MH.SPECS.items():                                          # E12: H1-H8
        out.append(("E12 H", h, lambda spec=spec: problem.Instance(*MH.make(*spec))))
    for name in ("AB", "AB1", "AC", "BA", "CD"):                              # E13 mixes (AB1 = AB, seed 1)
        out.append(("E13 mix", name, lambda m=name[:2], s=int(name[2:] or 0): MI.make_mixed(m, s)))
    for h in MI.HELDOUT:                                                      # E14: H01-H12
        out.append(("E14 H", h, lambda h=h: MI.make_heldout(h)))
    for k in ("K2", "K3"):                                                    # E18b: only K2, K3 were run
        out.append(("E18b K", k, lambda k=k: MI.make_instance(name=k, **E18B.K_SET[k])))
    for f in ("F2", "F6"):                                                    # E19: only F2, F6 were run
        out.append(("E19 F", f, lambda f=f: MI.make_instance(name=f, **E19.FRESH[f])))
    for g in ("G1", "G2"):                                                    # E20 fresh
        out.append(("E20 G", g, lambda g=g: MI.make_instance(name=g, **E20.G_SET[g])))
    for t in RI.TYPES[1:]:                                                    # E21a/b: T2-T7, instances 0, 1
        for k in (0, 1):
            out.append(("E21 type", f"{t}-{k}", lambda t=t, k=k: RI.make_type(t, 2048, k)))
    for t, N, k in E22.POINTS:                                                # E22 fresh points
        out.append(("E22 fresh", f"{t}-N{N}-{k}", lambda t=t, N=N, k=k: RI.make_type(t, N, k)))
    for grad, vals in E23.GRADIENTS.items():                                  # E23 gradients
        for lev in range(len(vals)):
            for k in E23.INSTANCES:
                out.append(("E23 " + grad, f"E23-{grad[:3]}-L{lev}-{k}",
                            lambda g=grad, lv=lev, k=k: E23.make_level(g, lv, k)))
    return out


def inst_path(name):
    return os.path.join(INST_DIR, name + ".npz")


def cmd_build(a):
    """Build every generated instance, save it with the package's save_npz, load it back with problem.load, and
    check that the rebuilt A equals the generator's A exactly. Also records N, K, J and the solver's input label."""
    os.makedirs(INST_DIR, exist_ok=True)
    meta_out = {}
    for s, name, build in generated():
        t = time.perf_counter()
        p = build()
        save_npz(inst_path(name), {k: getattr(p, k) for k in ARRAY_KEYS}, p.meta)
        q = problem.load(inst_path(name))
        err = float(np.max(np.abs(q.A - p.A)))
        assert err == 0.0, f"{name}: rebuilt A differs by {err}"
        feat = input_features(q)
        meta_out[name] = {"set": s, "N": q.N, "K": q.K, "J": q.J, "label": input_label(feat),
                          "n_eff": feat.get("n_eff"), "spread_f": feat.get("spread_f")}
        print(f"{s:16s} {name:14s} N={q.N:5d} K={q.K:5d} J={q.J:2d} label={meta_out[name]['label']:14s}"
              f" A exact ({time.perf_counter() - t:.1f} s)", flush=True)
        del p, q
    json.dump(meta_out, open(os.path.join(INST_DIR, "index.json"), "w"), indent=1)
    print(f"{len(meta_out)} generated instances in {INST_DIR}")


def instance_list():
    """[(set, name, path)]: the 12 public instances first (as test_solver.py orders them), then the generated."""
    pub = [(f"public {os.path.basename(f)[0]}", os.path.basename(f)[:-4], f)
           for f in sorted(glob.glob(os.path.join(PKG, "public", "*.npz")))]
    idx = json.load(open(os.path.join(INST_DIR, "index.json")))
    gen = [(v["set"], n, inst_path(n)) for n, v in idx.items()]
    return pub + gen


def cmd_run(a):
    """Both runs on every instance through the grader's runner; the JSON is rewritten after every run, so an
    interrupted run resumes where it stopped."""
    R = json.load(open(OUT)) if os.path.exists(OUT) else {"machine": machine_info(), "solver": "code/solver.py",
                                                          "runs": {}}
    print("machine:", machine_tag(), time.strftime("%Y-%m-%d %H:%M"), flush=True)
    print(f"{'set':16s} {'instance':14s} {'run':5s} {'status':8s} {'time':>6s} {'objective':>16s} {'f(x0)':>12s}"
          f" {'memory':>7s}", flush=True)
    for s, name, path in instance_list():
        if a.only and name not in a.only:
            continue
        p = None
        for r, T in RUNS.items():
            key = f"{name}|{r}"
            if key in R["runs"]:
                continue
            if p is None:
                p = problem.load(path)
                info = input_features(p)
                lab, fx0 = input_label(info), p.objective(p.x0)
            res = run(SOLVER, "problem", path, T, root=PKG)
            v = value(problem, p, res)
            R["runs"][key] = {"set": s, "instance": name, "run": r, "max_time": T, "status": res["status"],
                              "time": res["time"], "f": v, "f_x0": fx0, "peak_mem_mb": res["peak_mem_mb"],
                              "N": p.N, "K": p.K, "J": p.J, "label": lab, "error": res["error"]}
            json.dump(R, open(OUT, "w"), indent=1)
            t = f"{res['time']:.2f}" if res["time"] is not None else "-"
            fv = f"{v:16.10g}" if v is not None else f"{'-':>16s}"
            print(f"{s:16s} {name:14s} {r:5s} {res['status']:8s} {t:>6s} {fv} {fx0:12.6g}"
                  f" {res['peak_mem_mb']:5.0f}MB", flush=True)
            if res["error"]:
                print(res["error"], flush=True)
        del p


def cmd_report(a):
    """Markdown tables: status and timing totals, then every instance (f short / long, f(x0)), grouped by set."""
    R = json.load(open(OUT))
    runs = list(R["runs"].values())
    lines = [f"# Final run of code/solver.py ({R['machine'].get('id')}, {len(runs)} runs)", ""]
    for r, T in RUNS.items():
        rs = [x for x in runs if x["run"] == r]
        ok = sum(x["status"] == "ok" for x in rs)
        ts = [x["time"] for x in rs if x["time"] is not None]
        lines.append(f"* {r} (max_time {T:g} s, limit {0.9 * T:g} s): {ok}/{len(rs)} ok, latest "
                     f"{max(ts):.2f} s, peak memory {max(x['peak_mem_mb'] for x in rs):.0f} MB")
    lines += ["", "| set | instance | N | J | label | f short | f long | long vs short | f(x0) |",
              "|---|---|---|---|---|---|---|---|---|"]
    names = []
    for x in runs:
        if x["instance"] not in names:
            names.append(x["instance"])
    for n in names:
        sh, lo = R["runs"].get(f"{n}|short"), R["runs"].get(f"{n}|long")
        b = sh or lo
        fs = f"{sh['f']:.6g}" if sh and sh["f"] is not None else "-"
        fl = f"{lo['f']:.6g}" if lo and lo["f"] is not None else "-"
        d = "-"
        if sh and lo and sh["f"] is not None and lo["f"] is not None:
            d = f"{(sh['f'] - lo['f']) / max(abs(sh['f']), 1e-2) * 100:+.2f}%"
        lines.append(f"| {b['set']} | {n} | {b['N']} | {b['J']} | {b['label']} | {fs} | {fl} | {d} | "
                     f"{b['f_x0']:.4g} |")
    lines += ["", "long vs short = (f_short - f_long) / max(|f_short|, 1e-2): positive when the 20 s run is lower "
              "(better). Analysis view only."]
    txt = "\n".join(lines)
    open(os.path.join(CODE, "results", "final_run_report.md"), "w").write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "run", "report"])
    ap.add_argument("--only", nargs="*", help="instance names (run only)")
    a = ap.parse_args()
    {"build": cmd_build, "run": cmd_run, "report": cmd_report}[a.cmd](a)
