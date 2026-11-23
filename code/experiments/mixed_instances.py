"""Synthetic mixed-type instances (experiment E13), built from the public instances' own parameters.

Why
---
4 of the 24 hidden instances "combine types" (radar_project.md), and nothing we have tested is mixed. We cannot
know the hidden generator, so we build plausible combinations of the public types' *ingredients*:

  * interference sources resampled (with replacement) from a public B/C/D instance, rescaled in time to the
    target N: tau and the width L scale with N, the frequency f stays (cycles per sample), and the chirp rate is
    rescaled so that the frequency sweep over the pulse (beta * N) stays the same;
  * K = 2N sources, as in every crowded public instance; amplitudes rescaled so that sum_i ||c_i||^2 = N (the
    package's normalization: random phases give f ~ 1);
  * wanted signals either *strong* (A-like: one chirp with N b^2 = 4, from A_1) or *weak* (C-like: 16 chirps with
    N b^2 = 0.035 each, from C_1), chirp rates rescaled the same way.

Mixes (name: N, sources, wanted):
  AB   64,   crowded (from B_1), none          short pulse in a crowded band
  AC   64,   crowded (from C_1), strong (A_1)  short pulse, crowded band, one strong wanted signal
  BA   2048, crowded (from B_1), strong (A_1)  crowded band with one strong wanted signal
  CD   4096, crowded (from D_1), weak (C_1)    long pulse, crowded band, 16 weak wanted signals

The instance object is the package's own `problem.Instance`, built from the arrays (the package is not modified).
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.abspath(os.path.join(HERE, "..", "..", "radar_package"))
if PKG not in sys.path:
    sys.path.insert(0, PKG)
import problem  # noqa: E402
from common.instances import load_npz  # noqa: E402

MIXES = {
    "AB": dict(N=64, src="B_1", wanted=None),
    "AC": dict(N=64, src="C_1", wanted="strong"),
    "BA": dict(N=2048, src="B_1", wanted="strong"),
    "CD": dict(N=4096, src="D_1", wanted="weak"),
}
W_STRONG = 4.0          # N b^2 of A's wanted signal
W_WEAK = 0.035          # N b^2 of each of C's 16 wanted signals


def _arrays(name):
    return load_npz(os.path.join(PKG, "public", f"{name}.npz"))


def make_mixed(mix, seed=0):
    """Build the mixed instance `mix` (a key of MIXES). Returns a problem.Instance with kind 'mix-<mix>'."""
    spec = MIXES[mix]
    rng = np.random.default_rng(seed)
    N = spec["N"]
    src, smeta = _arrays(spec["src"])
    N0 = smeta["N"]
    s = N / N0
    K = 2 * N
    idx = rng.choice(len(src["freq"]), size=K, replace=True)
    width = np.maximum(src["width"][idx] * s, 3.0)          # keep short bursts at least 3 samples wide
    tau = src["tau"][idx] * s
    arr = {"freq": src["freq"][idx].copy(), "tau": tau, "width": width,
           "chirp": src["chirp"][idx] / s, "amp": src["amp"][idx].copy()}
    # normalize: sum_i ||c_i||^2 = N, with ||c_i||^2 = a_i^2 sum_n exp(-((n - tau_i)/L_i)^2)
    n = np.arange(N, dtype=float)
    energy = 0.0
    for k in range(0, K, 1024):
        t = (n[:, None] - tau[None, k:k + 1024]) / width[None, k:k + 1024]
        energy += float(np.sum(arr["amp"][k:k + 1024] ** 2 * np.sum(np.exp(-t * t), axis=0)))
    arr["amp"] *= np.sqrt(N / energy)
    if spec["wanted"] == "strong":
        w, wm = _arrays("A_1")
        arr.update(s_freq=w["s_freq"].copy(), s_chirp=w["s_chirp"] * wm["N"] / N,
                   s_amp=np.full(len(w["s_amp"]), np.sqrt(W_STRONG / N)))
    elif spec["wanted"] == "weak":
        w, wm = _arrays("C_1")
        arr.update(s_freq=w["s_freq"].copy(), s_chirp=w["s_chirp"] * wm["N"] / N,
                   s_amp=np.full(len(w["s_amp"]), np.sqrt(W_WEAK / N)))
    else:
        arr.update(s_freq=np.zeros(0), s_chirp=np.zeros(0), s_amp=np.zeros(0))
    meta = {"topic": "waveform", "kind": f"mix-{mix}", "N": N, "K": K, "J": len(arr["s_amp"])}
    return problem.Instance(arr, meta)


def make_instance(N, src, wanted=None, wanted_src=None, K=None, seed=0, name="custom", level=None):
    """General form of make_mixed (used by the E14 held-out set; make_mixed is kept as is for E13).

    N : target length. src : public instance whose sources are resampled. K : number of sources (default 2N).
    wanted : None, "strong" (one A-like chirp, N b^2 = 4) or "weak" (16 C-like chirps, N b^2 = 0.035 each).
    wanted_src : public instance whose wanted-signal frequencies and chirp rates are used (default A_1 / C_1).
    level : optional N b^2 of every wanted signal. Default None keeps the previous behaviour (4.0 for "strong",
        0.035 for "weak"); `wanted` then only picks the signal set (one A-like chirp or 16 C-like chirps). Added
        for E19, whose fresh instances need an intermediate strength (0.5) that neither public type has.
    """
    rng = np.random.default_rng(seed)
    a, m = _arrays(src)
    s = N / m["N"]
    K = 2 * N if K is None else K
    idx = rng.choice(len(a["freq"]), size=K, replace=True)
    width = np.maximum(a["width"][idx] * s, 3.0)
    tau = a["tau"][idx] * s
    arr = {"freq": a["freq"][idx].copy(), "tau": tau, "width": width, "chirp": a["chirp"][idx] / s,
           "amp": a["amp"][idx].copy()}
    n = np.arange(N, dtype=float)
    energy = 0.0
    for k in range(0, K, 1024):
        t = (n[:, None] - tau[None, k:k + 1024]) / width[None, k:k + 1024]
        energy += float(np.sum(arr["amp"][k:k + 1024] ** 2 * np.sum(np.exp(-t * t), axis=0)))
    arr["amp"] *= np.sqrt(N / energy)
    if wanted is None:
        arr.update(s_freq=np.zeros(0), s_chirp=np.zeros(0), s_amp=np.zeros(0))
    else:
        w, wm = _arrays(wanted_src or ("A_1" if wanted == "strong" else "C_1"))
        if level is None:
            level = W_STRONG if wanted == "strong" else W_WEAK
        arr.update(s_freq=w["s_freq"].copy(), s_chirp=w["s_chirp"] * wm["N"] / N,
                   s_amp=np.full(len(w["s_amp"]), np.sqrt(level / N)))
    meta = {"topic": "waveform", "kind": name, "N": N, "K": K, "J": len(arr["s_amp"])}
    return problem.Instance(arr, meta)


# E14 held-out set: none of these is an E13 instance (work_process.md E14 lists what each one probes).
HELDOUT = {
    "H01": dict(N=64, src="B_2", seed=10),
    "H02": dict(N=64, src="C_3", seed=11),
    "H03": dict(N=64, src="D_2", seed=12),
    "H04": dict(N=64, src="B_3", wanted="weak", wanted_src="C_2", seed=13),
    "H05": dict(N=64, src="A_2", K=16, seed=14),
    "H06": dict(N=64, src="A_3", K=16, wanted="weak", wanted_src="C_3", seed=15),
    "H07": dict(N=128, src="D_3", seed=16),
    "H08": dict(N=256, src="C_2", seed=17),
    "H09": dict(N=512, src="B_3", seed=18),
    "H10": dict(N=1024, src="D_3", seed=19),
    "H11": dict(N=2048, src="D_2", seed=20),
    "H12": dict(N=64, src="B_2", K=64, seed=21),
}


def make_heldout(hid):
    """Build held-out instance `hid` (a key of HELDOUT)."""
    return make_instance(name=hid, **HELDOUT[hid])


if __name__ == "__main__":
    for m in MIXES:
        p = make_mixed(m)
        w = np.linalg.eigvalsh(p.A) if p.N <= 2048 else None
        print(m, p.N, p.K, p.J, "f(x0)=%.3f" % p.objective(p.x0),
              "" if w is None else "lam_min=%.4f lam_max=%.2f frac<1e-2=%.2f" % (w[0], w[-1], np.mean(w < 1e-2)))
