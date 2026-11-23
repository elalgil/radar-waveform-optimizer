"""Synthetic instances of each input type for E21 (docs/E21_regime_detection_plan.md §2 and §5; NOTES.md "Input types").

Why: every B/C/D-sized instance we had (public and H sets) is tone-dominated and full-band, so no decision was ever
tested on the other interference classes of the radar literature. This module builds one instance family per class,
in the package's own model (sources c_i = Gaussian-windowed, possibly chirped bursts; problem.Instance(arrays, meta);
the package is not modified):

  T1 barrage      public-like: the sources of a public B instance resampled to N (mixed_instances.make_instance)
  T2 partial      tones (+ a few chirps) whose frequencies avoid 3 free gaps covering 30% of the band
  T3 spot         32 strong long tones inside one band of width 0.15, over a weak (2%) full-band background
  T4 pulsed       80% of the energy in short bursts (L = 4-16 samples), 20% long tones
  T5 swept        80% in chirps sweeping 0.1-0.5 cycles/sample during the burst, 20% long tones
  T6 dominant     5 strong long tones hold 60% of the energy, over a public-like background
  T7 mixed        40% bursts + 40% chirps + 20% tones, all outside 3 free gaps (30% of the band)

Every type has J = 0 (no wanted signal: E13/E19 showed that wanted signals either make the instance easy or do not
matter), and K = 2N sources like the public B/C/D, except T3 (2N + 32) and T6 (2N + 5). Energies are normalized
per class so that class k holds share_k of sum_i ||c_i||^2 = N (the package's scaling: random phases give f ~ 1).
The seeds are new (300+), so these instances were never used before E21.

    python experiments/regime_instances.py check     # build each type once, print its input features and label
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
PKG = os.path.abspath(os.path.join(CODE, "..", "radar_package"))
for _p in (HERE, CODE, PKG):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import problem  # noqa: E402
from make_heldout import burst_energy  # noqa: E402
from mixed_instances import make_instance  # noqa: E402

TYPES = ["T1", "T2", "T3", "T4", "T5", "T6", "T7"]
TYPE_NAME = {"T1": "barrage", "T2": "partial-band", "T3": "spot", "T4": "pulsed", "T5": "swept", "T6": "dominant",
             "T7": "mixed"}
EXPECTED_LABEL = dict(TYPE_NAME)            # what model_v0_1_1.regime.input_label should say
FREE_SHARE, N_GAPS = 0.30, 3                # partial-band: 3 gaps covering 30% of the band
SPOT_WIDTH = 0.15                           # spot: the occupied band
BASE_SEED = 300


def _gaps(rng):
    """N_GAPS disjoint free intervals of the frequency axis [-0.5, 0.5), together FREE_SHARE long."""
    sizes = rng.dirichlet(np.ones(N_GAPS)) * FREE_SHARE
    occupied = rng.dirichlet(np.ones(N_GAPS)) * (1.0 - FREE_SHARE)
    start = rng.uniform(-0.5, 0.5)
    gaps, x = [], start
    for g, o in zip(sizes, occupied):
        x += o
        gaps.append((x, x + g))
        x += g
    return gaps                                  # positions modulo 1 (wrapped into [-0.5, 0.5) by _in_allowed)


def _allowed_freqs(rng, n, gaps):
    """n frequencies uniform on the band minus the gaps (rejection sampling; the gaps are 30% of the band)."""
    out = np.empty(0)
    while out.size < n:
        f = rng.uniform(-0.5, 0.5, 2 * n)
        free = np.zeros(f.size, dtype=bool)
        for a, b in gaps:
            d = np.mod(f - a, 1.0)
            free |= d < (b - a)
        out = np.concatenate([out, f[~free]])
    return out[:n]


def _class(rng, N, n, kind, freqs=None):
    """n sources of one class: (freq, tau, width, chirp, amp before normalization)."""
    tau = rng.uniform(0, N, n)
    f = rng.uniform(-0.5, 0.5, n) if freqs is None else freqs
    if kind == "tone":
        L = np.exp(rng.uniform(np.log(N / 4.0), np.log(2.0 * N), n))
        beta = rng.uniform(-1, 1, n) * 0.02 / N              # sweep <= 0.02 * L / N cycles: not chirped
    elif kind == "burst":
        L = np.exp(rng.uniform(np.log(4.0), np.log(16.0), n))
        beta = rng.uniform(-1, 1, n) * 0.02 / N
    elif kind == "chirp":
        L = np.exp(rng.uniform(np.log(N / 8.0), np.log(1.0 * N), n))
        sweep = rng.uniform(0.1, 0.5, n) * rng.choice([-1.0, 1.0], n)
        beta = sweep / L                                     # |beta| * L = the cycles/sample swept
    else:
        raise ValueError(kind)
    amp = 10 ** rng.uniform(-1.5, 0.0, n)
    return f, tau, L, beta, amp


def _assemble(N, parts, name):
    """parts: list of (share, (f, tau, L, beta, amp)); scale each class to share * N energy; build the Instance."""
    cols = {"freq": [], "tau": [], "width": [], "chirp": [], "amp": []}
    for share, (f, tau, L, beta, amp) in parts:
        amp = amp * np.sqrt(share * N / np.sum(amp ** 2 * burst_energy(N, tau, L)))
        for k, v in zip(cols, (f, tau, L, beta, amp)):
            cols[k].append(v)
    arrays = {k: np.concatenate(v) for k, v in cols.items()}
    arrays.update(s_freq=np.zeros(0), s_chirp=np.zeros(0), s_amp=np.zeros(0))
    meta = {"topic": "waveform", "kind": name, "N": N, "K": int(arrays["amp"].size), "J": 0}
    return problem.Instance(arrays, meta)


def make_type(t, N=2048, k=0):
    """Instance k of type t at length N (seed BASE_SEED + 10 * type index + k: new, never used before E21)."""
    seed = BASE_SEED + 10 * TYPES.index(t) + k
    rng = np.random.default_rng(seed)
    K = 2 * N
    name = f"{t}-{TYPE_NAME[t]}-{k}"
    if t == "T1":
        return make_instance(N, src=["B_1", "B_2", "B_3"][k % 3], seed=seed, name=name)
    if t == "T2":
        gaps = _gaps(rng)
        n_c = K // 10
        return _assemble(N, [(0.9, _class(rng, N, K - n_c, "tone", _allowed_freqs(rng, K - n_c, gaps))),
                             (0.1, _class(rng, N, n_c, "chirp", _allowed_freqs(rng, n_c, gaps)))], name)
    if t == "T3":
        c = rng.uniform(-0.5, 0.5 - SPOT_WIDTH)
        strong = _class(rng, N, 32, "tone", rng.uniform(c, c + SPOT_WIDTH, 32))
        return _assemble(N, [(0.98, strong), (0.02, _class(rng, N, K, "tone"))], name)
    if t == "T4":
        return _assemble(N, [(0.8, _class(rng, N, int(0.8 * K), "burst")),
                             (0.2, _class(rng, N, K - int(0.8 * K), "tone"))], name)
    if t == "T5":
        return _assemble(N, [(0.8, _class(rng, N, int(0.8 * K), "chirp")),
                             (0.2, _class(rng, N, K - int(0.8 * K), "tone"))], name)
    if t == "T6":
        strong = _class(rng, N, 5, "tone")
        return _assemble(N, [(0.6, strong), (0.4, _class(rng, N, K, "tone"))], name)
    if t == "T7":
        gaps = _gaps(rng)
        nb, nc = int(0.4 * K), int(0.4 * K)
        nt = K - nb - nc
        return _assemble(N, [(0.4, _class(rng, N, nb, "burst", _allowed_freqs(rng, nb, gaps))),
                             (0.4, _class(rng, N, nc, "chirp", _allowed_freqs(rng, nc, gaps))),
                             (0.2, _class(rng, N, nt, "tone", _allowed_freqs(rng, nt, gaps)))], name)
    raise ValueError(t)


def main():
    import time
    from model_v0_1_1.regime import input_features, input_label
    ok = True
    for t in TYPES:
        for k in (0, 1):
            t0 = time.perf_counter()
            p = make_type(t, 2048, k)
            ft = input_features(p, time_spread=True)
            lab = input_label(ft)
            good = lab == EXPECTED_LABEL[t]
            ok &= good
            print(f"{t} k={k} {TYPE_NAME[t]:13s} label={lab:13s} {'ok' if good else 'MISMATCH'}  K={p.K} "
                  + " ".join(f"{a}={b:.3g}" for a, b in ft.items())
                  + f"  f(x0)={p.objective(p.x0):.3f} (built in {time.perf_counter() - t0:.1f} s)", flush=True)
    print("CHECK", "PASSED" if ok else "FAILED")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "check":
        main()
