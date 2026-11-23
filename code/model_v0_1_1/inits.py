"""Starting points from the research summary (section 5) and the portfolio that compares them.

All three new starts use only the analytic source parameters in `param`, never A:
  * freq_i, tau_i, width_i (L), chirp_i (beta), amp_i (a) for interference source
    c_i[n] = a exp(-((n - tau)/L)^2 / 2) exp(2 pi i (f n + beta n^2 / 2));
  * s_freq, s_chirp, s_amp for wanted chirp s_j[n] = b exp(2 pi i (g n + eta n^2 / 2)).
So they cost O(K x grid), not O(N^2). They are exactly feasible by construction (|x_n| = 1).

The time-frequency model (shared by the quiet tone and the quiet path)
----------------------------------------------------------------------
Source i is a Gaussian burst in time (center tau, width L) whose instantaneous frequency at sample n is
f + beta n. Its spread in frequency combines:
  * the bandwidth of the envelope, 1/(2 pi L);
  * the chirp sweep across the envelope, |beta| L;
  * for the quiet path only, the resolution 1/(2 Delta) of a time bin of Delta samples (a frequency held for
    only Delta samples cannot be sharper).
A wanted chirp (types A and C) contributes *negative* density along its frequency line, which pulls the pulse
toward it (it lowers f).

These are approximations of |c_i^H x|^2: they ignore phase coherence between sources, and the interaction of
the pulse's own frequency jumps with the sources. That is fine for a start, because the portfolio evaluates
every candidate exactly (one block product) and keeps the best, and a local solver runs afterwards.

Frequencies are in cycles/sample, on the circle [-0.5, 0.5) (`_cdist` is the circular distance).

Section 5.1 (minimal eigenvector) is `improved_baseline.init_spectral.spectral_start` (LOBPCG on a time budget,
D5/D10). The summary's power iteration on lambda_max I - A is not used: the bottom of the spectrum is clustered,
so it converges far too slowly (NOTES.md, "What didn't work").

References
----------
* Aubry, De Maio, Piezzo, Farina, "Radar waveform design in a spectrally crowded environment via nonconvex
  quadratic optimization", IEEE TAES 2014. They cap the energy the code puts into each licensed frequency band
  (x^H R_I x <= E_I) and solve an SDP relaxation. The quiet tone and the quiet path borrow only the *physical
  idea*: put the pulse's energy where the band is empty. The construction (an occupancy model from the source
  parameters, and a Viterbi path through the time-frequency plane) is our own, not the paper's method.
* Soltanalian, Stoica, "Designing unimodular codes via quadratic optimization", IEEE TSP 2014, Theorem 2:
  if the extreme eigenspace contains a unimodular vector, that vector is globally optimal. That is the reason
  for the spectral start (improved_baseline/init_spectral.py), which this portfolio reuses.
"""
import time

import numpy as np
from scipy.linalg import eigh
from scipy.special import erf

from core import phase
from improved_baseline.init_spectral import spectral_start

from .utils import as_c64


def _cdist(a, b):
    """Circular distance between frequencies (period 1), broadcasting."""
    return (a - b + 0.5) % 1.0 - 0.5


def _source_energy(param):
    """||c_i||^2 = a^2 sum_n exp(-((n - tau)/L)^2), via the Gaussian integral with the edges of [0, N) cut off."""
    N, L, tau = param.N, param.width, param.tau
    return param.amp ** 2 * L * np.sqrt(np.pi) / 2 * (erf((N - 0.5 - tau) / L) - erf((-0.5 - tau) / L))


def occupancy(fc, sig, w, F, n_classes_per_octave=2):
    """Energy per frequency bin on a circular grid of F bins (bin k centered at (k + 0.5)/F - 0.5).

    Each source deposits its energy w_i, spread as a Gaussian of width sig_i around its frequency fc_i.

    Why not evaluate every Gaussian on the grid: that is K x F exponentials (8192 x 2048 ~ 17 M per call), and it
    costs ~0.5 s. Instead the sources are grouped by width (half-octave classes, so the width is right within
    ~19%). Each class deposits its energy into the two nearest bins (linear interpolation), and the class's
    histogram is blurred once with its Gaussian kernel by a circular FFT convolution. Cost: O(K + classes x F log F).
    The class kernel sums to 1, so the total deposited energy is exact.
    """
    w = np.asarray(w, dtype=float)
    pos = ((np.asarray(fc) + 0.5) % 1.0) * F - 0.5          # fractional bin index of each center
    lo = np.floor(pos).astype(np.int64)
    frac = pos - lo
    s_bins = np.maximum(np.asarray(sig) * F, 0.5)
    cls = np.floor(np.log2(s_bins) * n_classes_per_octave).astype(np.int64)
    out = np.zeros(F)
    d = np.arange(F)
    d = np.minimum(d, F - d).astype(float)                   # circular distance in bins from bin 0
    for c in np.unique(cls):
        m = cls == c
        h = np.bincount(lo[m] % F, weights=w[m] * (1 - frac[m]), minlength=F)
        h += np.bincount((lo[m] + 1) % F, weights=w[m] * frac[m], minlength=F)
        s = 2.0 ** ((c + 0.5) / n_classes_per_octave)       # representative width of the class, in bins
        k = np.exp(-0.5 * (d / s) ** 2)
        k /= k.sum()
        out += np.fft.irfft(np.fft.rfft(h) * np.fft.rfft(k), n=F)
    return out


def _tone_occupancy(param, F):
    """Predicted energy that a pure tone at each of F grid frequencies collects (interference minus wanted).

    Interference source i: energy E_i = ||c_i||^2, centered at f_i + beta_i * tau_c (the instantaneous frequency
    at its envelope center tau_c, clipped into the pulse), width sqrt((1/(2 pi L_i))^2 + (beta_i L_i)^2), and at
    least 1/N (a tone over N samples cannot be sharper).
    Wanted chirp j: energy b_j^2 N spread uniformly over the band it sweeps, g_j + eta_j * [0, N), subtracted.
    """
    N = param.N
    tau_c = np.clip(param.tau, 0, N - 1)
    fc = param.freq + param.chirp * tau_c
    sig = np.maximum(np.sqrt((1 / (2 * np.pi * param.width)) ** 2 + (param.chirp * param.width) ** 2), 1.0 / N)
    g = occupancy(fc, sig, _source_energy(param), F)
    freqs = np.arange(F) / F - 0.5 + 0.5 / F
    for j in range(param.J):
        lo, width = param.s_freq[j], max(abs(param.s_chirp[j]) * N, 1.0 / F)
        start = lo if param.s_chirp[j] >= 0 else lo - width
        inside = ((freqs - start) % 1.0) <= width
        if np.any(inside):
            g[inside] -= param.s_amp[j] ** 2 * N / inside.sum()
    return g, freqs


def quiet_tone_starts(param, n_tones=3):
    """Summary 5.2: pure tones x[n] = exp(2 pi i f* n) at the n_tones deepest minima of the predicted occupancy.

    The grid has N frequencies (resolution 1/N, the resolution of a length-N tone). The minima are the local
    minima of the circular curve, deepest first. Returns a list of (label, x).
    """
    N = param.N
    g, freqs = _tone_occupancy(param, N)
    is_min = (g <= np.roll(g, 1)) & (g <= np.roll(g, -1))
    mins = np.flatnonzero(is_min)
    mins = mins[np.argsort(g[mins])][:n_tones]
    n = np.arange(N)
    return [(f"tone{i + 1}", np.exp(2j * np.pi * freqs[m] * n)) for i, m in enumerate(mins)]


def tf_density(param, T, F):
    """Summary 5.3: the time-frequency interference density on a T x F grid (T time bins, F frequency bins).

    Cell (t, f) gets the energy of every source during bin t, sum_i (power of source i during bin t), spread as a
    Gaussian around f_i + beta_i n_t. Its width sigma_i is the source's *own* bandwidth: the envelope's
    1/(2 pi L_i), plus the chirp sweep within the bin |beta_i| Delta, at least 1/N. n_t is the bin center.
    Wanted chirps subtract along their lines, with width max(|eta_j| Delta, 1/N).
    A source is skipped in bins farther than 4 L_i + Delta from its center (negligible power).

    Two mistakes of the first version, both measured in V3, and why they mattered:
      * F = T = round(sqrt(N)) = 45 bins (spacing 0.022): long tones (~0.01 wide) fell *between* grid points. The
        paths on B_1 were worse than the chirp (1.16-1.73). Fix: F much finer than T (quiet_path_starts).
      * The width had a floor of the bin's resolution 1/(2 Delta). A pulse that holds a frequency over many bins
        collects a stationary interferer *coherently* (|c^H x|^2 grows with the square of the duration). So
        narrow long tones are far more harmful than their per-bin energy spread over 1/(2 Delta) suggests. On D_1
        the DP settled on f = 0.4463, where 41 long tones sit, and got f = 6.7 (the chirp is 0.99). Fix: use the
        source's own bandwidth (down to 1/N), as the tone model does. The smoothness penalty in the DP is what
        keeps the pulse holding a frequency, so the two are consistent.
    """
    N = param.N
    Delta = N / T
    n_t = (np.arange(T) + 0.5) * Delta - 0.5
    f_grid = (np.arange(F) + 0.5) / F - 0.5
    L, tau, a2 = param.width, param.tau, param.amp ** 2
    sig = np.maximum(np.sqrt((1 / (2 * np.pi * L)) ** 2 + (param.chirp * Delta) ** 2), 1.0 / N)
    sig_w = np.maximum(np.abs(param.s_chirp) * Delta, 1.0 / N) if param.J else None
    d = np.zeros((T, F))
    for t, n in enumerate(n_t):
        act = np.abs(n - tau) < 4 * L + Delta
        fcs, sigs, ws = [], [], []
        if np.any(act):
            fcs.append(param.freq[act] + param.chirp[act] * n)
            sigs.append(sig[act])
            ws.append(a2[act] * np.exp(-((n - tau[act]) / L[act]) ** 2) * Delta)
        if param.J:
            fcs.append(param.s_freq + param.s_chirp * n)
            sigs.append(sig_w)
            ws.append(-(param.s_amp ** 2) * Delta)
        if fcs:
            d[t] = occupancy(np.concatenate(fcs), np.concatenate(sigs), np.concatenate(ws), F)
    return d, f_grid, n_t


def quiet_path(d, f_grid, smooth):
    """Viterbi / dynamic programming: the frequency schedule f_t (one bin per time bin) that minimizes

        sum_t d[t, f_t] + lam * sum_t (circular jump from f_{t-1} to f_t, in bins)^2,   lam = smooth * median|d|.

    The jump penalty keeps the pulse chirp-like. Every frequency jump spreads energy over the whole band, which
    the density model does not see. O(T F^2) time and O(T F) memory for the back-pointers.
    """
    T, F = d.shape
    lam = smooth * float(np.median(np.abs(d))) + 1e-30
    jb = _cdist(f_grid[:, None], f_grid[None, :]) * F                 # jump in bins, [f_new, f_prev]
    jump = lam * jb * jb
    cost = d[0].copy()
    back = np.zeros((T, F), dtype=np.int64)
    for t in range(1, T):
        tot = cost[None, :] + jump
        back[t] = np.argmin(tot, axis=1)
        cost = d[t] + tot[np.arange(F), back[t]]
    path = np.empty(T, dtype=np.int64)
    path[-1] = int(np.argmin(cost))
    for t in range(T - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    return f_grid[path]


def path_to_pulse(f_path, n_t, N):
    """Frequency schedule (one value per time bin) -> unimodular pulse.

    The schedule is unwrapped on the circle, interpolated linearly to every sample (a piecewise-linear chirp, so
    no phase jumps), and integrated: phi(n) = 2 pi sum_{m < n} f(m), x = exp(i phi).
    """
    f_un = np.unwrap(2 * np.pi * f_path) / (2 * np.pi)
    f_n = np.interp(np.arange(N), n_t, f_un)
    phi = 2 * np.pi * np.concatenate(([0.0], np.cumsum(f_n[:-1])))
    return np.exp(1j * phi)


def quiet_path_starts(param, smooths=(0.01, 0.1, 1.0), T=None, F=None):
    """Summary 5.3: one quiet-path pulse per smoothness weight. Returns a list of (label, x).

    T : time bins, default round(sqrt(N)) clipped to [8, 64]. A bin of N/T samples resolves ~T/N in frequency.
    F : frequency bins, default min(N, 512). That is much finer than T, so narrow long-tone interferers are
        resolved (see tf_density). The DP costs O(T F^2) per smoothness value: 64 x 512^2 ~ 17 M operations.
    """
    N = param.N
    T = int(np.clip(round(np.sqrt(N)), 8, 64)) if T is None else int(T)
    F = int(min(N, 512)) if F is None else int(F)
    d, f_grid, n_t = tf_density(param, T, F)
    return [(f"path_s{s:g}", path_to_pulse(quiet_path(d, f_grid, s), n_t, N)) for s in smooths]


def _wanted_matrix(param):
    """S (N x J), column j = s_j[n] = b_j exp(2 pi i (g_j n + eta_j n^2 / 2)): param.S if the instance has it
    (problem.Instance always does), else built from s_amp, s_freq, s_chirp with the package's formula."""
    S = getattr(param, "S", None)
    if S is not None:
        return np.asarray(S)
    n = np.arange(param.N, dtype=float)[:, None]
    return np.asarray(param.s_amp)[None, :] * np.exp(
        2j * np.pi * (n * np.asarray(param.s_freq)[None, :] + 0.5 * np.asarray(param.s_chirp)[None, :] * n * n))


WANTED_N_EIG = 2       # candidates (i): the lowest min(J, 2) generalized eigenvectors (E19 plan, no tuning)
WANTED_REG = 1e-8      # S^H S is regularized when its condition number exceeds 1 / WANTED_REG
WANTED_DUP = 1e-9      # a candidate with |<x, y>| / N > 1 - WANTED_DUP to an earlier one is the same point


def wanted_signal_starts(param, A64, n_eig=WANTED_N_EIG):
    """Track A2 (E19): starting points built from the wanted signals. Returns (cands, info).

    cands : list of (f, label, x), labels "wanted(1)", "wanted(2)", ... in build order, f exact (complex128 A,
        one block product), x complex128 unimodular; at most n_eig + 1 entries, [] when J = 0.
    info : dict for the logs: what each label is ("eig1", "eig2", "s<j>"), the generalized eigenvalues, the
        regularization, the time spent.

    The candidates:
      (i)  phase(S w_k), k = 1 .. min(J, n_eig), with w_k the lowest generalized eigenvectors of
           (S^H A S, S^H S). S w_k minimizes the Rayleigh quotient y^H A y / y^H y over y in span(S): the best
           point *inside the wanted-signal subspace* before projection onto |x_n| = 1. Cost: one N x J block
           product with the complex64 A (S^H A S) and a J x J generalized eigenproblem. S^H S is regularized
           (+ WANTED_REG * its largest eigenvalue on the diagonal) only when it is near singular, e.g. two wanted
           chirps that almost coincide.
      (ii) phase(s_j*), j* = argmax_j N b_j^2: the single strongest wanted signal. phase(s_j) is unimodular up to
           the constant b_j, so it collects the full -N b_j^2 of its own term. Skipped when it is the same point
           as a candidate (i) up to a global phase (always so when J = 1: span(S) is one line), since f does not
           change under a global phase.

    Why (E19's mechanism): the wanted term -sum_j |s_j^H x|^2 / N lowers f by up to N b_j^2 along s_j. The
    spectral start takes bottom eigenvectors of A, and when the wanted signals are weak relative to the
    interference (E13: C has N b^2 = 0.035 per signal, "C behaves like B") the bottom of the spectrum is set by
    the interference, so no spectral candidate points at s_j. At intermediate strength (N b^2 ~ 0.5, which the
    hidden mixed instances may have) the wanted directions can matter while the spectral start still misses them.
    These starts use only the data the instance gives (S, b_j) and one block product, never param.kind. They
    join the spectral pool, so one change reaches the main start (best f overall), E10's "starts" list and
    relax_spec's warm start (D21). Whether that helps is E19's question; no parameter here was tuned.
    """
    t0 = time.perf_counter()
    J = int(param.J)
    b = np.asarray(getattr(param, "s_amp", np.zeros(0)), dtype=float)
    if J <= 0 or b.size == 0 or not np.any(b > 0):
        return [], {"n": 0}
    N = param.N
    S = _wanted_matrix(param).astype(complex)
    AS = (A64 @ S.astype(np.complex64)).astype(complex)        # the one N x J block product (complex64 A)
    H = S.conj().T @ AS
    H = (H + H.conj().T) / 2
    G = S.conj().T @ S
    G = (G + G.conj().T) / 2
    g = np.linalg.eigvalsh(G)
    reg = 0.0
    if g[0] < WANTED_REG * g[-1]:                               # near singular: two wanted signals nearly coincide
        reg = WANTED_REG * g[-1]
        G = G + reg * np.eye(J)
    lam, W = eigh(H, G)                                         # ascending generalized eigenvalues
    xs, kinds = [], []
    for k in range(min(J, n_eig)):
        xs.append(phase(S @ W[:, k]))
        kinds.append(f"eig{k + 1}")
    j_star = int(np.argmax(b))                                  # largest N b_j^2 (N is common to all j)
    xj = phase(S[:, j_star])
    if all(abs(np.vdot(x, xj)) / N < 1 - WANTED_DUP for x in xs):
        xs.append(xj)
        kinds.append(f"s{j_star + 1}")
    X = np.stack(xs, axis=1)
    f = np.real(np.sum(np.conj(X) * (param.A @ X), axis=0)) / N     # exact f (complex128 A, one block product)
    labs = [f"wanted({i + 1})" for i in range(len(xs))]
    cands = [(float(f[i]), labs[i], X[:, i].copy()) for i in range(len(xs))]
    info = {"n": len(cands), "kinds": dict(zip(labs, kinds)), "f": dict(zip(labs, map(float, f))),
            "gen_eig": [float(v) for v in lam[:min(J, n_eig)]], "reg": reg, "t": time.perf_counter() - t0}
    return cands, info



ALL_INITS = ("chirp", "tone", "path", "spectral")


def portfolio(param, budget, rng, inits=ALL_INITS, A64=None, spectral_kw=None):
    """Summary 5.4: build every requested start, score them all exactly with one block product, sort.

    Parameters
    ----------
    budget : seconds for the whole portfolio. The cheap analytic starts run first. The spectral start
        (LOBPCG) then gets whatever is left, minus a reserve for the final scoring product.
    inits : any subset of ("chirp", "tone", "path", "spectral").
    A64 : complex64 copy of A, for the scoring product.
    spectral_kw : extra arguments for spectral_start (e.g. {"k": 8}).

    Returns
    -------
    cands : list of (f, label, x), best first (x is complex128, unimodular).
    info : time per start type, f per candidate, total time.
    """
    t0 = time.perf_counter()
    A = as_c64(param.A) if A64 is None else A64
    cands, times = [], {}
    if "chirp" in inits:
        cands.append(("x0", np.asarray(param.x0, dtype=complex)))
    for name, fn in (("tone", quiet_tone_starts), ("path", quiet_path_starts)):
        if name in inits:
            t = time.perf_counter()
            cands += fn(param)
            times[name] = time.perf_counter() - t
    if "spectral" in inits:
        t = time.perf_counter()
        left = budget - (time.perf_counter() - t0)
        reserve = 0.1 * budget                          # for the scoring product below
        x, sinfo = spectral_start(param, max(left - reserve, 0.05), rng, **(spectral_kw or {}))
        cands.append((f"spectral({sinfo['chosen']})", x))
        times["spectral"] = time.perf_counter() - t
    X = np.stack([c[1] for c in cands], axis=1).astype(np.complex64)
    f = np.real(np.sum(np.conj(X) * (A @ X), axis=0)) / param.N
    order = np.argsort(f)
    out = [(float(f[i]), cands[i][0], np.asarray(cands[i][1], dtype=complex)) for i in order]
    info = {"times": times, "f": {lab: fv for fv, lab, _ in out}, "t_portfolio": time.perf_counter() - t0}
    return out, info
