# Slide texts, in order (exec'd by build_slides.py after its helpers). Edit here, then rebuild.
DOC = ROOT + "/docs/input_types_illustrated.html"
_doc = open(DOC).read()
_svgs = [m.group(0) for m in re.finditer(r"<svg.*?</svg>", _doc, re.S)]
# order in the document: barrage(1,2) partial(3,4) spot(5,6) pulsed(7,8) swept(9,10) dominant(11,12) mixed(13,14) A(15,16); plane 20
FIG = {"barrage_tf": _svgs[1], "barrage_eig": _svgs[2], "spot_tf": _svgs[5], "spot_eig": _svgs[6],
       "dom_tf": _svgs[11], "dom_eig": _svgs[12], "plane": _svgs[20]}
_st = re.search(r"<style>(.*?)</style>", _doc, re.S).group(1)
_vars = re.search(r":root\{color-scheme:light;(.*?)\}", _st, re.S).group(1)
_rules = re.search(r"(svg text\{.*?\.pt-shown\{[^}]*\})", _st, re.S).group(1)
_rules = _rules.replace("svg.fig{width:100%;height:auto;display:block;max-width:420px}", "")
_rules = _rules.replace("svg.fig.wide{max-width:none;min-width:640px}", "")
_scoped = []
for rule in re.findall(r"([^{}]+)\{([^}]*)\}", _rules):
    sel, body = rule
    sels = ",".join(".tdoc " + s.strip() for s in sel.split(",") if s.strip())
    _scoped.append(f"{sels}{{{body}}}")
DOC_CSS = ".tdoc{" + _vars + "}" + "".join(_scoped) + \
    ".tdoc svg.fig{display:block;width:100%;height:auto}.tdoc svg text{font-family:var(--body)}"

# 1 title ----------------------------------------------------------------
radar = ('<svg class="radar" viewBox="0 0 520 520" aria-hidden="true">'
         + "".join(f'<circle cx="260" cy="260" r="{r}" />' for r in (62, 124, 186, 248))
         + '<line x1="12" y1="260" x2="508" y2="260"/><line x1="260" y1="12" x2="260" y2="508"/>'
           '<line class="sweep" x1="260" y1="260" x2="444" y2="94"/>'
           '<circle class="blip" cx="364" cy="186" r="8"/><circle class="blip" cx="124" cy="304" r="6"/>'
           '<circle class="blip" cx="290" cy="414" r="5"/><circle class="blip" cx="424" cy="354" r="4.5"/></svg>')
slide(f'''{radar}
<div class="titleblock">
  <p class="eyebrow">Optimization 67731 · Mid-semester project · Topic 2: radar</p>
  <h1 class="big">Hiding a radar pulse in a crowded band</h1>
  <p class="sub">Phase-only waveform design: minimize x<sup>H</sup>Ax / N subject to |x<sub>n</sub>| = 1</p>
  <p class="who">Group [#] · [Member 1] · [Member 2] · [Member 3]</p>
  <p class="when">Interview, December 2026</p>
</div>''', dark=True,
      notes="Fill in the group number and names. One sentence: we choose the phases of a radar pulse so that it puts as "
            "little energy as possible where thousands of interferers sit, under a hard time limit on one CPU core.")

# 2 the problem (the only problem slide) ---------------------------------
types = table_html([["Type", "N", "Interferers", "Wanted", "What we found"],
                    ["A", "64", "16", "1", "SDP tight: certified optimum, all tie"],
                    ["B", "2048", "~4,000", "0", "dense band, iteration-limited"],
                    ["C", "2048", "~4,000", "16 (weak)", "behaves like B"],
                    ["D", "4096", "~8,000", "0", "fewest iterations per second"]], "tbl compact")
slide(f'''<div class="cols">
<div class="col" style="flex:1.05">
  <div class="card formula"><div class="eq">min&nbsp; f(x) = x<sup>H</sup>A x / N &nbsp;&nbsp; s.t. &nbsp;|x<sub>n</sub>| = 1</div>
  <p><b>A = Σ<sub>i</sub> c<sub>i</sub>c<sub>i</sub><sup>H</sup> − Σ<sub>j</sub> s<sub>j</sub>s<sub>j</sub><sup>H</sup></b>:
  energy on thousands of time-frequency bursts, minus the wanted signals. Only the phases are free.</p></div>
  <ol class="steps">
    <li>{num(1)}<div><b>Nonconvex</b>: the feasible set is a torus; NP-hard in general. Bound f ≥ λ<sub>min</sub>(A)</div></li>
    <li>{num(2)}<div><b>Big and fast</b>: N up to 4096, dense A; 4.5 s or 18 s on one core; one matvec 3–10 ms</div></li>
    <li>{num(3)}<div><b>Badly conditioned</b>: λ<sub>max</sub> ≈ 13 against useful curvatures 0.01–1</div></li>
  </ol>
</div>
<div class="col">{types}
  <div class="card soft"><p class="ref">What the literature says</p>
  <p><b>Soltanalian &amp; Stoica 2014:</b> unimodular QP; the power-method-like iteration is monotone MM (our baseline 2).</p>
  <p><b>De Maio et al. 2008, Aubry et al. 2014:</b> SDP relaxation + rank-one rounding; tight with few constraints,
  not with our N constraints and thousands of sources.</p>
  <p><b>Burer–Monteiro 2003, Boumal 2015:</b> low-rank SDP; S = A − Diag(y) ⪰ 0 certifies a global optimum.</p></div>
</div></div>''', title="The problem: choose only the phases",
      kicker="Hidden test: 24 instances (5 per type + 4 mixed), each at 5 s and 20 s; graded against the other groups",
      src="Interferer c<sub>i</sub>[n] = a<sub>i</sub>·exp(−((n−τ<sub>i</sub>)/L<sub>i</sub>)²/2)·exp(2πi(f<sub>i</sub>n + "
          "β<sub>i</sub>n²/2)), normalized so that random phases give f ≈ 1. Type A facts: E4 (1010 starts, dual certificate).",
      notes="Keep this to one minute. The three difficulties drive everything after: nonconvex → starts and basins matter; "
            "big and fast → every matvec counts; badly conditioned → the step size of plain gradient methods is wrong.")

# 3 the process -----------------------------------------------------------
tl = [("Baselines", "GD + Armijo, power MM", "the reference; both reimplemented in complex64", "D1, D11"),
      ("Stage 1", "Spectral start + GD", "+17–53% over GD from x0 on every B/C/D row", "D9, E2"),
      ("v0.1", "L-BFGS on the phases", "+17–48% over GD; best of 16 start × solver combos", "D15, E7, E8"),
      ("Idle time", "Multistart from other starts", "L-BFGS converges early: −2.1% / −3.4% (5 s / 20 s)", "D17, E10"),
      ("Small N", "SDR multistart", "when ≥ 100 solves fit; −6% on held-out small-N", "D19, E13, E14"),
      ("Escape", "Rank-2 relax-and-round", "+4.7% where it acts (20 s)", "D21, E16, E18b"),
      ("Input type", "Quiet-path starts on dominant/spot", "+9.5% / +6.1% on those inputs", "D22, E22")]
nodes = "".join(f'''<div class="tl-node{' now' if k == len(tl) - 1 else ''}"><div class="tl-dot">{k + 1}</div>
<p class="tl-stage">{a}</p><h3>{b}</h3><p>{c}</p><p class="ref">{d}</p></div>''' for k, (a, b, c, d) in enumerate(tl))
slide(f'''<div class="timeline-h">{nodes}</div>
<div class="cols" style="flex:0 0 auto;gap:20px">
 <div class="card soft" style="flex:1"><p><b>How each step was decided:</b> two solvers back to back on one machine,
 a decision rule written before the run, an A/A control (same code twice) to measure noise, and synthetic held-out
 instances so we do not tune to the 12 public ones.</p></div>
 <div class="card soft" style="flex:1"><p><b>Why the order:</b> B, C, D never converge, so we first made each matvec
 count (start, then solver); once L-BFGS converged with time to spare, the question became which basin, not how fast.</p></div>
</div>''', title="How we got to the solver",
      kicker="Seven steps, each kept only if it beat the previous default under a rule fixed in advance",
      src="Decision log D1–D22 and experiment log E1–E25 in work_process.md. Percentages: f relative to the previous step "
          "(negative = lower f = better), each on its own experiment's machine.",
      notes="This is the story slide; the next four slides open each step. Emphasize the method: timing noise is ±10–30%, "
            "so single runs cannot separate solvers; we used back-to-back pairs, A/A controls and pre-registered rules. "
            "E18 is the example: D21 first failed its rule because of same-code noise, the A/A arm in E18b fixed that.")

# 4 baselines ------------------------------------------------------------
cats = [i[:3] for i in INST[3:]]
ch5 = grouped_vbar(cats, [("GD (baseline 1)", C_GD, [bench[i]["short"]["gd"]["f"] for i in INST[3:]]),
                          ("Power method (baseline 2)", C_POW, [bench[i]["short"]["power"]["f"] for i in INST[3:]])],
                   640, 470, "Final f after 5 s, from x0 (lower is better)", "{:.3f}", 0.036, [0, 0.01, 0.02, 0.03])
slide(f'''<div class="cols">
<div class="col" style="flex:0.95">
  <div class="card formula"><div class="eq">phase((λI − A)x) = phase(x − Ax / λ)</div>
  <p>The power method (PMLI, Soltanalian &amp; Stoica) is a projected-gradient step with step size
  1/λ<sub>max</sub> ≈ 1/13, while the useful curvature is 0.01–1.</p></div>
  <ol class="steps">
   <li>{num(1)}<div><b>GD on the phases</b> θ, with ∇f = (2/N)·Im(x̄ ⊙ Ax) and Armijo backtracking: beats power on all
   9 B/C/D instances (<span class='nw'>4–25%</span> at 5 s)</div></li>
   <li>{num(2)}<div><b>Neither converges</b> on B/C/D in 20 s: still 7–10× above λ<sub>min</sub> and going down</div></li>
   <li>{num(3)}<div><b>Made fair and strong</b>: complex64 matvecs, a 1% λ<sub>max</sub> estimate (0.22 s, not 0.95 s on D)</div></li>
  </ol>
</div>
<div class="col chart">{ch5}</div></div>''',
      title="Where we started: the two baselines",
      kicker="Diagnosis: the problem is iteration-limited, so the lever is more value per matvec",
      src="bench.json: baselines v2, 1 thread, M4, 2026-11-20 (D11, B1). Gradient checked by finite differences (V1), MM "
          "monotonicity checked in float64 (V2).",
      notes="MM view: λI − A ⪰ 0 makes the step monotone, but the majorizer λmax·I is far too loose, so each step is "
            "tiny. GD estimates the step by backtracking and carries it over between iterations.")

# 5 starting points ------------------------------------------------------
st_rows = [["Start", "Idea (source)", "f(start) B_1", "End to end", "Verdict"],
           ["Chirp x0", "given starting point", "0.995", "reference", ("—", 'class="muted"')],
           ["Random phases", "no structure", "≈ 1", "same as x0 after 5 s of GD (R1)", ("✗", 'class="bad"')],
           ["Spectral", "phase of the bottom eigenvectors of A; LOBPCG in timed chunks", "0.21",
            "+17–53% over x0 (E2); best start in E8", ("✓ default", 'class="good"')],
           ["SDR", "rank-r Burer–Monteiro + Gaussian rounding (De Maio 2008)", "0.13", "loses to spectral on every row: "
            "4–20 iterations fit on D (E2, E3)", ("✗ as a start", 'class="bad"')],
           ["Quiet tone", "the single quietest frequency", "0.20", "L-BFGS stops early: 12% regret at 20 s (E8)",
            ("✗", 'class="bad"')],
           ["Quiet path", "dynamic programming through free time-frequency cells", "0.20",
            "9% regret on public; +31% on dominant inputs (E21b)", ("✓ dominant/spot", 'class="good"')],
           ["Portfolio", "all of the above, keep the best", "0.20", "4.0% / 2.5% regret vs 2.4% / 0.9% spectral (E8)",
            ("✗", 'class="bad"')],
           ["Wanted-signal", "phase of the wanted chirps s<sub>j</sub> (J > 0)", "—", "= A/A noise; spectral already "
            "covers them (E19)", ("✗", 'class="bad"')]]
slide(f'''<div class="cols"><div class="col" style="flex:2.55">{table_html(st_rows, "tbl starts")}</div>
<div class="col">
 <div class="tile wide"><div class="stat">5 s &gt; 60 s</div><p>5 s of GD from phase(v<sub>min</sub>) beat 60 s of GD
 from the chirp (R1, C_1)</p></div>
 <div class="tile wide"><p><b>A rough eigenvector is enough.</b> 20 LOBPCG iterations (0.36 s) give f = 0.225 against
 0.233 for the exact one (D5).</p></div>
 <div class="tile wide"><p><b>The start picks a basin.</b> f(start) does not predict the final f (Spearman −0.02), and
 it stops improving after ~1 s (E25).</p></div>
</div></div>''', title="Starting points we tried",
      kicker="Eight ways to start; the cheapest good one won, and a better f(start) did not mean a better end",
      src="f(start) on B_1 from E1 / V3. Regret = % above the best combination of each instance and run, averaged over "
          "B_1, C_1, D_1 (E8). The spectral start uses 35% of the budget (D12).",
      notes="Why spectral works: the bottom eigenvectors of A span the quiet subspace (about 10% of the eigenvalues are "
            "below 0.01); taking the phase projects onto the torus. Why SDR loses: its rounding is the best start, but "
            "the relaxation costs the time that the local solver needed. SDR came back later as a multistart at small N.")

# 6 local solvers --------------------------------------------------------
regret = [("GD from the chirp (baseline)", 68.5, 41.4), ("GD from spectral (stage 1)", 46.2, 17.6),
          ("Coordinate descent", 29.4, 10.5), ("CD, then L-BFGS", 11.9, 2.6), ("L-BFGS (chosen)", 2.4, 0.9)]


def regret_chart(w=620, h=380):
    l, r, t, b = 220, 50, 62, 10
    pw, ph = w - l - r, h - t - b
    vmax = 75
    bh = ph / len(regret)
    o = [svg_open(w, h, "regret"), '<text class="ct" x="0" y="18">Mean regret: % above the best combination (E8)</text>',
         '<rect x="0" y="32" width="14" height="14" rx="3" fill="var(--s-ours-1)"/><text class="lab" x="20" y="44">5 s run</text>',
         '<rect x="104" y="32" width="14" height="14" rx="3" fill="var(--s-ours-2)"/><text class="lab" x="124" y="44">20 s run</text>']
    for i, (name, a, b2) in enumerate(regret):
        y = t + i * bh + bh * 0.12
        hh = bh * 0.34
        o.append(f'<text class="lab" x="{l - 10}" y="{y + hh + 5:.1f}" text-anchor="end">{E(name)}</text>')
        for j, (v, col) in enumerate(((a, "var(--s-ours-1)"), (b2, "var(--s-ours-2)"))):
            yy = y + j * (hh + 2)
            bw = max(pw * v / vmax, 2)
            o.append(f'<rect x="{l}" y="{yy:.1f}" width="{bw:.1f}" height="{hh:.1f}" rx="3" fill="{col}">'
                     f'<title>{E(name)}: {v}%</title></rect>'
                     f'<text class="val" x="{l + bw + 6:.1f}" y="{yy + hh - 3:.1f}">{v}%</text>')
    o.append(f'<line class="axis" x1="{l}" x2="{l}" y1="{t}" y2="{t + ph}"/></svg>')
    return "".join(o)


solvers = [("GD + Armijo", "one step size for all directions; slow on a badly conditioned problem", "baseline"),
           ("Power method / MM", "majorizer λ<sub>max</sub>·I: always monotone, steps far too short", "baseline"),
           ("Gershgorin MM", "diagonal majorizer D ⪰ A: still monotone, but D/λ<sub>max</sub> ≈ 4–6 on B/C, so 5× "
                             "shorter steps", "V3 ✗"),
           ("Coordinate descent", "exact minimum per phase; a sweep costs 9–13 ms in Python vs 2.9 ms for a matvec",
            "E7, E8 ✗"),
           ("L-BFGS on θ", "learns curvature from the last 10 gradient pairs; memory 20–80 did not help (E17)",
            "E7, E8 ✓"),
           ("Precision", "complex64 matvecs are ~2× faster; float32 stalls L-BFGS early → finish in complex128 "
                         "(−1.35% / −0.82%)", "E9, E10 ✓")]
li = "".join(f'<li><div><b>{a}</b> <span class="ref2">{c}</span><br>{b}</div></li>' for a, b, c in solvers)
slide(f'''<div class="cols"><div class="col" style="flex:1.05"><ul class="plain">{li}</ul></div>
<div class="col chart">{regret_chart()}
<p class="small">All rows from the spectral start except the baseline; same 3 instances, both runs, 2 repeats, back to
back. L-BFGS wins both run lengths, so the solver does not branch on max_time (D15).</p></div></div>''',
      title="Local solvers we tried",
      kicker="The problem is badly conditioned, so the winner is the method that adapts to curvature: L-BFGS",
      src="E8: 16 combinations of start × main algorithm × start budget, B_1/C_1/D_1, 2 repeats (WIN-I5-120U). "
          "V3: correctness and cost checks of the v0.1 solvers.",
      notes="The gradient in θ is cheap: one matvec. L-BFGS needs no line search tuning beyond scipy's. The gain is "
            "largest where iterations are scarcest (D_1, 5 s: +47% over stage 1). Coordinate descent would be "
            "competitive in a compiled language; in Python the per-coordinate loop dominates.")

# 7 escaping local minima ------------------------------------------------
esc = [["Method", "Idea", "Result", ""],
       ["Random kicks", "x·e<sup>iσξ</sup>, re-polish (iterated local search)", "σ ≤ 0.3 rad falls back; σ = 1: −1.6 to "
        "−1.8% vs multistart (E10, E12)", ("✗", 'class="bad"')],
       ["Multistart", "L-BFGS from runner-up spectral, tone and path starts", "−3.4% at 20 s, better on 9/9 (E10)",
        ("✓ D17", 'class="good"')],
       ["Rank-2 lift", "step along the certificate eigenvector of S (Boumal)", "0.00% (E11); converged +4–21% but "
        "~40 s extra (E11b)", ("✗", 'class="bad"')],
       ["Guided kick", "kick the samples where the escape vector lives", "+0.89%, below blind multistart (E11)",
        ("✗", 'class="bad"')],
       ["Window LNS", "re-solve a window, keep the rest fixed", "0 windows accepted on 9 instances (E15)",
        ("✗", 'class="bad"')],
       ["Relax and round", "rank-2 relaxation from a random start, round, polish", "+3.7% vs multistart, but only with "
        "≥ 10 s left (E12)", ("~", 'class="muted"')],
       ["relax_spec", "same, warm-started from spectral candidates, 200 products", "+1.6% at 3 s, +2.5% at 6 s left "
        "(E16)", ("✓ D21", 'class="good"')],
       ["SDR multistart", "rank-16 Burer–Monteiro + many roundings, for small N", "removes seed dependence; −6% on "
        "held-out (E13, E14)", ("✓ D19", 'class="good"')]]
diag = [("Flat local minimum", "θ-Hessian positive definite at the stall point (E9b)"),
        ("Provably not global", "λ<sub>min</sub>(S) ≈ −0.05, S = A − Diag(y): 280–600 negative directions (V4)"),
        ("No small way out", "every window of up to N/4 samples is already certified optimal (E15)")]
dl = "".join(f'<li>{num(k + 1, "dark")}<div><b>{a}</b><br>{b}</div></li>' for k, (a, b) in enumerate(diag))
slide(f'''<div class="cols"><div class="col" style="flex:0.85"><p class="tcap">Diagnosis at the point where L-BFGS stops</p>
<ol class="steps">{dl}</ol>
<div class="card formula"><p><b>Lesson:</b> leaving x* locally fails; landing in a new basin works. The certificate's
escape is really a good restart from a relaxed point.</p></div></div>
<div class="col" style="flex:1.6">{table_html(esc, "tbl esc")}</div></div>''',
      title="Escaping local minima: what we tried",
      kicker="After about 1 s L-BFGS has converged; the rest of the budget is about finding a better basin",
      src="Percentages: change in f against the stage named (negative = better for kicks/multistart rows vs no exploration; "
          "positive gains for relax rows vs multistart). E11–E16 on public + synthetic held-out instances.",
      notes="Boumal's Cor. 3.10: if S has a negative eigenvalue, the rank-2 lift along it is a strict descent direction. "
            "E11b showed the theory holds; E11 failed because the rank-2 descent was not converged and only the best "
            "rounding was polished. Because the relaxation is so loose, a point that really descends is far from x*: "
            "relax_rand from a random start did as well as from the lift (E12).")

# 8 regimes and input types ---------------------------------------------
def fig(key, cap):
    return f'<figure class="tfig"><div class="tdoc">{FIG[key]}</div><figcaption>{cap}</figcaption></figure>'


slide(f'''<div class="cols" style="gap:24px">
<div class="col" style="flex:1.55;gap:8px">
 <div class="figrow">{fig("barrage_tf", "<b>Barrage</b> (public B/C/D): energy everywhere")}
 {fig("spot_tf", "<b>Spot</b>: a few strong tones")}{fig("dom_tf", "<b>Dominant</b>: a handful of sources")}</div>
 <div class="figrow">{fig("barrage_eig", "")}{fig("spot_eig", "")}{fig("dom_eig", "")}</div>
</div>
<div class="col" style="gap:10px">
 <div class="card soft tight"><p class="ref">Time regime (measured after the main L-BFGS)</p>
 <p>≥ 100 more solves fit → SDR multistart (small N) · ≥ 3 s left → relax_spec · else iteration-limited.</p></div>
 <div class="card soft tight"><p class="ref">Input type (from the source parameters, 0.1–0.3 ms)</p>
 <p>spread_f &lt; 0.6 → <b>spot</b>; n_eff &lt; 50 → <b>dominant</b> → add tone + quiet-path starts:
 <b>+9.5% / +6.1%</b> (E22). All 12 public instances sit far from both thresholds (plane below), so it never fires on them.</p></div>
 <figure class="tfig"><div class="tdoc plane">{FIG["plane"]}</div></figure>
</div></div>''',
      title="Adapting to the instance: time regime and input type",
      kicker="The 4 hidden mixed instances are unknown, so the solver measures the instance instead of reading param.kind",
      src="Left: interference energy over time × frequency, and the eigenvalues of A (N = 512 illustrations). Right: n_eff vs "
          "spread_f with the thresholds. From docs/input_types_illustrated.html (E21–E22).",
      notes="Features: e_i = a_i²·min(L_i, N) per source; spread_f = entropy of energy over 64 frequency bins; n_eff = "
            "(Σe)²/Σe². Thresholds were set from definitions and measured gaps, not tuned (E23 checks sensitivity). On "
            "dominant inputs λmax is ~600 vs 14, the problem is iteration-limited even at N = 2048, and the quiet path "
            "routes the pulse around the strong tones directly.")

# 9 final solver ---------------------------------------------------------
stages = [("0", "Read the input", ["Source-parameter features → input label (spot / dominant / barrage …).",
                                   "Spot or dominant → add tone + quiet-path starts (D22)."]),
          ("1", "Spectral start", ["Bottom eigenvectors of A by LOBPCG in timed chunks, 35% of the budget.",
                                   "Best of phase(v), random mixes, x0, by one block product."]),
          ("2", "L-BFGS on the phases", ["θ ∈ ℝ<sup>N</sup>, ∇f = (2/N)·Im(x̄ ⊙ Ax), memory 10.",
                                         "complex64; finish in complex128 when float32 stalls."]),
          ("3", "Use the time left", ["≥ 100 solves fit → multistart, then SDR multistart.",
                                      "≥ 3 s left → relax_spec (rank-2, round, polish).",
                                      "Else → L-BFGS from the runner-up starts."])]
stg = '<span class="arrow">→</span>'.join(
    f'<div class="stage{" last" if k == 3 else ""}"><div class="sh">{num(n, "dark" if k == 3 else "")}<h3>{h}</h3></div>'
    + "".join(f"<p>{x}</p>" for x in lines) + "</div>" for k, (n, h, lines) in enumerate(stages))
slide(f'''<div class="pipe">{stg}</div>
<div class="banner">Always: keep the best point seen, return by 0.9·max_time, fall back to x0 on any error. Same code
for the 5 s and the 20 s run; the time left decides. Never reads param.kind.</div>''',
      title="Our final solver",
      kicker="Model v0.1.1: D22 (input type) on D21 (relax_spec) on D19 (multistart + SDR multistart)",
      src="code/model_v0_1_1/solver_v011.py → regime.run_regime(after='d21', regime_map=REGIME_MAP_E22). Official grader "
          "on all 12 public instances: all 24 runs ok (v011_d22_grader_check.log).",
      notes="Walk through one 20 s run on B_1: ~5 s spectral start, ~1 s L-BFGS, then ~12 s of relax_spec rounds. On D "
            "the main L-BFGS takes most of the time, so stage 3 is short. On type A (N = 64) hundreds of solves fit, so "
            "stage 3 is SDR multistart, and the certified optimum is reached in milliseconds.")

# 10 results: objective vs time (to fill) ---------------------------------
frames = "".join(f'<div class="frame-ph"><p class="ph-t">{i} · {r}</p><p class="ph-b">chart to add</p></div>'
                 for r in ("5 s run", "20 s run") for i in ("B_1", "C_1", "D_1"))
legend = "".join(f'<span class="lg"><i style="background:{c}"></i>{n}</span>' for n, c in
                 (("Ours (v0.1.1)", C_OURS), ("GD baseline", C_GD), ("Power baseline", C_POW)))
slide(f'''<div class="legend">{legend}<span class="lg muted">best-so-far f against time, log scale</span></div>
<div class="grid3 ph">{frames}</div>
<div class="todo"><b>TO FILL:</b> run ours + GD + power back to back on one machine (bench.py with histories, all 12
instances), then put the curves here.</div>''',
      title="Results: objective against time",
      kicker="Our solver and both baselines on the public instances, same machine, same session",
      src="[machine, date, threads]",
      notes="Placeholder. Expected story from earlier versions (E7): the spectral start alone drops f from ~1 to ~0.2, "
            "L-BFGS then reaches in about a second what GD does not reach in 20 s.")

# 11 results: values, time, memory (to fill) -----------------------------
rows = [[("Instance", 'rowspan="2"'), ("5 s run", 'colspan="4"'), ("20 s run", 'colspan="4"')],
        ["GD", "Power", "Ours", "Gain", "GD", "Power", "Ours", "Gain"]]
for inst in INST:
    rows.append([inst[:3]] + ["&nbsp;"] * 8)
slide(f'''<div class="cols"><div class="col" style="flex:2.3">{table_html(rows, "tbl results", head_rows=2)}</div>
<div class="col">
 <div class="frame-ph tall"><p class="ph-t">Time</p><p class="ph-b">return times per type (limit 5 s / 20 s) and where
 the budget goes</p></div>
 <div class="frame-ph tall"><p class="ph-t">Memory</p><p class="ph-b">peak memory per type, ours vs baselines</p></div>
</div></div>
<div class="todo"><b>TO FILL:</b> final f from the official grader (test_solver.py), all 12 instances, ours and both
baselines on one machine; gain = improvement over the better baseline.</div>''',
      title="Results: final values, time and memory",
      kicker="Official grader, all 12 public instances, both runs",
      src="[machine, date, threads]",
      notes="Placeholder. Known so far (different machines, so not for quoting): all 24 official runs ok; returns "
            "4.22–4.51 s and 17.95–18.02 s; peak memory 71 MB (A), ~397 MB (B, C), 1362 MB (D), the D peak set by "
            "loading the instance.")

# 12 what did not work ---------------------------------------------------
fails = [("Better starts by relaxation", "SDR gives the best f(start), yet loses end to end: the relaxation eats the "
                                         "time the local solver needs.", "E1–E3"),
         ("Smarter monotone steps", "Gershgorin MM and coordinate descent are safe but slow: 5× shorter steps, or "
                                    "Python loops.", "V3, E8"),
         ("Local escapes", "Rank-2 lift, guided kicks, small random kicks, window LNS: x* is optimal in every small "
                           "neighbourhood.", "E10, E11, E15"),
         ("Tuning knobs", "L-BFGS memory 20–80, a start cap, wanted-signal starts, sweep rounding: none passed its "
                          "rule.", "E13, E17, E19, E20"),
         ("Off-the-shelf eigensolvers", "eigsh(SA) and shift-invert over 10 min at N = 4096; LOBPCG overshot its "
                                        "budget by up to 80×.", "O1, D10"),
         ("Trusting single runs", "Machine speed varied 2–4× over minutes, and a laptop went to standby mid-run.",
          "E2b, E8, E18")]
fc = "".join(f'<div class="card soft fail"><h3>{a}</h3><p>{b}</p><p class="ref">{c}</p></div>' for a, b, c in fails)
slide(f'''<div class="grid3 fails">{fc}</div>
<div class="banner">What we learned: make every matvec count first, then spend the spare time on new basins, and decide
only from back-to-back pairs with a rule written in advance.</div>''', title="What did not work, and what we learned",
      kicker="Most dead ends are closed for a structural reason, not for lack of tuning",
      src="Details and numbers: work_process.md §3 (experiment log) and NOTES.md → “Tested directions”.",
      notes="Interview prompts: the most surprising finding was that a better start (SDR) gave a worse result, and that "
            "the certificate's escape direction led back to the same basin. Instance properties that changed decisions: "
            "time per local solve (N), wanted-signal strength, and the number of effective sources.")

# 13 AI tools ------------------------------------------------------------
ai = table_html([["Member", "Tool and model", "Used for"],
                 ["elalgil", "Claude Code (Claude Opus 5.5)", "baseline review and literature lookup; stage 1, models v0.1, "
                  "v0.2 and v0.1.1; experiments E1–E8, E11/E11b, E12, E17–E22; docs and agent rules"],
                 ["eytanezer", "Claude Code (Claude Opus 5.5)", "baselines, benchmark and plotting harness, instance "
                  "statistics; E9, E10, E13–E16 (regimes, held-out set, window LNS, relax_spec)"],
                 ["leeronmohaban", "Claude Code (Claude Opus 5.5)", "independent stall check with the Hessian (E9b); "
                  "start-budget experiment (E25); reviewing E8/E10; these slides"]], "tbl ai")
slide(f'''{ai}<p class="line"><b>How we used it:</b> ideas, code, experiment scripts and write-ups, always reviewed by a
member. Every decision and experiment is logged with its evidence in work_process.md, so each of us can reproduce and
explain it.</p>''', title="AI tools we used",
      kicker="Extra slide (not counted in the 12). Every member can explain every method and result",
      src="Source: work_process.md §6. Replace user names with real names if required.",
      notes="The handout asks which tools and models, free or paid, and for what.")
ms = ml = n_better = 0
gains = {"short": [], "long": []}
