# Mid-Semester Project — Optimization 67731, 2026–27
The Hebrew University of Jerusalem, School of Computer Science and Engineering

## 1. Introduction
There are four optimization problems from real applications, each with a precise mathematical formulation. Each group works on one of them, builds the best solver it can for it, and then has to show that its solver is the best: that it beats the baselines, and why.

- Groups of **exactly three** students, no exceptions. Find partners in the Moodle forum "Project – finding partners" and register in Moodle ("Project – group registration"). Each group in the list has a fixed topic (written in its name), with 10 groups per topic. Your group's topic is your project's topic.
- A **solver** is a program that receives an instance and returns a good solution within a fixed time limit. It is tested on **new, unseen instances**.
- The objective and constraints are fixed and may not be changed. The method is entirely yours, and original approaches are encouraged. Instances can behave very differently, so a good solver adapts to the instance in front of it.
- Each topic has two baseline methods. They are only a starting point and far from the best possible; you are expected to do clearly better.

## 2. How your solver is tested

### What you get
For your topic, a small Python package (in Moodle) with:
- data for **12 public instances** (3 of each type);
- the functions `objective(x, param)` and `project(x, param)`;
- the **grading test script**, so you can run it yourselves.

The values reached by the course's solvers, and the best known values, are **not** published. Implement the baselines yourselves, compare against them, and explore how far you can get.

### What you write
Every instance is the same problem with different data `param`:

$$\min_{x \in C} f(x, \text{param})$$

`C` is simple: in Topics 1, 3 and 4 it is a box (Topic 1 also has a limit on sums). In Topic 2, every entry of x is a complex number of modulus 1.

```python
def solver(param, max_time):
    ...          # your method
    return x
```

- `objective(x, param)` gives f, and `project(x, param)` is the projection onto C. `param` also contains a starting point `x0`.
- Derivatives are up to you: derive them by hand, approximate them numerically, or use autodiff.
- The returned x is projected onto C, and its objective is computed.

### What we do
- **24 hidden instances**: 5 new instances of each of the 4 types, plus 4 that combine types.
- Each instance is run twice on one computer: a **short run (5 s)** and a **long run (20 s)**. `max_time` is passed in, so you may use a different method per run.
- Time is measured from the call until the function returns. Loading the data does not count.

### How it is scored
- In each run, on each hidden instance, your objective value is compared with the other groups on your topic and with the course's implementation of the baselines. **Lower is better.** Values that are practically equal count as equal.
- **Only the value counts, not the time.** Returning after 10 s gives no advantage over using all 20 s, so use the time you have.
- A solver that fails, or doesn't return within `max_time`, gets **nothing** on that instance.

### Rules
- Every method you compare gets the **same time limit** per instance, including all work on that instance (starting point, restarts, and so on).
- Every solution is judged on the **original objective and constraints**. Inside your method you may use anything, such as a surrogate, a penalty or a relaxation.
- Any Python library is allowed (NumPy, SciPy, PyTorch, JAX, including autodiff). `x` may be a NumPy array or a PyTorch tensor.
- Grading runs on a **CPU** (the same one for all groups), so don't rely on a GPU.
- A generic optimization package may be a baseline or **one part** of your solver, but **not the whole solver**.

### AI tools
Allowed in every part of the project. Add **one extra slide** at the end (it doesn't count toward the 12) stating which tools and models you used, free or paid, and for what (ideas, code, experiments, slides). This is taken into account in the interview. **Every member must be able to explain what was done.**

## 3. What you submit
1. **Code**: the solver plus the code that reproduces your experiments (scripts or a notebook).
2. **Slides** (PDF, **up to 12**), presented in the interview. They cover:
   - the problem and what the literature says;
   - what you found;
   - your solver and your own idea;
   - results on the public instances (**objective vs. time**, for your solver and the baselines);
   - the time and memory your solver uses;
   - what didn't work.

How you tell the story is up to you.

### How to submit
One member submits for the group in the Moodle box "Project – submission", before the deadline. Submit one zip named `project_<group>_<topic>.zip` (e.g. `project_7_wireless.zip`), where `<topic>` ∈ {`wireless`, `radar`, `psse`, `localization`}. The zip contains:
- `solver.py` with the function `solver`, plus any Python files it imports. Inside your topic's package, `python test_solver.py solver.py` **must run without changes**; this is how it is graded.
- `requirements.txt`: libraries needed beyond NumPy and SciPy, **with versions**.
- the code that reproduces your experiments;
- `slides.pdf`.

**Do not include the package or the instances.** A submission in another format may lose points.

## 4. Schedule and evaluation
- **Opens:** Thursday, 19 November 2026, 10:00.
- **Deadline:** Sunday, 6 December 2026, 23:00 (register the group and submit).

### Evaluation
- **20%: solver quality** (10% short run, 10% long run), relative to the others.
- **80%: understanding**: why the problem is hard, what your experiments showed, how your solver works, and why it beats the baselines. This is assessed in an **interview** on your slides and code, and it is the main part of the grade.
- A well-reasoned method without the best values can still get a high grade. The best values without the ability to explain them will not.
- Interview times will be published later.
- Be ready to answer:
  - Which finding surprised you most?
  - Which properties of an instance changed your solver's decision?
  - When did your solver lose to a baseline, and why?

**Bonus:** the 5 best projects present in class and receive bonus points.

---

## Topic 1: Power allocation in wireless networks (`wireless`)

**Story.** Many transmitter–receiver pairs (links) share the same frequency channels, as in cellular and Wi-Fi networks. Raising one transmitter's power raises its own data rate but adds interference at every other receiver. All powers must be chosen together.

**Problem.** K links, F channels. Choose the powers $p_{kf} \ge 0$ (link k, channel f) to maximize the weighted sum rate, written as a minimization:

$$
\min_{p}\; -\sum_{k=1}^{K}\sum_{f=1}^{F} w_k \log\!\left(1 + \frac{g_{kkf}\,p_{kf}}{\sigma_{kf}^2 + \sum_{j\ne k} g_{kjf}\,p_{jf}}\right)
\quad\text{s.t.}\quad 0 \le p_{kf} \le \bar p_{kf},\;\; \sum_f p_{kf} \le P_k .
$$

$g_{kjf}$ is the gain from transmitter j to receiver k on channel f, $\sigma_{kf}^2$ is the noise, $w_k$ are the weights, and $\bar p_{kf}, P_k$ are the power limits. In general the problem is **nonconvex**.

| Type | Description | Example |
|---|---|---|
| A | Small, no interference | K=8, F=8 |
| B | Many links, strong local interference, very little noise | K=128, F=16; each receiver hears 8–12 interferers as strong as its signal; signal ≈ 10⁵ × noise |
| C | Very many links, local interference, very little noise | K=224, F=32; 4–8 strong interferers; signal ≈ 10⁵ × noise |
| D | Few channels, very many links, very little noise | K=224, F=8; many links per channel; 8–16 strong interferers; signal ≈ 10⁵ × noise |

**Return:** p, a K×F array. It is projected onto the power limits and the weighted sum rate is computed. **x0:** equal power on all channels, within the limits.

**Baselines:** projected gradient descent with backtracking; WMMSE (weighted minimum mean-square error).

**To think about:** What happens in much larger networks (>500 links)? Can a short trial run, costing a few percent of the time limit, predict which method will win?

**References:** Shi, Razaviyayn, Luo, He, *An iteratively weighted MMSE approach to distributed sum-utility maximization for a MIMO interfering broadcast channel*, IEEE TSP 2011 · Shen, Yu, *Fractional programming for communication systems, Part I*, IEEE TSP 2018 · Luo, Zhang, *Dynamic spectrum management: complexity and duality*, IEEE JSTSP 2008.

---

## Topic 2: Radar waveform design under interference (`radar`)

**Story.** A radar transmits a short pulse and listens for its echo. Other transmitters share the band: some sit on a narrow range of frequencies for a long time, others send short bursts. The pulse should put as little energy as possible where the interference is. The amplifier works at full power, so every sample's magnitude is fixed and **only its phase can be chosen**.

**Problem.** The pulse is $x \in \mathbb{C}^N$. The instance gives M Hermitian matrices $A_1,\dots,A_M \in \mathbb{C}^{N\times N}$:

$$
\min_{x\in\mathbb{C}^N}\; \frac{1}{N}\sum_{i=1}^{M} x^H A_i x \quad\text{s.t.}\quad |x_n| = 1,\; n=1,\dots,N.
$$

- An interference source $c_i$ gives $A_i = c_i c_i^H$ (PSD), and $x^H A_i x = |c_i^H x|^2$ is the energy the pulse puts on it.
- In some types, wanted signals $s_i$ (which the pulse should resemble) give $A_i = -s_i s_i^H$ (NSD). So $A = \sum_i A_i$ may have negative eigenvalues.
- Every term is quadratic, but the constraint is **not convex**.

| Type | Description | Example |
|---|---|---|
| A | Short pulse, one wanted signal | N=64; 16 interference sources + 1 wanted signal |
| B | Crowded band | N=2048; ~4,000 interference sources (long tones, short bursts, chirps); all $A_i$ PSD |
| C | Crowded band, wanted signals | N=2048; ~4,000 interference sources + 16 wanted signals; $\sum A_i$ has negative eigenvalues |
| D | Long pulse, crowded band | N=4096; ~8,000 interference sources; all $A_i$ PSD |

**Return:** the vector x. It is projected (each entry divided by its modulus) and the objective is computed. **x0:** a linear chirp, the classical radar pulse.

**Baselines:** gradient descent on the phases with backtracking; the power-method-like iteration $x \leftarrow \text{phase}\big((\lambda I - A)x\big)$, where $A=\sum_i A_i$, λ is its largest eigenvalue, and $\text{phase}(y)_n = y_n/|y_n|$. This iteration never increases the objective.

**To think about:** Replacing $xx^H$ by a PSD matrix X with $X_{nn}=1$ gives a convex SDP relaxation. When is its solution rank one, and what can be done when it isn't? It has N² unknowns: how can it be used when N is in the thousands and the time limit is seconds?

**References:** De Maio, De Nicola, Huang, Zhang, Farina, *Code design to optimize radar detection performance under accuracy and similarity constraints*, IEEE TSP 2008 · Soltanalian, Stoica, *Designing unimodular codes via quadratic optimization*, IEEE TSP 2014 · Aubry, De Maio, Piezzo, Farina, *Radar waveform design in a spectrally crowded environment via nonconvex quadratic optimization*, IEEE TAES 2014.

---

## Topic 3: Power-system state estimation (`psse`)

**Story.** Grid operators must know the voltage (magnitude and phase angle) at every bus, every few seconds. Meters measure voltages, the power injected at buses, and line flows. All measurements are noisy, and many grids have only a few meters. The voltages are estimated by fitting them to the measurements.

**Problem.** The unknowns are $x = (\theta_2,\dots,\theta_n, V_1,\dots,V_n)$, with $\theta_1 = 0$ as the reference. Measurement i is $z_i \approx h_i(x)$ with noise level $\sigma_i$:

$$
\min_x\; \frac{1}{2m}\sum_{i=1}^{m}\left(\frac{z_i - h_i(x)}{\sigma_i}\right)^2 \quad\text{s.t.}\quad 0.7 \le V_i \le 1.3,\; i=1,\dots,n.
$$

The $h_i$ come from grid physics. For example, the power injected at bus i is $V_i\sum_j V_j\big(G_{ij}\cos(\theta_i-\theta_j) + B_{ij}\sin(\theta_i-\theta_j)\big)$. The package provides **h(x) and its Jacobian** as Python functions, so no power-systems knowledge is needed. In every instance the meters determine the state, at least locally.

| Type | Description | Example |
|---|---|---|
| A | Many meters | 57–118 buses; ~2 measurements per unknown |
| B | Large grid, few meters | 1,354 buses; ~1.45 measurements per unknown, placed so they barely determine the state |
| C | Very large grid, few meters | 2,869 buses; ~1.45 measurements per unknown, placed the same way |
| D | Large grid, few meters, heavy load | 1,354–1,888 buses; meters as in B; loads close to the grid's maximum |

**Return:** the vector x. Each $V_i$ is clipped to [0.7, 1.3] (angles are free) and the objective is computed. **x0:** flat start, $V_i = 1$, $\theta_i = 0$.

**Baselines:** Gauss–Newton from the flat start; Levenberg–Marquardt (damped Gauss–Newton). Both are projected onto the limits after every step. On the large grids (B, C, D) both end **very far** from the best values.

**To think about:** As the meters become fewer, the measurements barely determine the state. How does this show up in the methods' behaviour, and what keeps a solver fast and reliable on grids with thousands of buses and a time limit of seconds?

**References:** Schweppe, Wildes, *Power system static-state estimation, Part I: Exact model*, IEEE Trans. PAS 1970 · Abur, Expósito, *Power System State Estimation: Theory and Implementation*, Marcel Dekker 2004 · Thurner et al., *pandapower*, IEEE Trans. Power Systems 2018.

---

## Topic 4: Sensor-network localization (`localization`)

**Story.** Cheap sensors (indoor positioning, IoT, robot swarms) measure their distances to nearby sensors and to a few anchors with known positions. The positions of all sensors must be recovered from these distances alone.

**Problem.** Sensor i has an unknown position $x_i$ in the plane (q = 2). Anchors $i \in \mathcal{A}$ have known positions $a_i$. For the pairs $(i,j) \in E$, the distance $d_{ij}$ was measured:

$$
\min_{\{x_i\}}\; \frac{1}{|E|}\sum_{(i,j)\in E} \rho\big(\|x_i - x_j\|_2 - d_{ij}\big)
\quad\text{s.t.}\quad x_i \in [0,1]^q\ (i\notin\mathcal{A}),\;\; x_i = a_i\ (i\in\mathcal{A}),
$$

where $\rho(t) = t^2/2$, or the Huber loss ($t^2/2$ for $|t|\le\delta$, else $\delta|t| - \delta^2/2$), as the instance specifies. The problem is **nonconvex**. Every test network is rigid: the distances determine the positions, at least locally.

| Type | Description | Example |
|---|---|---|
| A | Small, well anchored | 64 nodes in 2D; ~12 neighbors each; 4 spread-out anchors; 1% noise; squared loss |
| B | Large, narrow strip, many wrong distances | 1,500 nodes in a strip 10× longer than wide; 4 anchors on its middle line; 13–16 neighbors; 3% noise; **30% wrong distances**; Huber |
| C | Very large, U-shaped region, many wrong distances | 2,500 nodes filling a U around a hole; 12 anchors; 12–17 neighbors; 3% noise; **30% wrong**; Huber |
| D | Large, very many wrong distances | 1,500 nodes in the unit square; 8 anchors; 12–17 neighbors; 3% noise; **40% wrong**; Huber |

**Return:** the positions, an n×q array. It is projected onto the box, the anchors are put in place, and the objective is computed. **x0:** random positions in the box, with the anchors in place.

**Baselines:** projected gradient descent started from classical MDS; Levenberg–Marquardt (damped Gauss–Newton).

**To think about:** What happens with 5,000 sensors in a region with several holes, and with wrong distances? Which properties of the network predict that a local method will fail, and how can a solver recover?

**References:** Biswas, Ye, *Semidefinite programming for ad hoc wireless sensor network localization*, IPSN 2004 · So, Ye, *Theory of semidefinite programming for sensor network localization*, Math. Programming 2007 · Patwari et al., *Locating the nodes*, IEEE Signal Processing Magazine 2005.
