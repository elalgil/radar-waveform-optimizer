# Project: Radar waveform design under interference (Optimization 67731, 2026–27)

Mid-semester project, Topic 2 (`radar`). Group of 3. **Deadline: Sunday, 6 December 2026, 23:00.**

## Goal
Build the best solver you can for one optimization problem, and be able to explain why it beats the baselines. The solver is tested on **hidden instances** that you haven't seen. The objective and the constraints are fixed. The method is entirely yours, and original approaches are encouraged. Instances behave very differently, so a good solver adapts to the instance in front of it. The two baselines are only a starting point; you are expected to do clearly better.

## The problem
A radar transmits a short pulse and listens for its echo. Other transmitters share the band: some sit on a narrow range of frequencies for a long time, others send short bursts. The pulse should put as little energy as possible where the interference is. The amplifier works at full power, so every sample's magnitude is fixed and **only its phase can be chosen**.

$$
\min_{x\in\mathbb{C}^N}\; f(x) = \frac{1}{N}\sum_{i} x^H A_i x = \frac{x^H A x}{N}
\quad\text{s.t.}\quad |x_n| = 1,\; n=0,\dots,N-1.
$$

- **Interference source i:** $A_i = c_i c_i^H$ (PSD), and $x^H A_i x = |c_i^H x|^2$ is the energy the pulse puts on it.
  $c_i[n] = a_i \exp\!\big(-((n-\tau_i)/L_i)^2/2\big)\exp\!\big(2\pi i\,(f_i n + \beta_i n^2/2)\big)$, which is a burst localized in time and frequency, possibly chirped.
- **Wanted signal j** (some types only; the pulse should resemble it): $A_j = -s_j s_j^H$ (NSD), with $s_j[n] = b_j \exp\!\big(2\pi i\,(g_j n + \eta_j n^2/2)\big)$.
- $A = \sum_i c_i c_i^H - \sum_j s_j s_j^H$ is Hermitian. It is PSD when there are no wanted signals, and **may have negative eigenvalues** when there are.
- The interference is scaled so that $\sum_i \|c_i\|^2 = N$: a waveform with random phases has $f \approx 1$.
- Every term is quadratic, but the constraint is **not convex**.

### Instance types

| Type | Description | Size |
|---|---|---|
| A | Short pulse, one wanted signal | N=64; 16 interference sources + 1 wanted signal |
| B | Crowded band | N=2048; ~4,000 interference sources (long tones, short bursts, chirps); all $A_i$ PSD |
| C | Crowded band, wanted signals | N=2048; ~4,000 interference sources + 16 wanted signals; $A$ has negative eigenvalues |
| D | Long pulse, crowded band | N=4096; ~8,000 interference sources; all $A_i$ PSD |

### Baselines (implement them yourselves)
1. **Gradient descent on the phases** with backtracking.
2. **Power-method-like iteration**: $x \leftarrow \text{phase}\big((\lambda I - A)x\big)$, where λ is the largest eigenvalue of A and $\text{phase}(y)_n = y_n/|y_n|$. It never increases the objective.

### To think about (from the handout)
Replacing $xx^H$ by a PSD matrix X with $X_{nn}=1$ gives a convex SDP relaxation. When is its solution rank one, and what can be done when it isn't? It has N² unknowns: how can it be used when N is in the thousands and the time limit is seconds?

### References
- De Maio, De Nicola, Huang, Zhang, Farina, *Code design to optimize radar detection performance under accuracy and similarity constraints*, IEEE TSP 2008.
- Soltanalian, Stoica, *Designing unimodular codes via quadratic optimization*, IEEE TSP 2014.
- Aubry, De Maio, Piezzo, Farina, *Radar waveform design in a spectrally crowded environment via nonconvex quadratic optimization*, IEEE TAES 2014.

## The package
```
problem.py         load(path) -> param; objective(x, param); project(x, param)
public/            12 public instances: A_1.npz ... D_3.npz (3 per type)
test_solver.py     runs a solver exactly as in grading
example_solver.py  minimal solver showing the interface
common/            grading/runner code. DO NOT MODIFY.
```
Quick start:
```
python test_solver.py example_solver.py
python test_solver.py my_solver.py --only B_1.npz --run short
```

### `param` (from `load("public/A_1.npz")`)
- `param.A`: N×N complex Hermitian, **the full sum of all Aᵢ, precomputed at load time** (loading is not timed).
- `param.C`: N×K, column i is cᵢ. `param.S`: N×J, column j is sⱼ (J=0 in some types). The individual Aᵢ are not stored.
- `param.freq, tau, width, chirp, amp` (K each): fᵢ, τᵢ, Lᵢ, βᵢ, aᵢ.
- `param.s_freq, s_chirp, s_amp` (J each): gⱼ, ηⱼ, bⱼ.
- `param.N`, `param.K`, `param.J`, `param.kind` (instance type).
- `param.x0`: starting point, the linear chirp $x_0[n] = e^{i\pi n^2/N}$.

### Solver interface
```python
def solver(param, max_time):
    ...            # your method
    return x       # complex vector of length N (NumPy array or PyTorch tensor)
```
- **Projection:** every entry is divided by its modulus (an entry equal to 0 becomes 1). The returned x must have the right length and finite entries.
- Derivatives are up to you: by hand, numerical, or autodiff.

## How it is tested and scored
- **24 hidden instances:** 5 new instances of each type, plus 4 that combine types.
- Each instance is run twice, on **one CPU core**: a **short run (max_time = 5 s)** and a **long run (max_time = 20 s)**. The solver may use a different method in each run.
- Time runs from the call until the function returns. Loading the data doesn't count. Any work on the instance (eigenvalues, starting points, restarts) counts.
- **Return by about 0.9 × max_time.** A solver that fails, returns late, or returns something that can't be projected **gets nothing** on that instance.
- Your objective value is compared with the other groups on this topic and with the baselines. **Lower is better.** Values that are practically equal count as equal.
- **Only the value counts, not the time,** so use all the time you have.
- The reference values are not published. Compare against your own baseline implementations.

### Rules
- Every method you compare gets the same time limit per instance, including all setup.
- Solutions are judged on the original objective and constraint. Inside the method, anything goes (surrogates, penalties, relaxations).
- Any Python library is allowed (NumPy, SciPy, PyTorch, JAX). CPU only, no GPU.
- A generic optimization package may be a baseline or **one part** of the solver, but **not the whole solver**.

## Measured on one core (our own quick test, type D size)
- One `A @ x` (N=4096): ~20 ms. `A @ X` with 8 columns: ~40 ms, so batching starting points is cheap.
- Largest eigenvalue of A with `scipy.sparse.linalg.eigsh`: ~0.7 s. A full `eigh` is far too slow.
- That leaves roughly **200 iterations** in the 5-second run on type D, so make every iteration count.

## What to submit
One zip named `project_<group>_radar.zip`, uploaded by one member to the Moodle box "Project – submission":
- `solver.py` with `solver(param, max_time)` and any files it imports. Inside the package, `python test_solver.py solver.py` **must run without changes**.
- `requirements.txt`: libraries beyond NumPy and SciPy, **with versions**.
- The code that reproduces the experiments (scripts or a notebook).
- `slides.pdf`: **up to 12 slides**, plus **one extra slide** listing which AI tools and models were used, free or paid, and for what (ideas, code, experiments, slides).

**Do not include the package or the instances.**

### Slides must cover
- the problem and what the literature says about it;
- what you found;
- your solver and your own idea;
- results on the 12 public instances: **objective vs. time**, for your solver and both baselines;
- the time and memory your solver uses;
- what didn't work.

## Grading
- **20% solver quality:** 10% for the short run, 10% for the long run, relative to the other groups.
- **80% understanding**, assessed in an interview on the slides and the code: why the problem is hard, what the experiments showed, how the solver works, and why it beats the baselines. Every member must be able to explain everything.
- Be ready to answer:
  - Which finding surprised you most?
  - Which properties of an instance changed your solver's decisions?
  - When did your solver lose to a baseline, and why?
- The 5 best projects present in class for bonus points.

## Working notes for the coding assistant
- Explain each design choice, and keep a running `NOTES.md` with the decisions made, the experiments run, the results (numbers and plots), and what didn't work. It becomes the basis for the slides and the interview prep.
- Always keep the best feasible x found so far, and check the clock inside every loop.
