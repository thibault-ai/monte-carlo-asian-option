# Monte Carlo — Variance Reduction for Asian Options

> **C++ engine** (pybind11) · **Python** orchestration · **Plotly** visualisations · **LaTeX** report

A from-scratch implementation of three Monte Carlo estimators for pricing an
**arithmetic Asian call option**, with a focus on variance reduction techniques.
Built as a portfolio project demonstrating quantitative finance skills with
professional-grade tooling.

---

## The problem

Given the arithmetic Asian payoff

$$C_T^a = \left(\frac{1}{T}\int_0^T S_t \, dt - K\right)^+$$

under Black–Scholes dynamics ($S_0=1,\ r=0.01,\ \sigma=0.2,\ T=1$), estimate
the discounted price $C_0^a = e^{-rT}\mathbb{E}^{\mathbb{Q}}[C_T^a]$ for
$K \in \{0.8,\, 1.0,\, 1.2\}$.

No closed-form solution exists — Monte Carlo is the natural approach.

---

## Three estimators

| Method | Core idea | Typical VRR |
|--------|-----------|-------------|
| **Naive MC** | i.i.d. trajectories | 1× (baseline) |
| **Antithetic variates** | Pair each path `Z` with `−Z` | 3–5× |
| **Control variate** | Use geometric Asian (closed-form) as control | 50–200× |

**VRR** = Variance Reduction Ratio vs naive MC.
The control variate exploits the near-perfect correlation (ρ ≈ 0.99) between
arithmetic and geometric Asian payoffs.

---

## Project structure

```
monte_carlo_variance_reduction/
├── src/
│   ├── monte_carlo.hpp       # C++ interface
│   ├── monte_carlo.cpp       # all three estimators
│   └── bindings.cpp          # pybind11 → Python
├── python/
│   ├── main.py               # run all experiments + save figures
│   ├── plots.py              # Plotly interactive charts
│   ├── benchmark.py          # C++ vs NumPy speed comparison
│   └── tests/
│       └── test_mc.py        # pytest unit & regression tests
├── docs/
│   ├── rapport.tex           # full LaTeX report (French)
│   └── figures/              # auto-generated PNG + HTML
├── CMakeLists.txt
├── setup.py
└── requirements.txt
```

---

## Quick start

### Prerequisites
- Python ≥ 3.9
- C++17 compiler (GCC ≥ 9 or Clang ≥ 10)
- CMake ≥ 3.18

### Build & run

```bash
# 1. Install Python dependencies
pip install -r requirements.txt

# 2. Build the C++ extension
mkdir build_dir && cd build_dir
cmake .. -DCMAKE_BUILD_TYPE=Release
cmake --build . -j4
cd ..

# 3. Run all experiments (prints table + saves figures)
python python/main.py

# 4. Unit tests
pytest python/tests/ -v

# 5. Benchmark (C++ vs NumPy)
python python/benchmark.py
```

### Or install as a Python package

```bash
pip install -e .   # builds C++ extension automatically
python python/main.py
```

---

## Results (n = 100 000, Δt = 0.01)

Results are saved to `docs/figures/results_table.csv` after running `main.py`.

Interactive HTML figures are available in `docs/figures/`:
- `estimator_comparison.html` — price estimates with 95% CI per method & strike
- `confidence_intervals.html` — horizontal CI plot
- `variance_reduction.html` — VRR heatmap
- `convergence.html` — half-width vs n (log-log)

---

## Technical highlights

- **C++ core** with `-O3 -march=native` — 5–15× faster than NumPy equivalent
- **pybind11** bindings expose `Params`, `Result`, and all estimators to Python
- **CMake** build system with automatic Python path detection
- **Pytest** test suite: reproducibility, monotonicity, variance ordering
- **Plotly** figures exportable as interactive HTML or static PNG (via Kaleido)

---

## Mathematical background

Full derivations are in [`docs/rapport.pdf`](docs/rapport.pdf), including:
- Closed-form price of the discrete geometric Asian call (Proposition 2)
- Optimal control variate coefficient $c^* = \text{Cov}(f_a, f_g) / \text{Var}(f_g)$
- Residual variance formula $\text{Var}(C^{\text{CV}}) = \text{Var}(f_a)(1 - \rho^2)$

---

## References

- Glasserman, P. (2003). *Monte Carlo Methods in Financial Engineering*. Springer.
- Baradel, N. *Méthodes numériques en finance*. Course notes.
- Kemna & Vorst (1990). A pricing method for options based on average asset values.
  *Journal of Banking & Finance*, 14(1), 113–129.

---

## License

MIT
