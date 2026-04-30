"""
benchmark.py — compare wall-clock time: C++ engine vs pure numpy baseline
"""
import sys
import time
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import mc_engine


# ── Pure numpy reference (naive MC only) ──────────────────────────────────────
def numpy_naive_mc(S0, r, sigma, T, dt, n, K, seed=42):
    rng = np.random.default_rng(seed)
    M   = int(round(T / dt))
    mu  = (r - 0.5 * sigma**2) * dt
    vol = sigma * np.sqrt(dt)

    Z    = rng.standard_normal((n, M))
    logS = np.log(S0) + np.cumsum(mu + vol * Z, axis=1)
    S    = np.exp(logS)
    avg  = S.mean(axis=1)
    payoffs = np.maximum(avg - K, 0.0)
    disc = np.exp(-r * T)
    est  = disc * payoffs.mean()
    hw   = disc * 1.96 * payoffs.std(ddof=1) / np.sqrt(n)
    return est, hw


def bench(fn, label, reps=5, **kwargs):
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn(**kwargs)
        times.append(time.perf_counter() - t0)
    mean_t = np.mean(times)
    print(f"  {label:<40s}  {mean_t*1000:7.1f} ms  (×{reps} reps)")
    return mean_t


if __name__ == "__main__":
    KW = dict(S0=1.0, r=0.01, sigma=0.2, T=1.0, dt=0.01, n=100_000, K=1.0, seed=42)
    print("Benchmark  n=100 000  K=1.0  (5 reps each)\n")

    # numpy baseline
    t_np = bench(numpy_naive_mc, "NumPy naive MC", **KW)

    # C++ estimators
    def cpp_naive(**kw):
        p = mc_engine.Params()
        for k, v in kw.items():
            setattr(p, k, v)
        mc_engine.naive_mc(p)

    def cpp_anti(**kw):
        p = mc_engine.Params()
        for k, v in kw.items():
            setattr(p, k, v)
        mc_engine.antithetic_mc(p)

    def cpp_cv(**kw):
        p = mc_engine.Params()
        for k, v in kw.items():
            setattr(p, k, v)
        mc_engine.control_variate_mc(p)

    t_cpp  = bench(cpp_naive, "C++ naive MC",            **KW)
    t_anti = bench(cpp_anti,  "C++ antithetic variates", **KW)
    t_cv   = bench(cpp_cv,    "C++ control variate",     **KW)

    print(f"\nSpeedup C++/NumPy (naive)  : {t_np/t_cpp:.1f}×")
    print(f"Overhead antithetic vs naive: {t_anti/t_cpp:.2f}×")
    print(f"Overhead control variate:     {t_cv/t_cpp:.2f}×")
