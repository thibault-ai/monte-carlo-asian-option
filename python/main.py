"""
main.py — Monte Carlo variance reduction for arithmetic Asian call option
==========================================================================
Runs three estimators (naive, antithetic, control variate) for K ∈ {0.8, 1.0, 1.2},
prints a comparison table, saves Plotly figures to docs/figures/.
"""

import sys
import os
import time
from pathlib import Path

# ── Allow running from project root without installing ───────────────────────
sys.path.insert(0, str(Path(__file__).parent))

try:
    import mc_engine  # compiled C++ extension
except ImportError as e:
    sys.exit(
        "mc_engine not found. Build it first:\n"
        "  cd build_dir && cmake .. && cmake --build . -j4\n"
        f"Original error: {e}"
    )

import pandas as pd
import numpy as np
from plots import (
    plot_estimator_comparison,
    plot_confidence_intervals,
    plot_convergence,
    plot_correlation_scatter,
)

# ── Parameters ────────────────────────────────────────────────────────────────
BASE_PARAMS = dict(S0=1.0, r=0.01, sigma=0.2, T=1.0, dt=0.01, n=100_000, seed=42)
STRIKES     = [0.8, 1.0, 1.2]

FIGURE_DIR = Path(__file__).parent.parent / "docs" / "figures"
FIGURE_DIR.mkdir(parents=True, exist_ok=True)


def make_params(K: float, n: int = 100_000) -> mc_engine.Params:
    p = mc_engine.Params()
    p.S0    = BASE_PARAMS["S0"]
    p.r     = BASE_PARAMS["r"]
    p.sigma = BASE_PARAMS["sigma"]
    p.T     = BASE_PARAMS["T"]
    p.dt    = BASE_PARAMS["dt"]
    p.n     = n
    p.K     = K
    p.seed  = BASE_PARAMS["seed"]
    return p


def run_estimators(K: float, n: int = 100_000) -> dict:
    p = make_params(K, n)

    results = {}
    for name, fn in [
        ("naive",           mc_engine.naive_mc),
        ("antithetic",      mc_engine.antithetic_mc),
        ("control_variate", mc_engine.control_variate_mc),
    ]:
        t0 = time.perf_counter()
        r  = fn(p)
        elapsed = time.perf_counter() - t0
        results[name] = {
            "estimate":   r.estimate,
            "half_width": r.half_width,
            "variance":   r.variance,
            "time_s":     elapsed,
        }

    geo_price = mc_engine.geometric_asian_price(p)
    results["geo_closed_form"] = {"estimate": geo_price}
    return results


def variance_reduction_ratio(res: dict, baseline: str = "naive") -> dict:
    base_var = res[baseline]["variance"]
    return {
        name: base_var / v["variance"]
        for name, v in res.items()
        if "variance" in v and name != baseline
    }


def build_summary_table() -> pd.DataFrame:
    rows = []
    for K in STRIKES:
        res  = run_estimators(K)
        vrr  = variance_reduction_ratio(res)
        for name in ["naive", "antithetic", "control_variate"]:
            r = res[name]
            rows.append({
                "K":         K,
                "Méthode":   name,
                "C_0":       f"{r['estimate']:.6f}",
                "±95%":      f"{r['half_width']:.6f}",
                "Var":       f"{r['variance']:.2e}",
                "VRR":       f"{vrr.get(name, 1.0):.2f}",
                "Temps (s)": f"{r['time_s']:.3f}",
            })
    return pd.DataFrame(rows)


def run_convergence(K: float = 1.0, n_values=None):
    if n_values is None:
        n_values = [1_000, 5_000, 10_000, 50_000, 100_000]
    data = {name: [] for name in ["naive", "antithetic", "control_variate"]}
    for n in n_values:
        res = run_estimators(K, n)
        for name in data:
            data[name].append(res[name])
    return n_values, data


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 70)
    print("Monte Carlo — Arithmetic Asian Call  (S0=1, r=0.01, σ=0.2, T=1)")
    print("=" * 70)

    df = build_summary_table()
    print(df.to_string(index=False))
    print()

    # Save CSV
    df.to_csv(FIGURE_DIR / "results_table.csv", index=False)
    print(f"Table saved → {FIGURE_DIR}/results_table.csv")

    # ── Figures ───────────────────────────────────────────────────────────────
    print("\nGenerating figures...")

    all_results = {K: run_estimators(K) for K in STRIKES}

    fig1 = plot_estimator_comparison(all_results, STRIKES)
    fig1.write_html(str(FIGURE_DIR / "estimator_comparison.html"))
    fig1.write_image(str(FIGURE_DIR / "estimator_comparison.png"), scale=2)

    fig2 = plot_confidence_intervals(all_results, STRIKES)
    fig2.write_html(str(FIGURE_DIR / "confidence_intervals.html"))
    fig2.write_image(str(FIGURE_DIR / "confidence_intervals.png"), scale=2)


    n_vals, conv_data = run_convergence(K=1.0)
    fig4 = plot_convergence(n_vals, conv_data)
    fig4.write_html(str(FIGURE_DIR / "convergence.html"))
    fig4.write_image(str(FIGURE_DIR / "convergence.png"), scale=2)
    
    # ── Corrélation scatter plot ──────────────────────────────────────────────
    # Utiliser les payoffs bruts du C++ (déjà calculés lors de control_variate_mc)
    K_corr = 1.0
    p_corr = make_params(K=K_corr, n=5000)
    res_corr = mc_engine.control_variate_mc(p_corr)
    
    # Extraire les payoffs bruts du résultat C++
    raw = {
        "arith": np.array(res_corr.arithmetic_payoffs),
        "geo":   np.array(res_corr.geometric_payoffs),
    }
    
    # Calcul de rho et c_star pour le graphique
    from scipy.stats import pearsonr
    rho, _ = pearsonr(raw["arith"], raw["geo"])
    # Calcul du coefficient optimal c*
    cov_ag = np.cov(raw["arith"], raw["geo"])[0, 1]
    var_g = np.var(raw["geo"])
    c_star = cov_ag / var_g if var_g > 0 else 0.0
    
    # Ajouter rho et c_star aux résultats
    all_results[K_corr]["rho"] = rho
    all_results[K_corr]["c_star"] = c_star
    
    fig5 = plot_correlation_scatter(all_results, raw, K=K_corr)
    fig5.write_html(str(FIGURE_DIR / "correlation_scatter.html"))
    fig5.write_image(str(FIGURE_DIR / "correlation_scatter.png"), scale=2)

    print(f"Figures saved → {FIGURE_DIR}/")
    print("\nDone.")
