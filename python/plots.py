"""
plots.py — Plotly figures for Monte Carlo comparison
"""
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import numpy as np

COLORS = {
    "naive":           "#7F77DD",   # purple
    "antithetic":      "#1D9E75",   # teal
    "control_variate": "#D85A30",   # coral
}
METHOD_LABELS = {
    "naive":           "Monte Carlo naïf",
    "antithetic":      "Variables antithétiques",
    "control_variate": "Variable de contrôle",
}


def plot_estimator_comparison(all_results: dict, strikes: list) -> go.Figure:
    """Scatter plot with lines: C_0 estimate ± 95% CI for each method across strikes."""
    fig = go.Figure()
    for method in ["naive", "antithetic", "control_variate"]:
        x_vals = strikes
        y_vals = [all_results[K][method]["estimate"] for K in strikes]
        errors = [all_results[K][method]["half_width"] for K in strikes]
        fig.add_trace(
            go.Scatter(
                x=x_vals,
                y=y_vals,
                error_y=dict(type="data", array=errors, visible=True),
                mode="lines+markers",
                name=METHOD_LABELS[method],
                line=dict(color=COLORS[method], width=3),
                marker=dict(color=COLORS[method], size=8),
            )
        )
    fig.update_layout(
        title_text="Estimation de C<sub>0</sub> par méthode — intervalle de confiance 95%",
        xaxis_title="Strike K",
        yaxis_title="Prix estimé C<sub>0</sub>",
        template="plotly_white",
        height=500,
        legend_title="Méthode",
        font=dict(family="Arial", size=13),
    )
    return fig


def plot_confidence_intervals(all_results: dict, strikes: list) -> go.Figure:
    """Horizontal CI plot — easier to read the half-widths."""
    fig = go.Figure()
    y_pos = 0
    y_ticks, y_labels = [], []

    for K in strikes:
        res = all_results[K]
        for method in ["naive", "antithetic", "control_variate"]:
            r = res[method]
            est, hw = r["estimate"], r["half_width"]
            fig.add_trace(go.Scatter(
                x=[est - hw, est, est + hw],
                y=[y_pos] * 3,
                mode="lines+markers",
                line=dict(color=COLORS[method], width=2),
                marker=dict(size=[6, 12, 6], symbol=["line-ew", "circle", "line-ew"]),
                name=METHOD_LABELS[method],
                showlegend=(K == strikes[0]),
                legendgroup=method,
            ))
            y_ticks.append(y_pos)
            y_labels.append(f"K={K} | {METHOD_LABELS[method]}")
            y_pos += 1
        y_pos += 0.5  # gap between strikes

    fig.update_layout(
        title="Intervalles de confiance à 95% — demi-largeur (erreur potentielle)",
        xaxis_title="C<sub>0</sub>",
        yaxis=dict(tickvals=y_ticks, ticktext=y_labels, tickfont=dict(size=11)),
        template="plotly_white",
        height=500,
        font=dict(family="Arial", size=13),
        legend_title="Méthode",
    )
    return fig


def plot_convergence(n_values: list, conv_data: dict) -> go.Figure:
    """Half-width vs n — shows convergence rate of each method."""
    fig = go.Figure()
    for method in ["naive", "antithetic", "control_variate"]:
        hws = [r["half_width"] for r in conv_data[method]]
        fig.add_trace(go.Scatter(
            x=n_values,
            y=hws,
            mode="lines+markers",
            name=METHOD_LABELS[method],
            line=dict(color=COLORS[method], width=2),
        ))

    # Theoretical O(1/sqrt(n)) reference
    hw0 = conv_data["naive"][0]["half_width"]
    n0  = n_values[0]
    ref = [hw0 * np.sqrt(n0 / n) for n in n_values]
    fig.add_trace(go.Scatter(
        x=n_values, y=ref,
        mode="lines",
        name="O(1/√n) référence",
        line=dict(color="gray", dash="dash"),
    ))

    fig.update_layout(
        title="Convergence de l'erreur potentielle en fonction de n (K = 1.0)",
        xaxis=dict(title="n (nombre de simulations)", type="log"),
        yaxis=dict(title="Demi-largeur IC 95%", type="log"),
        template="plotly_white",
        height=420,
        font=dict(family="Arial", size=13),
        legend_title="Méthode",
    )
    return fig


def plot_correlation_scatter(all_results: dict, raw_payoffs: dict, K: float = 1.0) -> go.Figure:
    """
    Scatter plot of arithmetic vs geometric payoffs for a given strike,
    with optimal regression line annotated with rho and c_star.

    Parameters
    ----------
    all_results : dict
        Output of run_estimators(), keyed by K. Must contain 'rho' and 'c_star'.
    raw_payoffs : dict
        Dict with keys 'arith' and 'geo', each a 1-D array of raw (undiscounted)
        payoffs for the requested K. Typically a subsample (n=5000) for readability.
    K : float
        Strike to display.
    """
    fa   = raw_payoffs["arith"]
    fg   = raw_payoffs["geo"]
    rho  = all_results[K]["rho"]
    c_st = all_results[K]["c_star"]

    # Regression line
    slope, intercept = float(c_st), float(np.mean(fa) - c_st * np.mean(fg))
    x_line = np.array([fg.min(), fg.max()])
    y_line = slope * x_line + intercept

    fig = go.Figure()

    # Scatter cloud
    fig.add_trace(go.Scatter(
        x=fg,
        y=fa,
        mode="markers",
        marker=dict(
            color=COLORS["naive"],
            size=4,
            opacity=0.35,
        ),
        name=f"Payoffs (n={len(fa):,})",
        hovertemplate="f_g = %{x:.5f}<br>f_a = %{y:.5f}<extra></extra>",
    ))

    # Regression line  y = c* x + intercept
    fig.add_trace(go.Scatter(
        x=x_line.tolist(),
        y=y_line.tolist(),
        mode="lines",
        line=dict(color=COLORS["control_variate"], width=2.5),
        name=f"Régression (a* = {c_st:.4f})",
    ))

    # Annotation: rho value
    fig.add_annotation(
        x=0.97, y=0.06,
        xref="paper", yref="paper",
        text=f"ρ(f<sub>a</sub>, f<sub>g</sub>) = <b>{rho:.6f}</b>",
        showarrow=False,
        font=dict(size=13, color=COLORS["control_variate"], family="Arial"),
        align="right",
        bgcolor="rgba(255,255,255,0.85)",
        bordercolor=COLORS["control_variate"],
        borderwidth=1,
        borderpad=6,
    )

    fig.update_layout(
        title=f"Corrélation f<sub>a</sub> vs f<sub>g</sub> — pour K = {K} "
              f"(justification de la variable de contrôle)",
        xaxis_title="Payoff géométrique f<sub>g</sub>",
        yaxis_title="Payoff arithmétique f<sub>a</sub>",
        template="plotly_white",
        height=480,
        legend=dict(x=0.02, y=0.97, bgcolor="rgba(255,255,255,0.85)"),
        legend_title="",
        font=dict(family="Arial", size=13),
    )
    return fig
