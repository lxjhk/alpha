# alpha/dashboard/pages/sweep.py
from __future__ import annotations

import dash
import dash_bootstrap_components as dbc
import plotly.graph_objects as go
from dash import dcc, html

from alpha.dashboard.app import results_dir
from alpha.experiment.store import ResultStore

dash.register_page(__name__, path_template="/sweep/<sweep_id>", name="Sweep")


def layout(sweep_id: str = None, **_):
    if not sweep_id:
        return html.Div("No sweep id.")
    store = ResultStore(results_dir())
    df = store.get_all()
    if df.empty or "sweep_id" not in df.columns:
        return html.Div(f"No results for sweep {sweep_id}.")
    sub = df[df["sweep_id"] == sweep_id]
    if sub.empty:
        return html.Div(f"No results for sweep {sweep_id}.")

    n_trials = int(sub["n_trials"].max()) if "n_trials" in sub.columns else len(sub)

    # Overfitting diagnostic: IS vs OOS IC scatter
    scatter = go.Figure()
    if "ic_ir_is" in sub.columns and "ic_ir_oos" in sub.columns:
        scatter.add_trace(go.Scatter(
            x=sub["ic_ir_is"], y=sub["ic_ir_oos"], mode="markers",
            text=sub["id"], name="experiments"))
        lo = float(min(sub["ic_ir_is"].min(), sub["ic_ir_oos"].min()))
        hi = float(max(sub["ic_ir_is"].max(), sub["ic_ir_oos"].max()))
        scatter.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines",
                                     name="y=x", line={"dash": "dash"}))
    scatter.update_layout(title="Overfitting diagnostic — IS vs OOS IC-IR",
                          xaxis_title="ic_ir_is", yaxis_title="ic_ir_oos")

    banner = dbc.Alert(
        f"Multiple testing: n_trials={n_trials}. Compare 'deflated_sharpe' to raw 'sharpe_oos' — "
        f"deflation grows with n_trials. Treat large IS≫OOS gaps as overfit.",
        color="warning",
        id="sweep-warning-banner",
    )

    heat = go.Figure()
    if "ic_ir_oos" in sub.columns:
        heat.add_trace(go.Bar(x=sub["id"], y=sub["ic_ir_oos"], name="ic_ir_oos"))
    heat.update_layout(title="Sweep — OOS IC-IR by experiment")

    return html.Div([
        html.H4(f"Sweep — {sweep_id}"),
        banner,
        dcc.Graph(id="sweep-scatter", figure=scatter),
        dcc.Graph(id="sweep-heatmap", figure=heat),
    ])
