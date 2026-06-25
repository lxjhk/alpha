# alpha/dashboard/pages/signal.py
from __future__ import annotations

import dash
import plotly.graph_objects as go
from dash import dash_table, dcc, html

from alpha.dashboard.app import results_dir
from alpha.experiment.store import ResultStore

dash.register_page(__name__, path_template="/signal/<eid>", name="Signal")


def _ic_decay_map(metrics: dict) -> dict[int, float]:
    """Reconstruct {horizon -> mean_ic} from ``ic_decay_h<H>`` keys the runner stamped."""
    out: dict[int, float] = {}
    for k, v in metrics.items():
        if k.startswith("ic_decay_h"):
            try:
                horizon = int(k[len("ic_decay_h"):])
                out[horizon] = float(v)
            except (ValueError, TypeError):
                continue
    return dict(sorted(out.items()))


def layout(eid: str = None, **_):
    if not eid:
        return html.Div("No experiment id.")
    store = ResultStore(results_dir())
    try:
        metrics = store.get_metrics(eid)
    except Exception:
        metrics = {}
    ic = store.get_ic_series(eid)

    ic_fig = go.Figure()
    ic_fig.add_trace(go.Scatter(x=ic.index, y=ic.values, mode="lines", name="IC"))
    ic_fig.update_layout(title=f"IC time series — {eid}", xaxis_title="ts", yaxis_title="IC")

    # IC decay bar chart (mean IC vs horizon) from ic_decay_h<H> metric keys.
    decay = _ic_decay_map(metrics)
    if decay:
        horizons = list(decay.keys())
        decay_fig = go.Figure()
        decay_fig.add_trace(go.Bar(
            x=[str(h) for h in horizons],
            y=[decay[h] for h in horizons],
            name="mean IC",
        ))
        decay_fig.update_layout(
            title=f"IC decay — {eid}", xaxis_title="horizon (bars)", yaxis_title="mean IC")
        decay_component = dcc.Graph(id="signal-ic-decay", figure=decay_fig)
    else:
        decay_component = html.Div("No IC-decay data.", id="signal-ic-decay-none")

    # IS vs OOS stats table
    is_oos_rows = []
    for base in ["ic_mean", "ic_std", "ic_ir", "ic_tstat", "ic_pct_pos", "ic_nobs"]:
        is_oos_rows.append({
            "metric": base,
            "IS": metrics.get(f"{base}_is", metrics.get(f"{base}_full")),
            "OOS": metrics.get(f"{base}_oos"),
        })

    return html.Div([
        html.H4(f"Signal Analytics — {eid}"),
        dcc.Graph(id="signal-ic-series", figure=ic_fig),
        html.H5("IC decay"),
        decay_component,
        html.H5("IC stats — IS vs OOS"),
        dash_table.DataTable(
            id="signal-isoos",
            columns=[{"name": c, "id": c} for c in ["metric", "IS", "OOS"]],
            data=is_oos_rows,
        ),
    ])
