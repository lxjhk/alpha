# alpha/dashboard/pages/browser.py
from __future__ import annotations

import dash
import plotly.graph_objects as go
from dash import Input, Output, callback, dash_table, dcc, html

from alpha.dashboard.app import results_dir
from alpha.experiment.store import ResultStore

dash.register_page(__name__, path="/", name="Browser")

# IC/IR + OOS columns FIRST, then PnL.
_COLS = [
    "id", "name", "status",
    "ic_ir_oos", "ic_mean_oos", "ic_ir_is", "ic_mean_is",
    "sharpe_oos", "cagr_oos", "max_drawdown_oos", "deflated_sharpe", "n_trials",
]


def layout():
    return html.Div(
        [
            html.H4("Running"),
            dcc.Interval(id="browser-interval", interval=3000, n_intervals=0),
            html.Div(id="running-panel"),
            html.Hr(),
            html.H4("Experiments"),
            dash_table.DataTable(
                id="browser-table",
                columns=[{"name": c, "id": c} for c in _COLS],
                data=[],
                row_selectable="multi",
                sort_action="native",
                filter_action="native",
                page_size=25,
                style_table={"overflowX": "auto"},
            ),
            dcc.Graph(id="browser-equity-overlay"),
        ]
    )


@callback(Output("running-panel", "children"), Input("browser-interval", "n_intervals"))
def _refresh_running(_n):
    store = ResultStore(results_dir())
    running = store.list_running()
    if not running:
        return html.Div("No running experiments.")
    return html.Ul([html.Li(f"{r['id']} — {r['name']} (started {r.get('started_at')})") for r in running])


@callback(Output("browser-table", "data"), Input("browser-interval", "n_intervals"))
def _refresh_table(_n):
    store = ResultStore(results_dir())
    df = store.get_all()
    if df.empty:
        return []
    for c in _COLS:
        if c not in df.columns:
            df[c] = None
    return df[_COLS].to_dict("records")


@callback(
    Output("browser-equity-overlay", "figure"),
    Input("browser-table", "selected_rows"),
    Input("browser-table", "data"),
)
def _overlay(selected_rows, data):
    fig = go.Figure()
    if not selected_rows or not data:
        fig.update_layout(title="Select experiments to overlay equity curves")
        return fig
    store = ResultStore(results_dir())
    for i in selected_rows:
        eid = data[i]["id"]
        try:
            eq = store.get_equity(eid)
            fig.add_trace(go.Scatter(x=eq.index, y=eq.values, mode="lines", name=eid))
        except Exception:
            continue
    fig.update_layout(title="Equity Overlay", xaxis_title="ts", yaxis_title="NAV")
    return fig
