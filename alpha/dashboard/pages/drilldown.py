# alpha/dashboard/pages/drilldown.py
from __future__ import annotations

import dash
from dash import html

from alpha.analytics.tearsheet import build_tearsheet
from alpha.dashboard.app import results_dir
from alpha.experiment.store import ResultStore

dash.register_page(__name__, path_template="/experiment/<eid>", name="Drill-down")


def layout(eid: str = None, **_):
    if not eid:
        return html.Div("No experiment id.")
    store = ResultStore(results_dir())
    try:
        metrics = store.get_metrics(eid)
    except Exception:
        metrics = {}
    equity = store.get_equity(eid)
    try:
        trades = store.get_trades(eid)
    except Exception:
        trades = None

    children = [html.H4(f"Drill-Down — {eid}")]
    verdict = store.get_verdict(eid)
    if verdict is not None:
        children.append(html.Div([
            html.H5("Verdict"),
            html.P(f"Decision: {verdict.get('decision')} (score {verdict.get('score')})"),
            html.P(verdict.get("rationale", "")),
        ], id="drilldown-verdict"))
    children.extend(build_tearsheet(equity, metrics, trades))
    return html.Div(children)
