from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
from dash import dash_table, dcc, html


def build_tearsheet(
    equity_curve: pd.Series,
    metrics: dict,
    trades_df: pd.DataFrame | None = None,
) -> list:
    """Return a list of Dash components: metrics table, equity curve, underwater plot, trades.

    Parameters
    ----------
    equity_curve:
        Time-indexed NAV series (may be empty).
    metrics:
        Dict of metric name -> numeric value (e.g. ``{"sharpe_full": 1.3}``).
        Missing keys handled gracefully via .get() with sane fallbacks.
    trades_df:
        Optional DataFrame of individual trades.  When ``None`` or empty a
        placeholder ``html.Div`` is rendered instead of a trades table.

    Returns
    -------
    list
        Ordered list of Dash components suitable for embedding directly in a
        ``dcc.Layout`` or ``children`` prop.
    """
    components: list = []

    # --- Metrics summary table -------------------------------------------
    def _fmt(v):
        try:
            return round(float(v), 6)
        except (TypeError, ValueError):
            return v

    rows = [
        {"metric": k, "value": _fmt(v)}
        for k, v in sorted(metrics.items())
    ]
    components.append(
        dash_table.DataTable(
            id="tearsheet-metrics",
            columns=[
                {"name": "Metric", "id": "metric"},
                {"name": "Value", "id": "value"},
            ],
            data=rows,
            style_table={"overflowX": "auto"},
        )
    )

    # --- Equity curve graph ----------------------------------------------
    eq_fig = go.Figure()
    if not equity_curve.empty:
        eq_fig.add_trace(
            go.Scatter(
                x=equity_curve.index,
                y=equity_curve.values,
                mode="lines",
                name="NAV",
            )
        )
    eq_fig.update_layout(title="Equity Curve", xaxis_title="ts", yaxis_title="NAV")
    components.append(dcc.Graph(id="tearsheet-equity", figure=eq_fig))

    # --- Underwater (drawdown) graph -------------------------------------
    uw_fig = go.Figure()
    if not equity_curve.empty:
        running_max = equity_curve.cummax()
        # Guard against division by zero when running_max has zeros
        drawdown = equity_curve / running_max.replace(0, float("nan")) - 1.0
        uw_fig.add_trace(
            go.Scatter(
                x=drawdown.index,
                y=drawdown.values,
                mode="lines",
                fill="tozeroy",
                name="Drawdown",
            )
        )
    uw_fig.update_layout(
        title="Underwater (Drawdown)", xaxis_title="ts", yaxis_title="DD"
    )
    components.append(dcc.Graph(id="tearsheet-underwater", figure=uw_fig))

    # --- Rolling-Sharpe chart (optional, when enough data) ---------------
    if len(equity_curve) >= 20:
        returns = equity_curve.pct_change().dropna()
        rolling_sharpe = (
            returns.rolling(20).mean() / returns.rolling(20).std()
        ) * (252 ** 0.5)
        rs_fig = go.Figure()
        rs_fig.add_trace(
            go.Scatter(
                x=rolling_sharpe.index,
                y=rolling_sharpe.values,
                mode="lines",
                name="Rolling Sharpe (20)",
            )
        )
        rs_fig.update_layout(
            title="Rolling Sharpe (20-period)", xaxis_title="ts", yaxis_title="Sharpe"
        )
        components.append(dcc.Graph(id="tearsheet-rolling-sharpe", figure=rs_fig))

    # --- Trades table (optional) -----------------------------------------
    if trades_df is not None and not trades_df.empty:
        components.append(
            dash_table.DataTable(
                id="tearsheet-trades",
                columns=[{"name": c, "id": c} for c in trades_df.columns],
                data=trades_df.head(500).astype(str).to_dict("records"),
                page_size=20,
                style_table={"overflowX": "auto"},
            )
        )
    else:
        components.append(
            html.Div("No trades logged.", id="tearsheet-no-trades")
        )

    return components
