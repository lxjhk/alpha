"""Expression-driven FactorStrategy and a SAFE AST evaluator.

Only whitelisted operator names (from alpha.factors.ops), bar-field names
(open/high/low/close/volume), numeric literals, unary +/-, binary + - * / **,
and calls to whitelisted ops are allowed. Anything else raises ValueError —
no __import__, no attribute access, no arbitrary eval.
"""
from __future__ import annotations

import ast
import functools

import numpy as np
import pandas as pd

from alpha.factors import ops
from alpha.strategy.base import BaseStrategy

# Whitelisted operators callable from expressions. `neutralize` is intentionally
# NOT here: it requires a `groups` Series that an expression cannot supply, so
# calling it would raise TypeError (violating evaluate_expr's "invalid input ->
# ValueError" contract). It remains available as a library op for programmatic use.
_OPS = {
    name: getattr(ops, name)
    for name in [
        "rank", "zscore", "scale", "demean", "winsorize",
        "delay", "ts_delta", "ts_mean", "ts_std", "ts_zscore", "ts_rank",
        "ts_min", "ts_max", "decay_linear", "ts_corr", "returns",
    ]
}
# Named panels resolvable as bare Names in expressions. open/high/low/close/volume
# are raw bar fields; vwap and dollar_volume are precomputed (session-anchored)
# panels assembled by FactorStrategy.generate_signals.
_BAR_FIELDS = {"open", "high", "low", "close", "volume", "vwap", "dollar_volume"}
# ts ops that accept the injected session_id keyword.
_SESSION_OPS = {
    "delay", "ts_delta", "ts_mean", "ts_std", "ts_zscore", "ts_rank",
    "ts_min", "ts_max", "decay_linear", "ts_corr", "returns",
}


def evaluate_expr(
    expr: str, panels: dict[str, pd.DataFrame], session_id: pd.Series
) -> pd.DataFrame:
    """Safely evaluate a factor expression using a whitelisted AST evaluator.

    Parameters
    ----------
    expr:
        A one-line factor expression, e.g. ``"ts_zscore(-returns(close,5),60)"``.
    panels:
        Dict mapping bar field names (open/high/low/close/volume) to ts×symbol
        DataFrames.
    session_id:
        Per-row session label Series (same index as panels). Injected into all
        session-aware ops so windows reset at session boundaries.

    Supported operators: binary ``+ - * / **`` and unary ``+ -``. The ``**``
    (power) operator is supported in addition to the four basic arithmetic ops.

    Returns
    -------
    pd.DataFrame
        ts × symbol panel of factor values.

    Raises
    ------
    ValueError
        On any disallowed construct: attribute access, subscripts, unknown names,
        dunder names, non-whitelisted function calls, imports, comprehensions,
        lambdas, or any other unsupported AST node.
    """
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as e:
        raise ValueError(f"invalid expression: {e}") from e
    return _Evaluator(panels, session_id).visit(tree.body)


class _Evaluator:
    """Recursive AST walker with a strict whitelist."""

    def __init__(self, panels: dict[str, pd.DataFrame], session_id: pd.Series):
        self.panels = panels
        self.session_id = session_id

    def visit(self, node):
        method = getattr(self, f"visit_{type(node).__name__}", None)
        if method is None:
            raise ValueError(
                f"disallowed expression node: {type(node).__name__!r}. "
                "Only bar field names, whitelisted ops, numeric literals, "
                "and +/-/*/** operators are permitted."
            )
        return method(node)

    def visit_Constant(self, node):
        # bool is a subclass of int; reject it so True/False can't masquerade
        # as 1/0 (e.g. ts_mean(close, True) silently using window=1).
        if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return node.value
        raise ValueError(f"disallowed literal: {node.value!r}")

    def visit_Name(self, node):
        name = node.id
        # Reject any dunder names up front
        if name.startswith("__") or name.endswith("__"):
            raise ValueError(
                f"dunder names are not allowed in expressions: {name!r}"
            )
        if name in _BAR_FIELDS:
            return self.panels[name]
        raise ValueError(
            f"unknown name {name!r}. "
            f"Allowed names: bar fields {sorted(_BAR_FIELDS)} and ops {sorted(_OPS)}."
        )

    def visit_UnaryOp(self, node):
        operand = self.visit(node.operand)
        if isinstance(node.op, ast.USub):
            return -operand
        if isinstance(node.op, ast.UAdd):
            return operand
        raise ValueError(f"disallowed unary op: {type(node.op).__name__!r}")

    def visit_BinOp(self, node):
        left = self.visit(node.left)
        right = self.visit(node.right)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            return left / right
        if isinstance(node.op, ast.Pow):
            return left ** right
        raise ValueError(f"disallowed binary op: {type(node.op).__name__!r}")

    def visit_Call(self, node):
        # Only direct Name calls allowed — no attribute calls like obj.method()
        if not isinstance(node.func, ast.Name):
            raise ValueError(
                "only direct calls to whitelisted ops are allowed; "
                "attribute calls (e.g. obj.method()) are forbidden."
            )
        fname = node.func.id
        # Reject dunder names used as callables
        if fname.startswith("__") or fname.endswith("__"):
            raise ValueError(
                f"dunder names are not allowed in expressions: {fname!r}"
            )
        if fname not in _OPS:
            raise ValueError(
                f"unknown operator {fname!r}. "
                f"Allowed operators: {sorted(_OPS)}."
            )
        if node.keywords:
            raise ValueError("keyword args are not allowed in factor expressions")
        args = [self.visit(a) for a in node.args]
        fn = _OPS[fname]
        if fname in _SESSION_OPS:
            fn = functools.partial(fn, session_id=self.session_id)
        return fn(*args)


class FactorStrategy(BaseStrategy):
    """Expression-based strategy. params: {"expr": str}.

    Signal = clip(evaluate_expr(expr, bar_panels, session_id), -1, 1).
    """

    @staticmethod
    def _session_id(index: pd.DatetimeIndex) -> pd.Series:
        et = index.tz_convert("US/Eastern")
        return pd.Series(et.normalize().strftime("%Y-%m-%d"), index=index)

    def generate_signals(self, bars: dict[str, pd.DataFrame]) -> pd.DataFrame:
        expr = self.params["expr"]
        fields = ["open", "high", "low", "close", "volume"]
        panels = {
            f: pd.DataFrame({s: df[f] for s, df in bars.items()}) for f in fields
        }
        # Precompute derived panels (session-anchored per symbol) so expressions
        # like `close / vwap - 1` resolve `vwap`/`dollar_volume` as bare Names.
        vwap_cols = {}
        dv_cols = {}
        for s, df in bars.items():
            sid_s = self._session_id(df.index)
            vwap_cols[s] = ops.vwap(df, session_id=sid_s)
            dv_cols[s] = ops.dollar_volume(df)
        panels["vwap"] = pd.DataFrame(vwap_cols)
        panels["dollar_volume"] = pd.DataFrame(dv_cols)

        ref_index = panels["close"].index
        session_id = self._session_id(ref_index)
        raw = evaluate_expr(expr, panels, session_id)
        if np.isscalar(raw):
            raw = pd.DataFrame(
                raw, index=ref_index, columns=panels["close"].columns
            )
        return raw.clip(lower=-1.0, upper=1.0)
