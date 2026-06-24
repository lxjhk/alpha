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

_OPS = {
    name: getattr(ops, name)
    for name in [
        "rank", "zscore", "scale", "demean", "winsorize", "neutralize",
        "delay", "ts_delta", "ts_mean", "ts_std", "ts_zscore", "ts_rank",
        "ts_min", "ts_max", "decay_linear", "ts_corr", "returns",
    ]
}
_BAR_FIELDS = {"open", "high", "low", "close", "volume"}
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
        if isinstance(node.value, (int, float)):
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

    def generate_signals(self, bars: dict[str, pd.DataFrame]) -> pd.DataFrame:
        expr = self.params["expr"]
        fields = ["open", "high", "low", "close", "volume"]
        panels = {
            f: pd.DataFrame({s: df[f] for s, df in bars.items()}) for f in fields
        }
        ref_index = panels["close"].index
        et = ref_index.tz_convert("US/Eastern")
        session_id = pd.Series(
            et.normalize().strftime("%Y-%m-%d"), index=ref_index
        )
        raw = evaluate_expr(expr, panels, session_id)
        if np.isscalar(raw):
            raw = pd.DataFrame(
                raw, index=ref_index, columns=panels["close"].columns
            )
        return raw.clip(lower=-1.0, upper=1.0)
