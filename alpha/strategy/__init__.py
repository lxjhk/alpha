"""Strategy registry: maps class-name strings (from YAML configs) to classes.

A genuine import cycle exists and must be handled here:

    alpha.factors.strategy            (defines FactorStrategy)
        -> from alpha.strategy.base import BaseStrategy
            -> importing the *submodule* alpha.strategy.base first runs the
               parent package __init__ (this file)
                -> from alpha.factors.strategy import FactorStrategy  # PARTIAL!

When ``alpha.factors.strategy`` is imported first, it is only partially
initialised at the moment this __init__ runs, so a top-level
``from alpha.factors.strategy import FactorStrategy`` raises ImportError.

Fix: build REGISTRY lazily via PEP 562 module ``__getattr__``. By the time any
caller accesses ``alpha.strategy.REGISTRY`` (or FactorStrategy), every module in
the cycle has finished initialising, so the import resolves cleanly. The three
template strategies and BaseStrategy have no cycle and are imported eagerly.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

from alpha.strategy.base import BaseStrategy
from alpha.strategy.momentum import MomentumStrategy
from alpha.strategy.mean_reversion import MeanReversionStrategy
from alpha.strategy.stat_arb import StatArbStrategy
from alpha.strategy.ml_strategy import MLStrategy

if TYPE_CHECKING:
    from alpha.factors.strategy import FactorStrategy

__all__ = [
    "BaseStrategy", "FactorStrategy", "MomentumStrategy",
    "MeanReversionStrategy", "StatArbStrategy", "MLStrategy", "REGISTRY",
]


def __getattr__(name: str):
    """Lazily resolve REGISTRY and FactorStrategy to break the import cycle."""
    if name in ("REGISTRY", "FactorStrategy"):
        from alpha.factors.strategy import FactorStrategy

        if name == "FactorStrategy":
            return FactorStrategy
        registry: dict[str, type[BaseStrategy]] = {
            "FactorStrategy": FactorStrategy,
            "MomentumStrategy": MomentumStrategy,
            "MeanReversionStrategy": MeanReversionStrategy,
            "StatArbStrategy": StatArbStrategy,
        }
        return registry
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
