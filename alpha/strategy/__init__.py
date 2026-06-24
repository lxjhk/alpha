"""Strategy registry.

FactorStrategy lives in alpha.factors.strategy, which itself imports
alpha.strategy.base. To avoid a circular import (alpha.strategy.__init__ ->
alpha.factors.strategy -> alpha.strategy.base -> alpha.strategy.__init__),
REGISTRY is a lazy-loading dict-like object that defers the FactorStrategy
import until the first time REGISTRY is accessed (at which point all modules
are fully initialised).
"""
from __future__ import annotations

from typing import Iterator, TYPE_CHECKING

from alpha.strategy.base import BaseStrategy
from alpha.strategy.momentum import MomentumStrategy
from alpha.strategy.mean_reversion import MeanReversionStrategy
from alpha.strategy.stat_arb import StatArbStrategy

if TYPE_CHECKING:
    # Only used for type hints — not executed at runtime during circular init.
    from alpha.factors.strategy import FactorStrategy


class _LazyRegistry(dict):
    """A dict that populates itself on first access to avoid circular imports."""

    _built: bool = False

    def _ensure_built(self) -> None:
        if not self._built:
            from alpha.factors.strategy import FactorStrategy  # deferred import
            self.update(
                {
                    "FactorStrategy": FactorStrategy,
                    "MomentumStrategy": MomentumStrategy,
                    "MeanReversionStrategy": MeanReversionStrategy,
                    "StatArbStrategy": StatArbStrategy,
                }
            )
            self._built = True

    def __getitem__(self, key: str):
        self._ensure_built()
        return super().__getitem__(key)

    def __contains__(self, key: object) -> bool:
        self._ensure_built()
        return super().__contains__(key)

    def __iter__(self) -> Iterator:
        self._ensure_built()
        return super().__iter__()

    def __len__(self) -> int:
        self._ensure_built()
        return super().__len__()

    def items(self):
        self._ensure_built()
        return super().items()

    def keys(self):
        self._ensure_built()
        return super().keys()

    def values(self):
        self._ensure_built()
        return super().values()


REGISTRY: dict[str, type[BaseStrategy]] = _LazyRegistry()

__all__ = [
    "BaseStrategy", "MomentumStrategy",
    "MeanReversionStrategy", "StatArbStrategy", "REGISTRY",
]
