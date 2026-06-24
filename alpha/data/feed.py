"""Unified read interface over cache + forward returns + liquidity filter.

In the fetch phase (parent, read_only=False) it may fetch+write via the client.
In experiment workers (read_only=True) it never fetches; missing data raises a
clear error telling the user to run `alpha data fetch`.
"""
from __future__ import annotations

import asyncio
from datetime import date
from pathlib import Path

import duckdb
import pandas as pd

from alpha.data.universe import LiquidityFilter

_MISSING_MSG = (
    "Data missing for {symbol} [{start}..{end}] and feed is read_only. "
    "Run `alpha data fetch` to populate the cache first."
)


class DataFeed:
    def __init__(
        self,
        client,
        cache,
        fwd_store,
        calendar,
        horizons: list[int] | None = None,
        read_only: bool = False,
    ):
        self.client = client
        self.cache = cache
        self.fwd_store = fwd_store
        self.calendar = calendar
        self.horizons = horizons if horizons is not None else [1, 5, 10, 20, 60]
        self.read_only = read_only
        self._liquidity = LiquidityFilter()

    @classmethod
    def from_paths(
        cls,
        data_db_path: Path,
        api_key: str = "",
        base_url: str = "",
        read_only: bool = True,
    ) -> "DataFeed":
        """Construct a DataFeed from just the data DB path + optional creds.

        This is how worker child-processes build their own (read-only by
        default) feed. It is a module-level classmethod, NOT a closure, so it
        is picklable-friendly for ProcessPoolExecutor fan-out (Plan B).
        """
        from alpha.data.client import MassiveAPIClient
        from alpha.data.cache import DataCache
        from alpha.data.forward_returns import ForwardReturnStore
        from alpha.data.calendar import TradingCalendar

        data_db_path = Path(data_db_path)
        if base_url:
            client = MassiveAPIClient(api_key, base_url)
        else:
            client = MassiveAPIClient(api_key)
        cache = DataCache(data_db_path, read_only=read_only)
        fwd_store = ForwardReturnStore(data_db_path, read_only=read_only)
        calendar = TradingCalendar()
        return cls(
            client=client,
            cache=cache,
            fwd_store=fwd_store,
            calendar=calendar,
            read_only=read_only,
        )

    def get(self, symbol: str, start: date, end: date) -> pd.DataFrame:
        try:
            cached = self.cache.get(symbol, start, end)
        except duckdb.IOException:
            # The only legitimate "treat as miss" case: a read_only DB file
            # that does not exist yet. Any other error must propagate so a
            # corrupted/buggy cache read is never silently re-fetched (which in
            # write mode would overwrite existing cached data via cache.put).
            cached = None
        if cached is not None and not cached.empty:
            return cached
        if self.read_only:
            raise RuntimeError(_MISSING_MSG.format(symbol=symbol, start=start, end=end))
        # Fetch phase: pull, cache, precompute forward returns.
        df = asyncio.run(self.client.get_bars(symbol, start, end))
        self.cache.put(symbol, df)
        self.fwd_store.precompute(symbol, df, self.calendar, self.horizons)
        return df

    def ensure_present(self, symbols, start, end) -> None:
        for sym in symbols:
            try:
                cached = self.cache.get(sym, start, end)
            except duckdb.IOException:
                # See get(): only the not-yet-created read_only DB is a miss.
                cached = None
            if cached is None or cached.empty:
                if self.read_only:
                    raise RuntimeError(
                        _MISSING_MSG.format(symbol=sym, start=start, end=end)
                    )
                self.get(sym, start, end)

    def get_universe(
        self,
        symbols: list[str],
        start: date,
        end: date,
        min_adv_usd: float = 10_000_000,
    ) -> dict[str, pd.DataFrame]:
        bars = {s: self.get(s, start, end) for s in symbols}
        keep = self._liquidity.filter(symbols, bars, min_adv_usd=min_adv_usd)
        return {s: bars[s] for s in keep}

    def forward_returns(
        self, symbols: list[str], start: date, end: date, horizon: int
    ) -> pd.DataFrame:
        """Session-aware forward-return panel; delegates to the store."""
        return self.fwd_store.get_panel(symbols, start, end, horizon)
