"""Shared pytest fixtures for the alpha platform (contract §8)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest


def make_bars(
    symbol: str,
    n_bars: int = 390,
    start: str = "2024-01-02 09:30",
    seed: int = 0,
) -> pd.DataFrame:
    """Synthetic OHLCV bars, one or more 390-bar US/Eastern regular sessions.

    Index is a UTC DatetimeIndex named "timestamp". `start` is interpreted as
    US/Eastern wall-clock (default 09:30 ET = the open) and converted to UTC.
    When n_bars exceeds one session (390) the bars roll into subsequent weekday
    trading days (skipping the overnight gap and weekends) so multi-session
    fixtures exercise session boundaries.
    """
    rng = np.random.default_rng(seed + abs(hash(symbol)) % 10_000)
    et = "US/Eastern"
    start_et = pd.Timestamp(start, tz=et)
    open_time = pd.Timedelta(hours=start_et.hour, minutes=start_et.minute)

    parts: list[pd.DatetimeIndex] = []
    total = 0
    day = start_et.normalize()
    while total < n_bars:
        if day.weekday() < 5:  # skip Sat/Sun
            session_open = day + open_time
            take = min(390, n_bars - total)
            minutes = pd.date_range(session_open, periods=take, freq="1min", tz=et)
            parts.append(minutes)
            total += take
        day = day + pd.Timedelta(days=1)
    index = pd.DatetimeIndex(np.concatenate([p.values for p in parts]), tz="UTC")
    index = index.tz_convert("UTC")
    index.name = "timestamp"

    rets = rng.normal(0.0, 0.001, size=len(index))
    close = 100.0 * np.exp(np.cumsum(rets))
    open_ = np.concatenate([[close[0]], close[:-1]])
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.0005, len(index))))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.0005, len(index))))
    volume = rng.integers(1_000, 100_000, size=len(index)).astype(float)
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
        index=index,
    )


@pytest.fixture
def sample_bars() -> dict[str, pd.DataFrame]:
    return {s: make_bars(s, n_bars=390, seed=1) for s in ["AAA", "BBB", "CCC"]}


@pytest.fixture
def sample_universe() -> dict[str, pd.DataFrame]:
    """>=25 symbols so cross-sectional IC (min_xs=20) is satisfied."""
    symbols = [f"S{i:02d}" for i in range(25)]
    return {s: make_bars(s, n_bars=390, seed=10 + i) for i, s in enumerate(symbols)}


@pytest.fixture
def small_universe() -> dict[str, pd.DataFrame]:
    """3 symbols (two sessions each), for time-series IC tests."""
    return {
        s: make_bars(s, n_bars=780, seed=100 + i)
        for i, s in enumerate(["X", "Y", "Z"])
    }


@pytest.fixture
def tmp_db_path(tmp_path: Path) -> Path:
    return tmp_path / "data.duckdb"


@pytest.fixture
def tmp_results_dir(tmp_path: Path) -> Path:
    d = tmp_path / "results"
    d.mkdir(parents=True, exist_ok=True)
    return d


@pytest.fixture
def calendar():
    from alpha.data.calendar import TradingCalendar

    return TradingCalendar()
