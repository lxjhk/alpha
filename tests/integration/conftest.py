"""Synthetic, offline fixtures for the campaign smoke test.

Builds a tiny pre-seeded market-data store and an isolated results dir, then points the
platform at them via env vars BEFORE alpha.api is imported. No network, fully deterministic.
"""
import os
from datetime import date
from pathlib import Path

import pytest

# A handful of the example tickers — enough to run, small enough to be instant.
SMOKE_SYMBOLS = ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META"]
SMOKE_START = date(2024, 1, 2)
SMOKE_END = date(2024, 1, 5)
SMOKE_OOS_SPLIT = date(2024, 1, 4)


@pytest.fixture
def campaign_env(tmp_path, monkeypatch):
    """Isolated ALPHA_DATA_DB + ALPHA_RESULTS_DIR seeded with synthetic bars.

    Yields (results_dir, data_db_path). Importing alpha.api / running the worker after this
    fixture uses ONLY this fixture data — no live data, no network.
    """
    data_db = tmp_path / "data.duckdb"
    results_dir = tmp_path / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("ALPHA_DATA_DB", str(data_db))
    monkeypatch.setenv("ALPHA_RESULTS_DIR", str(results_dir))
    monkeypatch.setenv("MASSIVE_API_KEY", "test-key-not-used")

    # Seed synthetic bars + forward returns using Plan A's primitives. These imports are the
    # ONLY platform-internal imports allowed in a TEST FIXTURE (not in agent/orchestrator code).
    from alpha.data.cache import DataCache
    from alpha.data.calendar import TradingCalendar
    from alpha.data.forward_returns import ForwardReturnStore

    # tests/conftest.py::make_bars is the shared fixture factory (contract §8).
    from tests.conftest import make_bars  # noqa: E402

    cache = DataCache(data_db, read_only=False)
    fwd = ForwardReturnStore(data_db, read_only=False)
    cal = TradingCalendar()
    for i, sym in enumerate(SMOKE_SYMBOLS):
        # 4 sessions (Jan 2-5) so the full start_date..end_date range is cached;
        # Jan 5 is Friday so 4 × 390 bars covers Tue–Fri, giving IS/OOS data on both sides.
        bars = make_bars(sym, n_bars=390 * 4, start="2024-01-02 09:30", seed=100 + i)
        cache.put(sym, bars)
        fwd.precompute(sym, bars, cal, horizons=[1, 5, 10, 20])

    yield results_dir, data_db


def make_smoke_config(name: str, expr: str) -> dict:
    """A complete ExperimentConfig dict (contract §4.1) for the smoke universe."""
    return {
        "experiment": {
            "name": name,
            "universe": SMOKE_SYMBOLS,          # inline list (no universe_file needed)
            "start_date": SMOKE_START.isoformat(),
            "end_date": SMOKE_END.isoformat(),
            "benchmark": "SPY",
            "oos_split_date": SMOKE_OOS_SPLIT.isoformat(),
            "seed": 42,
        },
        "strategy": {"class": "FactorStrategy", "params": {"expr": expr}},
        "eval": {"ic_mode": "auto", "horizons": [1, 5, 10, 20]},
        "universe_filter": {"min_adv_usd": 0.0},   # don't filter out synthetic names
        "portfolio": {"initial_capital": 1000000, "position_sizing": "signal_proportional",
                      "max_positions": 5, "rebalance_freq": "on_signal"},
        "costs": {"commission_bps": 0.0, "slippage_bps": 0.0},
    }
