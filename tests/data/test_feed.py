from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from alpha.data.cache import DataCache
from alpha.data.calendar import TradingCalendar
from alpha.data.feed import DataFeed
from alpha.data.forward_returns import ForwardReturnStore
from tests.conftest import make_bars


def _feed(db_path, read_only=False):
    cache = DataCache(db_path, read_only=read_only)
    fwd = ForwardReturnStore(db_path.with_suffix(".fwd.duckdb"), read_only=read_only)
    return DataFeed(
        client=None, cache=cache, fwd_store=fwd, calendar=TradingCalendar(),
        read_only=read_only,
    )


def test_get_returns_cached_bars(tmp_db_path):
    cache = DataCache(tmp_db_path)
    cache.put("AAA", make_bars("AAA", n_bars=390, seed=1))
    feed = _feed(tmp_db_path)
    out = feed.get("AAA", date(2024, 1, 2), date(2024, 1, 2))
    assert len(out) == 390


def test_read_only_missing_raises_clear_error(tmp_db_path):
    feed = _feed(tmp_db_path, read_only=True)
    with pytest.raises(RuntimeError, match="alpha data fetch"):
        feed.get("AAA", date(2024, 1, 2), date(2024, 1, 2))


def test_ensure_present_read_only_raises_when_missing(tmp_db_path):
    feed = _feed(tmp_db_path, read_only=True)
    with pytest.raises(RuntimeError, match="alpha data fetch"):
        feed.ensure_present(["AAA"], date(2024, 1, 2), date(2024, 1, 2))


def test_get_universe_applies_liquidity_filter(tmp_db_path):
    cache = DataCache(tmp_db_path)
    liq = make_bars("LIQ", n_bars=390, seed=1)
    liq["close"] = 100.0
    liq["volume"] = 1_000_000.0
    ill = make_bars("ILL", n_bars=390, seed=2)
    ill["close"] = 100.0
    ill["volume"] = 1.0
    cache.put("LIQ", liq)
    cache.put("ILL", ill)
    feed = _feed(tmp_db_path)
    out = feed.get_universe(
        ["LIQ", "ILL"], date(2024, 1, 2), date(2024, 1, 2), min_adv_usd=10_000_000
    )
    assert set(out.keys()) == {"LIQ"}


def test_public_attributes_exposed(tmp_db_path):
    feed = _feed(tmp_db_path)
    from alpha.data.cache import DataCache as _Cache
    from alpha.data.forward_returns import ForwardReturnStore as _Fwd
    from alpha.data.calendar import TradingCalendar as _Cal

    assert isinstance(feed.cache, _Cache)
    assert isinstance(feed.fwd_store, _Fwd)
    assert isinstance(feed.calendar, _Cal)


def test_forward_returns_delegates_to_store(tmp_db_path):
    cache = DataCache(tmp_db_path)
    cache.put("AAA", make_bars("AAA", n_bars=390, seed=1))
    feed = _feed(tmp_db_path)
    feed.fwd_store.precompute(
        "AAA", make_bars("AAA", n_bars=390, seed=1), feed.calendar, horizons=[5]
    )
    panel = feed.forward_returns(["AAA"], date(2024, 1, 2), date(2024, 1, 2), horizon=5)
    expected = feed.fwd_store.get_panel(["AAA"], date(2024, 1, 2), date(2024, 1, 2), 5)
    pd.testing.assert_frame_equal(panel, expected)


def test_from_paths_builds_working_read_only_feed(tmp_db_path):
    # Pre-populate via a writable cache so the read-only feed has data to read.
    DataCache(tmp_db_path).put("AAA", make_bars("AAA", n_bars=390, seed=1))
    feed = DataFeed.from_paths(tmp_db_path)
    assert feed.read_only is True
    out = feed.get("AAA", date(2024, 1, 2), date(2024, 1, 2))
    assert len(out) == 390
    # Read-only feed refuses to fetch a missing symbol.
    with pytest.raises(RuntimeError, match="alpha data fetch"):
        feed.get("MISSING", date(2024, 1, 2), date(2024, 1, 2))


def test_shared_file_holds_bars_and_forward_returns(tmp_db_path):
    # Per contract §2.1, bars AND forward returns live in ONE data.duckdb —
    # exactly what from_paths(data_db_path) points both stores at. Verify a
    # single file holds both tables with no name collision or lock conflict.
    cache = DataCache(tmp_db_path)
    fwd = ForwardReturnStore(tmp_db_path)
    cal = TradingCalendar()
    bars = make_bars("AAA", n_bars=390, seed=1)
    cache.put("AAA", bars)
    fwd.precompute("AAA", bars, cal, horizons=[5])

    feed = DataFeed(
        client=None, cache=cache, fwd_store=fwd, calendar=cal, read_only=False
    )
    out = feed.get("AAA", date(2024, 1, 2), date(2024, 1, 2))
    assert len(out) == 390
    panel = feed.forward_returns(["AAA"], date(2024, 1, 2), date(2024, 1, 2), horizon=5)
    assert "AAA" in panel.columns
    assert len(panel) == 390


def test_from_paths_read_only_reads_forward_returns(tmp_db_path):
    # Write bars + forward returns to the single shared file, then read forward
    # returns back through a from_paths read-only worker feed.
    cache = DataCache(tmp_db_path)
    fwd = ForwardReturnStore(tmp_db_path)
    cal = TradingCalendar()
    bars = make_bars("AAA", n_bars=390, seed=1)
    cache.put("AAA", bars)
    fwd.precompute("AAA", bars, cal, horizons=[5])

    feed = DataFeed.from_paths(tmp_db_path)
    assert feed.read_only is True
    panel = feed.forward_returns(["AAA"], date(2024, 1, 2), date(2024, 1, 2), horizon=5)
    assert "AAA" in panel.columns
    assert len(panel) == 390
