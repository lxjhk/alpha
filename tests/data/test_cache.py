from datetime import date

import pytest

from alpha.data.cache import DataCache
from tests.conftest import make_bars


def test_put_then_get_roundtrip(tmp_db_path):
    cache = DataCache(tmp_db_path)
    bars = make_bars("AAA", n_bars=390, seed=1)
    cache.put("AAA", bars)
    out = cache.get("AAA", date(2024, 1, 2), date(2024, 1, 2))
    assert out is not None
    assert len(out) == 390
    assert list(out.columns) == ["open", "high", "low", "close", "volume"]
    assert str(out.index.tz) == "UTC"
    assert out.index.name == "timestamp"
    assert out["volume"].dtype == "int64"
    assert out["open"].dtype == "float64"
    assert out["high"].dtype == "float64"
    assert out["low"].dtype == "float64"
    assert out["close"].dtype == "float64"


def test_get_missing_symbol_returns_none(tmp_db_path):
    cache = DataCache(tmp_db_path)
    assert cache.get("NOPE", date(2024, 1, 2), date(2024, 1, 2)) is None


def test_missing_ranges_when_empty(tmp_db_path):
    cache = DataCache(tmp_db_path)
    ranges = cache.missing_ranges("AAA", date(2024, 1, 2), date(2024, 1, 4))
    assert ranges == [(date(2024, 1, 2), date(2024, 1, 4))]


def test_missing_ranges_after_put(tmp_db_path):
    cache = DataCache(tmp_db_path)
    cache.put("AAA", make_bars("AAA", n_bars=390, seed=1))
    ranges = cache.missing_ranges("AAA", date(2024, 1, 2), date(2024, 1, 2))
    assert ranges == []


def test_read_only_rejects_writes(tmp_db_path):
    DataCache(tmp_db_path).put("AAA", make_bars("AAA", n_bars=10, seed=1))
    ro = DataCache(tmp_db_path, read_only=True)
    with pytest.raises(RuntimeError):
        ro.put("BBB", make_bars("BBB", n_bars=10, seed=2))


def test_interior_gap_detected(tmp_db_path):
    # Cache only day 2 (2024-01-02), then request days 2-4. Days 3-4 are uncached.
    cache = DataCache(tmp_db_path)
    cache.put("AAA", make_bars("AAA", n_bars=390, seed=1))
    ranges = cache.missing_ranges("AAA", date(2024, 1, 2), date(2024, 1, 4))
    assert ranges == [(date(2024, 1, 3), date(2024, 1, 4))]
    # get must return None because part of the requested range is uncached.
    assert cache.get("AAA", date(2024, 1, 2), date(2024, 1, 4)) is None


def test_full_range_cached(tmp_db_path):
    # 3 sessions => days 2024-01-02, 2024-01-03, 2024-01-04 (Tue/Wed/Thu).
    cache = DataCache(tmp_db_path)
    cache.put("AAA", make_bars("AAA", n_bars=390 * 3, seed=1))
    ranges = cache.missing_ranges("AAA", date(2024, 1, 2), date(2024, 1, 4))
    assert ranges == []
    out = cache.get("AAA", date(2024, 1, 2), date(2024, 1, 4))
    assert out is not None
    assert len(out) == 390 * 3
