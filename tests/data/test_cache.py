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
