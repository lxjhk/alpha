import importlib

import pandas as pd

from tests.conftest import make_bars


def test_packages_importable():
    for mod in [
        "alpha",
        "alpha.data",
        "alpha.factors",
        "alpha.engine",
        "alpha.strategy",
        "alpha.signal",
        "alpha.eval",
    ]:
        importlib.import_module(mod)


def test_make_bars_shape_and_index():
    df = make_bars("AAA", n_bars=390, seed=1)
    assert list(df.columns) == ["open", "high", "low", "close", "volume"]
    assert len(df) == 390
    assert isinstance(df.index, pd.DatetimeIndex)
    assert str(df.index.tz) == "UTC"
    assert df.index.name == "timestamp"
    assert df.index.is_monotonic_increasing


def test_sample_universe_has_25_symbols(sample_universe):
    assert len(sample_universe) >= 25
