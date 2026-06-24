from datetime import date

import numpy as np
import pandas as pd

from alpha.data.calendar import TradingCalendar
from alpha.data.forward_returns import ForwardReturnStore
from tests.conftest import make_bars


def test_forward_return_matches_manual_within_session(tmp_db_path):
    cal = TradingCalendar()
    bars = make_bars("AAA", n_bars=390, seed=1)  # single session
    store = ForwardReturnStore(tmp_db_path)
    store.precompute("AAA", bars, cal, horizons=[5])
    panel = store.get_panel(["AAA"], date(2024, 1, 2), date(2024, 1, 2), horizon=5)
    expected = bars["close"].shift(-5) / bars["close"] - 1.0
    got = panel["AAA"].reindex(bars.index)
    np.testing.assert_allclose(
        got.iloc[:385].values, expected.iloc[:385].values, rtol=1e-9
    )


def test_last_h_bars_of_session_are_null(tmp_db_path):
    cal = TradingCalendar()
    bars = make_bars("AAA", n_bars=390, seed=1)
    store = ForwardReturnStore(tmp_db_path)
    store.precompute("AAA", bars, cal, horizons=[5])
    panel = store.get_panel(["AAA"], date(2024, 1, 2), date(2024, 1, 2), horizon=5)
    got = panel["AAA"].reindex(bars.index)
    assert got.iloc[-5:].isna().all()  # last h bars cannot look ahead within session


def test_does_not_cross_overnight_gap(tmp_db_path):
    cal = TradingCalendar()
    bars = make_bars("AAA", n_bars=780, seed=1)  # two sessions
    store = ForwardReturnStore(tmp_db_path)
    store.precompute("AAA", bars, cal, horizons=[3])
    panel = store.get_panel(["AAA"], date(2024, 1, 2), date(2024, 1, 5), horizon=3)
    got = panel["AAA"].reindex(bars.index)
    sid = cal.session_id(bars.index)
    last3_of_s1 = bars.index[sid == sid.iloc[0]][-3:]
    assert got.loc[last3_of_s1].isna().all()


def test_panel_multi_symbol_columns(tmp_db_path):
    cal = TradingCalendar()
    store = ForwardReturnStore(tmp_db_path)
    for s in ["AAA", "BBB"]:
        store.precompute(s, make_bars(s, n_bars=390, seed=1), cal, horizons=[1])
    panel = store.get_panel(["AAA", "BBB"], date(2024, 1, 2), date(2024, 1, 2), horizon=1)
    assert set(panel.columns) == {"AAA", "BBB"}
    assert str(panel.index.tz) == "UTC"
