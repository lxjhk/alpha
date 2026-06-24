from datetime import date

import pandas as pd

from alpha.data.calendar import TradingCalendar
from alpha.data.forward_returns import ForwardReturnStore
from alpha.signal.ic_decay import compute_ic_decay
from tests.conftest import make_bars


def test_ic_decay_indexed_by_horizon(tmp_db_path):
    cal = TradingCalendar()
    store = ForwardReturnStore(tmp_db_path)
    syms = [f"S{i:02d}" for i in range(25)]
    bars = {s: make_bars(s, n_bars=390, seed=i) for i, s in enumerate(syms)}
    for s in syms:
        store.precompute(s, bars[s], cal, horizons=[1, 5, 10])
    sig = pd.DataFrame({s: bars[s]["close"].pct_change() for s in syms})
    decay = compute_ic_decay(
        sig, store, syms, date(2024, 1, 2), date(2024, 1, 2),
        mode="cross_sectional", horizons=[1, 5, 10],
    )
    assert list(decay.index) == [1, 5, 10]
    assert decay.notna().any()
