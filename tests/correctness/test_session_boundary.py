"""Session-boundary invariants (contract §9): fwd return NULL at session end;
ts operators do not span the overnight gap."""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from alpha.data.calendar import TradingCalendar
from alpha.data.forward_returns import ForwardReturnStore
from alpha.factors import ops
from tests.conftest import make_bars


def test_fwd_return_null_at_session_end(tmp_db_path):
    cal = TradingCalendar()
    bars = make_bars("A", n_bars=780, seed=1)  # two sessions
    store = ForwardReturnStore(tmp_db_path)
    store.precompute("A", bars, cal, horizons=[5])
    panel = store.get_panel(["A"], date(2024, 1, 2), date(2024, 1, 5), horizon=5)
    got = panel["A"].reindex(bars.index)
    sid = cal.session_id(bars.index)
    last5_s1 = bars.index[sid == sid.iloc[0]][-5:]
    # Guard against a vacuous pass: if the fixture date range ever drifts the
    # panel could be empty and isna().all() would pass trivially. Require that
    # the panel has data and the slice under test is exactly the last 5 bars.
    assert not panel["A"].dropna().empty, "panel has no forward returns at all"
    assert len(last5_s1) == 5
    assert got.loc[last5_s1].isna().all()


def test_ts_ops_do_not_cross_overnight_gap():
    idx = pd.date_range("2024-01-02 14:30", periods=6, freq="1min", tz="UTC")
    p = pd.DataFrame({"A": [1.0, 1.0, 1.0, 99.0, 99.0, 99.0]}, index=idx)
    sid = pd.Series(["d1", "d1", "d1", "d2", "d2", "d2"], index=idx)
    m = ops.ts_mean(p, 3, session_id=sid)
    assert m["A"].iloc[3] == 99.0  # first bar of session 2 sees only itself
    d = ops.ts_delta(p, 1, session_id=sid)
    assert np.isnan(d["A"].iloc[3])  # no in-session predecessor across the gap
