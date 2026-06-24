import numpy as np
import pandas as pd

from alpha.factors import ops


def _panel(data, index=None):
    n = len(next(iter(data.values())))
    idx = index if index is not None else pd.date_range(
        "2024-01-02 14:30", periods=n, freq="1min", tz="UTC"
    )
    return pd.DataFrame(data, index=idx)


def test_rank_cross_sectional_per_row():
    p = _panel({"A": [1.0, 4.0], "B": [2.0, 1.0], "C": [3.0, 8.0]})
    r = ops.rank(p)
    assert r.loc[r.index[0], "A"] < r.loc[r.index[0], "B"] < r.loc[r.index[0], "C"]


def test_zscore_cross_sectional_mean_zero():
    p = _panel({"A": [1.0], "B": [2.0], "C": [3.0]})
    z = ops.zscore(p)
    np.testing.assert_allclose(z.iloc[0].mean(), 0.0, atol=1e-12)


def test_demean_subtracts_row_mean():
    p = _panel({"A": [1.0], "B": [3.0]})
    d = ops.demean(p)
    np.testing.assert_allclose(d.iloc[0].values, [-1.0, 1.0])


def test_scale_to_unit_gross():
    p = _panel({"A": [1.0], "B": [-3.0]})
    s = ops.scale(p, target_gross=1.0)
    np.testing.assert_allclose(s.iloc[0].abs().sum(), 1.0)


def test_returns_one_bar():
    p = _panel({"A": [100.0, 110.0, 99.0]})
    r = ops.returns(p, w=1)
    np.testing.assert_allclose(r["A"].iloc[1], 0.10, rtol=1e-9)


def test_ts_mean_resets_per_session():
    idx = pd.date_range("2024-01-02 14:30", periods=6, freq="1min", tz="UTC")
    p = _panel({"A": [1.0, 2.0, 3.0, 100.0, 200.0, 300.0]}, index=idx)
    sid = pd.Series(["d1", "d1", "d1", "d2", "d2", "d2"], index=idx)
    m = ops.ts_mean(p, 3, session_id=sid)
    assert m["A"].iloc[3] == 100.0  # first bar of session 2 sees only itself


def test_ts_delta_resets_per_session():
    idx = pd.date_range("2024-01-02 14:30", periods=4, freq="1min", tz="UTC")
    p = _panel({"A": [1.0, 2.0, 50.0, 60.0]}, index=idx)
    sid = pd.Series(["d1", "d1", "d2", "d2"], index=idx)
    d = ops.ts_delta(p, 1, session_id=sid)
    assert np.isnan(d["A"].iloc[2])  # first bar of session 2 has no in-session prior


def test_delay_shifts_within_session():
    idx = pd.date_range("2024-01-02 14:30", periods=4, freq="1min", tz="UTC")
    p = _panel({"A": [1.0, 2.0, 3.0, 4.0]}, index=idx)
    sid = pd.Series(["d1", "d1", "d2", "d2"], index=idx)
    out = ops.delay(p, 1, session_id=sid)
    assert out["A"].iloc[1] == 1.0
    assert np.isnan(out["A"].iloc[2])  # session reset


def test_winsorize_clips_tails():
    p = _panel({chr(65 + i): [float(i)] for i in range(100)})
    w = ops.winsorize(p, p=0.05)
    assert w.iloc[0].max() < 99.0


def test_dollar_volume_helper():
    bars = pd.DataFrame(
        {"open": [10, 10], "high": [12, 12], "low": [8, 8], "close": [10, 20], "volume": [100, 200]},
        index=pd.date_range("2024-01-02 14:30", periods=2, freq="1min", tz="UTC"),
    )
    dv = ops.dollar_volume(bars)
    np.testing.assert_allclose(dv.values, [1000.0, 4000.0])


def test_vwap_resets_per_session():
    idx = pd.date_range("2024-01-02 14:30", periods=4, freq="1min", tz="UTC")
    bars = pd.DataFrame(
        {
            "high": [11.0, 13.0, 21.0, 23.0],
            "low": [9.0, 11.0, 19.0, 21.0],
            "close": [10.0, 12.0, 20.0, 22.0],
            "volume": [100.0, 100.0, 100.0, 100.0],
        },
        index=idx,
    )
    sid = pd.Series(["d1", "d1", "d2", "d2"], index=idx)
    v = ops.vwap(bars, session_id=sid)
    # first bar of session 2 == its own typical price (not blended with session 1)
    typical_s2_first = (21.0 + 19.0 + 20.0) / 3.0
    np.testing.assert_allclose(v.iloc[2], typical_s2_first)


def test_neutralize_raises_on_unmapped_symbol():
    p = _panel({"A": [1.0], "B": [3.0], "C": [5.0]})
    groups = pd.Series({"A": "g1", "B": "g1"})  # C is unmapped
    try:
        ops.neutralize(p, groups)
    except ValueError as e:
        assert "C" in str(e)
    else:
        raise AssertionError("expected ValueError for unmapped symbol 'C'")
