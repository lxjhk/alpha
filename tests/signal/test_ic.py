import numpy as np
import pandas as pd

from alpha.signal.ic import (
    compute_cs_ic, compute_ts_ic, compute_ic, compute_ic_stats, ICStats, BARS_PER_YEAR,
)


def _panel(n_ts, n_sym, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-02 14:30", periods=n_ts, freq="1min", tz="UTC")
    cols = [f"S{i}" for i in range(n_sym)]
    return pd.DataFrame(rng.normal(size=(n_ts, n_sym)), index=idx, columns=cols)


def test_bars_per_year_constant():
    assert BARS_PER_YEAR == 252 * 390


def test_cs_ic_perfect_positive():
    fwd = _panel(10, 25, seed=1)
    ic = compute_cs_ic(fwd, fwd, min_xs=20)
    assert (ic.dropna() > 0.99).all()


def test_cs_ic_perfect_negative():
    fwd = _panel(10, 25, seed=1)
    ic = compute_cs_ic(-fwd, fwd, min_xs=20)
    assert (ic.dropna() < -0.99).all()


def test_cs_ic_requires_min_xs():
    fwd = _panel(10, 5, seed=1)  # only 5 symbols < 20
    ic = compute_cs_ic(fwd, fwd, min_xs=20)
    assert ic.isna().all()


def test_ts_ic_perfect_positive():
    fwd = _panel(100, 3, seed=2)
    ic = compute_ts_ic(fwd, fwd)
    assert (ic.dropna() > 0.99).all()


def test_compute_ic_auto_cross_sectional_for_large_universe():
    fwd = _panel(10, 25, seed=3)
    series, mode = compute_ic(fwd, fwd, mode="auto", min_xs=20)
    assert mode == "cross_sectional"


def test_compute_ic_auto_time_series_for_small_universe():
    fwd = _panel(50, 3, seed=4)
    series, mode = compute_ic(fwd, fwd, mode="auto", min_xs=20)
    assert mode == "time_series"


def test_compute_ic_stats_shape():
    ic = pd.Series([0.1, 0.2, -0.05, 0.15, 0.05])
    stats = compute_ic_stats(ic)
    assert isinstance(stats, ICStats)
    assert stats.n_obs == 5
    np.testing.assert_allclose(stats.mean_ic, ic.mean())
    assert 0.0 <= stats.pct_positive <= 1.0


def test_compute_ic_stats_ir_and_t_stat_numeric():
    ic = pd.Series([0.1, 0.2, -0.05, 0.15, 0.05])
    n = len(ic)
    mean = ic.mean()
    std = ic.std(ddof=1)
    expected_ir = mean / std * np.sqrt(BARS_PER_YEAR)
    expected_t = mean / std * np.sqrt(n)
    stats = compute_ic_stats(ic)
    np.testing.assert_allclose(stats.std_ic, std, rtol=1e-12)
    np.testing.assert_allclose(stats.ir, expected_ir, rtol=1e-12)
    np.testing.assert_allclose(stats.t_stat, expected_t, rtol=1e-12)


def test_compute_ic_stats_all_nan_empty():
    stats = compute_ic_stats(pd.Series([np.nan, np.nan]))
    assert isinstance(stats, ICStats)
    assert stats.n_obs == 0
    assert np.isnan(stats.mean_ic)
    assert np.isnan(stats.ir)
    assert np.isnan(stats.t_stat)


def test_compute_ic_explicit_cross_sectional_mode():
    fwd = _panel(10, 25, seed=5)
    series, mode = compute_ic(fwd, fwd, mode="cross_sectional", min_xs=20)
    assert mode == "cross_sectional"


def test_compute_ic_explicit_time_series_mode():
    fwd = _panel(50, 25, seed=6)  # large universe, but mode forced
    series, mode = compute_ic(fwd, fwd, mode="time_series", min_xs=20)
    assert mode == "time_series"
