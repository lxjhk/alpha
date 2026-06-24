import numpy as np
import pandas as pd
import pytest

from alpha.factors.strategy import FactorStrategy
from alpha.strategy import REGISTRY
from alpha.strategy import (
    FactorStrategy as FactorStrategyFromPackage,
    MLStrategy as MLStrategyFromPackage,
)
from alpha.strategy.momentum import MomentumStrategy, _close_panel, _session_id
from alpha.strategy.mean_reversion import MeanReversionStrategy
from alpha.strategy.stat_arb import StatArbStrategy
from alpha.strategy.ml_strategy import MLStrategy
from tests.conftest import make_bars


def test_registry_contains_builtins():
    for name in ["FactorStrategy", "MomentumStrategy", "MeanReversionStrategy", "StatArbStrategy"]:
        assert name in REGISTRY


def test_registry_resolves_names_to_correct_classes():
    assert REGISTRY["FactorStrategy"] is FactorStrategy
    assert REGISTRY["MomentumStrategy"] is MomentumStrategy
    assert REGISTRY["MeanReversionStrategy"] is MeanReversionStrategy
    assert REGISTRY["StatArbStrategy"] is StatArbStrategy
    # MLStrategy is abstract -> never an instantiable registry entry.
    assert "MLStrategy" not in REGISTRY


def test_factor_and_ml_importable_from_package():
    # Spec requires both to be importable as `from alpha.strategy import ...`.
    assert FactorStrategyFromPackage is FactorStrategy
    assert MLStrategyFromPackage is MLStrategy


def test_momentum_signals_in_range(sample_universe):
    sig = MomentumStrategy({"lookback": 20}).generate_signals(sample_universe)
    assert sig.max().max() <= 1.0 and sig.min().min() >= -1.0
    assert set(sig.columns) == set(sample_universe.keys())


def test_mean_reversion_in_range(sample_universe):
    sig = MeanReversionStrategy({"lookback": 20}).generate_signals(sample_universe)
    assert sig.max().max() <= 1.0 and sig.min().min() >= -1.0


def test_mean_reversion_is_session_aware_no_overnight_bleed():
    """The rolling z-score must reset at each session boundary.

    With 2 sessions (780 bars = 2 x 390) and lookback 20:
      - At the FIRST bar of session 2, a session-aware z-score has only a single
        observation (min_periods=2 unmet) -> NaN -> 0.0 (flat). If the window bled
        across the overnight gap it would have a full lookback of session-1 data
        and produce a NON-zero signal. We assert the first session-2 bar is 0.0.
      - A few bars into session 2, the session-aware signal must equal -z computed
        on session-2 data ALONE. If it bled, it would mix in session-1 prices and
        differ. We assert exact equivalence to the session-2-only computation.

    This test FAILS if session-awareness (session_id grouping) is removed.
    """
    from alpha.factors import ops

    bars = {s: make_bars(s, n_bars=780, seed=i) for i, s in enumerate(["P", "Q", "R"])}
    close = _close_panel(bars)
    sid = _session_id(close.index)
    assert sid.nunique() == 2, "fixture must span exactly two sessions"

    second_session = sid.unique()[1]
    s2_start = int(np.argmax((sid == second_session).to_numpy()))

    sig = MeanReversionStrategy({"lookback": 20}).generate_signals(bars)

    # (1) First bar of session 2 must be flat (session-aware -> NaN -> 0.0).
    assert (sig.iloc[s2_start] == 0.0).all(), (
        "first bar of session 2 is non-zero: overnight gap bled into the window"
    )

    # (2) A few bars into session 2, signal must match a session-2-ONLY computation.
    probe = s2_start + 5
    s2_only = close.iloc[s2_start:]
    z_isolated = ops.ts_zscore(s2_only, 20, session_id=None)
    expected = (-z_isolated).clip(-1.0, 1.0).fillna(0.0).iloc[5]
    pd.testing.assert_series_equal(sig.iloc[probe], expected, check_names=False)

    # Sanity: a bleeding (non-session-aware) computation would DIFFER here, so the
    # test above genuinely discriminates session-awareness.
    z_bleed = ops.ts_zscore(close, 20, session_id=None)
    bleed_sig = (-z_bleed).clip(-1.0, 1.0).fillna(0.0).iloc[probe]
    assert not np.allclose(bleed_sig.to_numpy(), expected.to_numpy()), (
        "test does not discriminate: bleed and session-aware happen to match"
    )


def _stat_arb_split_corr_bars(n_bars: int = 780, train_bars: int = 390):
    """Two-session bars where the top |corr| pair on the TRAIN window (A,B)
    differs from the top pair on the FULL window (A,C).

    Construction (stationary sinusoid factors so correlations are strict, not
    tied at 1.0 as trending random walks would be):
      - f1, f2 are two out-of-phase sine factors.
      - TRAIN: A and B both track f1 (|corr| ~ 0.998); C is mostly f2.
      - TEST:  B switches to f2 and C switches to f1 (~A), so over the FULL
        window A and C are the most correlated pair.
    A look-ahead-free selector (train-only) must pick (A,B); a leaky one that
    used the full sample would pick (A,C).
    """
    idx = pd.date_range("2024-01-02 14:30", periods=n_bars, freq="1min", tz="UTC")
    rng = np.random.default_rng(42)
    tt = np.linspace(0, 8 * np.pi, n_bars)
    f1 = np.sin(tt)
    f2 = np.sin(tt + 1.7)

    a = 100 + 3 * f1 + rng.normal(0, 0.1, n_bars)
    b = np.empty(n_bars)
    c = np.empty(n_bars)
    b[:train_bars] = 100 + 3 * f1[:train_bars] + rng.normal(0, 0.1, train_bars)
    c[:train_bars] = (
        0.7 * (100 + 3 * f2[:train_bars])
        + 0.3 * (100 + 3 * f1[:train_bars])
        + rng.normal(0, 0.1, train_bars)
    )
    b[train_bars:] = 100 + 3 * f2[train_bars:] + rng.normal(0, 0.1, n_bars - train_bars)
    c[train_bars:] = 100 + 3 * f1[train_bars:] + rng.normal(0, 0.1, n_bars - train_bars)

    def _mk(arr):
        return pd.DataFrame(
            {"open": arr, "high": arr * 1.001, "low": arr * 0.999,
             "close": arr, "volume": 1000.0},
            index=idx,
        )

    return {"A": _mk(a), "B": _mk(b), "C": _mk(c)}


def test_stat_arb_pairs_selected_on_train_only():
    bars = {s: make_bars(s, n_bars=780, seed=i) for i, s in enumerate(["A", "B", "C"])}
    strat = StatArbStrategy({"train_bars": 390, "lookback": 20})
    sig = strat.generate_signals(bars)
    assert strat.train_bars == 390
    assert sig.shape[1] == 3
    assert len(strat.selected_pairs) >= 1


def test_stat_arb_uses_train_window_pair_not_full_sample():
    """Pair selection must use ONLY the train window, never the test window.

    The fixture is built so the top pair over TRAIN is (A,B) but the top pair
    over the FULL sample is (A,C). A correct (look-ahead-free) selector picks
    (A,B); a leaky one that peeked at the test window would pick (A,C).

    This test FAILS if pair selection used full-sample data.
    """
    bars = _stat_arb_split_corr_bars(n_bars=780, train_bars=390)
    strat = StatArbStrategy({"train_bars": 390, "lookback": 20})
    strat.generate_signals(bars)

    selected = {frozenset(p) for p in strat.selected_pairs}
    assert frozenset({"A", "B"}) in selected, (
        f"expected the train-window pair (A,B); got {strat.selected_pairs}"
    )
    assert frozenset({"A", "C"}) not in selected, (
        "selected the full-sample pair (A,C): pair selection leaked the test window"
    )

    # Guard: confirm the fixture really separates train-top from full-top, so
    # this test genuinely discriminates train-only selection.
    close = _close_panel(bars)
    train_top = strat._select_pairs(close.iloc[:390])
    full_top = strat._select_pairs(close)
    assert frozenset(train_top[0]) == frozenset({"A", "B"})
    assert frozenset(full_top[0]) == frozenset({"A", "C"})


def test_ml_strategy_is_abstract():
    with pytest.raises(TypeError):
        MLStrategy({})  # cannot instantiate ABC with abstract fit/predict
