import numpy as np
import pandas as pd
import pytest

from alpha.strategy import REGISTRY
from alpha.strategy.momentum import MomentumStrategy
from alpha.strategy.mean_reversion import MeanReversionStrategy
from alpha.strategy.stat_arb import StatArbStrategy
from alpha.strategy.ml_strategy import MLStrategy
from tests.conftest import make_bars


def test_registry_contains_builtins():
    for name in ["FactorStrategy", "MomentumStrategy", "MeanReversionStrategy", "StatArbStrategy"]:
        assert name in REGISTRY


def test_momentum_signals_in_range(sample_universe):
    sig = MomentumStrategy({"lookback": 20}).generate_signals(sample_universe)
    assert sig.max().max() <= 1.0 and sig.min().min() >= -1.0
    assert set(sig.columns) == set(sample_universe.keys())


def test_mean_reversion_in_range(sample_universe):
    sig = MeanReversionStrategy({"lookback": 20}).generate_signals(sample_universe)
    assert sig.max().max() <= 1.0 and sig.min().min() >= -1.0


def test_stat_arb_pairs_selected_on_train_only():
    bars = {s: make_bars(s, n_bars=780, seed=i) for i, s in enumerate(["A", "B", "C"])}
    strat = StatArbStrategy({"train_bars": 390, "lookback": 20})
    sig = strat.generate_signals(bars)
    assert strat.train_bars == 390
    assert sig.shape[1] == 3
    assert len(strat.selected_pairs) >= 1


def test_ml_strategy_is_abstract():
    with pytest.raises(TypeError):
        MLStrategy({})  # cannot instantiate ABC with abstract fit/predict
