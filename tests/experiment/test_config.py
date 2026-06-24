from datetime import date
from pathlib import Path

import pytest

from alpha.experiment.config import ExperimentConfig


def _yaml_text() -> str:
    return """
experiment:
  name: reversal_5m
  universe: [AAPL, MSFT, NVDA]
  start_date: 2024-01-02
  end_date: 2024-06-30
  oos_split_date: 2024-05-01
  seed: 7
strategy:
  class: FactorStrategy
  params: {expr: "ts_zscore(-returns(close,5),60)"}
eval:
  ic_mode: cross_sectional
  horizons: [1, 5, 10]
  walk_forward: {train_bars: 7800, test_bars: 1950, step: 1950}
universe_filter: {min_adv_usd: 5000000}
portfolio: {initial_capital: 500000, position_sizing: equal_weight, max_positions: 10, rebalance_freq: daily}
costs: {commission_bps: 1.0, slippage_bps: 2.0}
"""


def test_from_yaml_parses_all_blocks(tmp_path: Path):
    p = tmp_path / "x.yaml"
    p.write_text(_yaml_text())
    cfg = ExperimentConfig.from_yaml(p)
    assert cfg.experiment.name == "reversal_5m"
    assert cfg.experiment.seed == 7
    assert cfg.experiment.oos_split_date == date(2024, 5, 1)
    # 'class' is a reserved keyword -> aliased to class_name
    assert cfg.strategy.class_name == "FactorStrategy"
    assert cfg.strategy.params["expr"] == "ts_zscore(-returns(close,5),60)"
    assert cfg.eval.ic_mode == "cross_sectional"
    assert cfg.eval.horizons == [1, 5, 10]
    assert cfg.eval.walk_forward.train_bars == 7800
    assert cfg.universe_filter.min_adv_usd == 5_000_000
    assert cfg.portfolio.position_sizing == "equal_weight"
    assert cfg.costs.slippage_bps == 2.0


def test_defaults_applied_when_blocks_omitted(tmp_path: Path):
    p = tmp_path / "min.yaml"
    p.write_text(
        "experiment:\n"
        "  name: m\n"
        "  universe: [AAPL]\n"
        "  start_date: 2024-01-02\n"
        "  end_date: 2024-01-31\n"
        "strategy:\n"
        "  class: MomentumStrategy\n"
    )
    cfg = ExperimentConfig.from_yaml(p)
    assert cfg.experiment.seed == 42
    assert cfg.experiment.oos_split_date is None
    assert cfg.eval.ic_mode == "auto"
    assert cfg.eval.horizons == [1, 5, 10, 20]
    assert cfg.eval.walk_forward is None
    assert cfg.portfolio.position_sizing == "signal_proportional"
    assert cfg.costs.commission_bps == 0.0


def test_resolved_universe_inline(tmp_path: Path):
    p = tmp_path / "x.yaml"
    p.write_text(_yaml_text())
    cfg = ExperimentConfig.from_yaml(p)
    assert cfg.resolved_universe() == ["AAPL", "MSFT", "NVDA"]


def test_resolved_universe_from_file(tmp_path: Path):
    uni_dir = tmp_path / "universes"
    uni_dir.mkdir()
    (uni_dir / "tech.txt").write_text("AAPL\nMSFT\n# comment\n\nNVDA\n")
    p = tmp_path / "x.yaml"
    p.write_text(
        "experiment:\n"
        "  name: m\n"
        "  universe_file: tech.txt\n"
        "  start_date: 2024-01-02\n"
        "  end_date: 2024-01-31\n"
        "strategy:\n"
        "  class: MomentumStrategy\n"
    )
    cfg = ExperimentConfig.from_yaml(p)
    assert cfg.resolved_universe(base_dir=uni_dir) == ["AAPL", "MSFT", "NVDA"]


def test_resolved_universe_requires_one_source(tmp_path: Path):
    p = tmp_path / "bad.yaml"
    p.write_text(
        "experiment:\n"
        "  name: m\n"
        "  start_date: 2024-01-02\n"
        "  end_date: 2024-01-31\n"
        "strategy:\n"
        "  class: MomentumStrategy\n"
    )
    cfg = ExperimentConfig.from_yaml(p)
    with pytest.raises(ValueError):
        cfg.resolved_universe(base_dir=tmp_path)


def test_config_hash_is_deterministic_and_sensitive(tmp_path: Path):
    p = tmp_path / "x.yaml"
    p.write_text(_yaml_text())
    cfg = ExperimentConfig.from_yaml(p)
    h1 = cfg.config_hash()
    cfg2 = ExperimentConfig.from_yaml(p)
    assert cfg.config_hash() == h1 == cfg2.config_hash()
    cfg2.experiment.seed = 999
    assert cfg2.config_hash() != h1
    assert len(h1) == 32  # md5 hexdigest


def test_invalid_position_sizing_rejected(tmp_path: Path):
    p = tmp_path / "bad.yaml"
    p.write_text(
        "experiment:\n"
        "  name: m\n"
        "  universe: [AAPL]\n"
        "  start_date: 2024-01-02\n"
        "  end_date: 2024-01-31\n"
        "strategy:\n"
        "  class: MomentumStrategy\n"
        "portfolio:\n"
        "  position_sizing: INVALID\n"
    )
    with pytest.raises(Exception):
        ExperimentConfig.from_yaml(p)


def test_invalid_rebalance_freq_rejected(tmp_path: Path):
    p = tmp_path / "bad.yaml"
    p.write_text(
        "experiment:\n"
        "  name: m\n"
        "  universe: [AAPL]\n"
        "  start_date: 2024-01-02\n"
        "  end_date: 2024-01-31\n"
        "strategy:\n"
        "  class: MomentumStrategy\n"
        "portfolio:\n"
        "  rebalance_freq: INVALID\n"
    )
    with pytest.raises(Exception):
        ExperimentConfig.from_yaml(p)


def test_invalid_ic_mode_rejected(tmp_path: Path):
    p = tmp_path / "bad.yaml"
    p.write_text(
        "experiment:\n"
        "  name: m\n"
        "  universe: [AAPL]\n"
        "  start_date: 2024-01-02\n"
        "  end_date: 2024-01-31\n"
        "strategy:\n"
        "  class: MomentumStrategy\n"
        "eval:\n"
        "  ic_mode: INVALID\n"
    )
    with pytest.raises(Exception):
        ExperimentConfig.from_yaml(p)


def test_missing_required_field_raises(tmp_path: Path):
    p = tmp_path / "bad.yaml"
    # Missing start_date
    p.write_text(
        "experiment:\n"
        "  name: m\n"
        "  universe: [AAPL]\n"
        "  end_date: 2024-01-31\n"
        "strategy:\n"
        "  class: MomentumStrategy\n"
    )
    with pytest.raises(Exception):
        ExperimentConfig.from_yaml(p)
