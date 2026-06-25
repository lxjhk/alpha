"""Tests for ExperimentRunner end-to-end lifecycle."""
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from alpha.experiment.config import ExperimentConfig
from alpha.experiment.runner import ExperimentRunner


class _FakeFeed:
    """Read-only stand-in for alpha.data.feed.DataFeed used by the runner."""

    def __init__(self, bars: dict, fwd_panels: dict):
        self._bars = bars
        self._fwd = fwd_panels  # {horizon: panel}

    def get_universe(self, symbols, start, end, min_adv_usd=10_000_000):
        return {s: self._bars[s] for s in symbols if s in self._bars}

    # the runner reads forward returns through the feed's fwd_store
    @property
    def fwd_store(self):
        outer = self

        class _Store:
            def get_panel(self, symbols, start, end, horizon):
                return outer._fwd[horizon][symbols]

        return _Store()


def _make_universe(symbols, n=120, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-02 09:30", periods=n, freq="1min", tz="UTC")
    bars = {}
    for s in symbols:
        close = 100 + np.cumsum(rng.normal(0, 0.1, n))
        bars[s] = pd.DataFrame(
            {"open": close, "high": close + 0.1, "low": close - 0.1, "close": close,
             "volume": rng.integers(1_000_000, 5_000_000, n).astype(float)},
            index=idx,
        )
    fwd = {}
    for h in [1, 5, 10, 20]:
        panel = pd.DataFrame(index=idx, columns=symbols, dtype=float)
        for s in symbols:
            panel[s] = bars[s]["close"].pct_change(h).shift(-h)
        fwd[h] = panel
    return bars, fwd


def _cfg(oos: bool) -> ExperimentConfig:
    symbols = [f"S{i}" for i in range(25)]
    body = {
        "experiment": {
            "name": "runner_test",
            "universe": symbols,
            "start_date": date(2024, 1, 2),
            "end_date": date(2024, 1, 3),
            "seed": 5,
        },
        "strategy": {"class": "FactorStrategy", "params": {"expr": "ts_zscore(-returns(close,5),20)"}},
        "eval": {"ic_mode": "cross_sectional", "horizons": [1, 5, 10]},
    }
    if oos:
        body["experiment"]["oos_split_date"] = date(2024, 1, 2)  # split mid-window
    return ExperimentConfig.model_validate(body)


def _cfg_ts(symbols) -> ExperimentConfig:
    """Small universe (< min_xs) → ic_mode resolves to time_series under auto."""
    body = {
        "experiment": {
            "name": "runner_ts_test",
            "universe": list(symbols),
            "start_date": date(2024, 1, 2),
            "end_date": date(2024, 1, 3),
            "seed": 7,
        },
        "strategy": {"class": "FactorStrategy", "params": {"expr": "-returns(close,5)"}},
        "eval": {"ic_mode": "auto", "horizons": [1, 5, 10]},
    }
    return ExperimentConfig.model_validate(body)


def test_run_writes_full_artifact_set_and_completed(tmp_results_dir: Path):
    cfg = _cfg(oos=False)
    symbols = cfg.resolved_universe()
    bars, fwd = _make_universe(symbols)
    feed = _FakeFeed(bars, fwd)
    runner = ExperimentRunner(feed, tmp_results_dir)
    eid = runner.run(cfg, n_trials=3)

    d = tmp_results_dir / eid
    for fn in ["meta.json", "config.json", "metrics.json", "equity.parquet",
               "trades.parquet", "ic_series.parquet"]:
        assert (d / fn).exists(), f"missing artifact {fn}"

    meta = json.loads((d / "meta.json").read_text())
    assert meta["status"] == "completed"
    assert meta["seed"] == 5
    assert meta["n_trials"] == 3
    assert meta["code_version"]  # non-empty (git hash or "unknown")
    assert meta["data_hash"]
    assert meta["error"] is None


def test_metrics_use_exact_keys_full_only_when_no_oos(tmp_results_dir: Path):
    cfg = _cfg(oos=False)
    symbols = cfg.resolved_universe()
    bars, fwd = _make_universe(symbols)
    runner = ExperimentRunner(_FakeFeed(bars, fwd), tmp_results_dir)
    eid = runner.run(cfg)
    metrics = json.loads((tmp_results_dir / eid / "metrics.json").read_text())
    assert "ic_mean_full" in metrics
    assert "sharpe_full" in metrics
    assert "deflated_sharpe" in metrics
    assert "n_trials" in metrics
    assert metrics["ic_mode_used"] == "cross_sectional"
    # per-horizon IC decay stamped for each configured horizon (config horizons = [1,5,10])
    for h in (1, 5, 10):
        assert f"ic_decay_h{h}" in metrics
    # no split keys present
    assert not any(k.endswith("_is") or k.endswith("_oos") for k in metrics)


def test_metrics_have_is_and_oos_when_split_set(tmp_results_dir: Path):
    cfg = _cfg(oos=True)
    symbols = cfg.resolved_universe()
    bars, fwd = _make_universe(symbols)
    runner = ExperimentRunner(_FakeFeed(bars, fwd), tmp_results_dir)
    eid = runner.run(cfg)
    metrics = json.loads((tmp_results_dir / eid / "metrics.json").read_text())
    assert "ic_mean_is" in metrics and "ic_mean_oos" in metrics
    assert "sharpe_is" in metrics and "sharpe_oos" in metrics
    assert "ic_mean_full" not in metrics


def test_failure_writes_failed_status_and_error_and_reraises(tmp_results_dir: Path):
    cfg = _cfg(oos=False)
    # empty feed -> no bars -> runner stamps error AND re-raises (contract §4.3).
    # Pass an explicit id so we can locate meta.json after the exception propagates.
    runner = ExperimentRunner(_FakeFeed({}, {}), tmp_results_dir)
    eid = "failrun"
    with pytest.raises(Exception):
        runner.run(cfg, experiment_id=eid)
    meta = json.loads((tmp_results_dir / eid / "meta.json").read_text())
    assert meta["status"] == "failed"
    assert meta["error"]


def test_ts_mode_ic_stats_are_nonzero(tmp_results_dir: Path):
    """Small universe (< min_xs) → time_series IC. Stats must be NON-zero, not
    silently 0.0 (the masking-a-full-series bug). Using a 5-symbol universe with
    a momentum-reversal expr that is genuinely correlated with fwd returns."""
    symbols = [f"T{i}" for i in range(5)]  # < min_xs=20 → auto picks time_series
    bars, fwd = _make_universe(symbols, n=200, seed=11)
    cfg = _cfg_ts(symbols)
    runner = ExperimentRunner(_FakeFeed(bars, fwd), tmp_results_dir)
    eid = runner.run(cfg)
    meta = json.loads((tmp_results_dir / eid / "meta.json").read_text())
    assert meta["status"] == "completed", meta.get("error")
    metrics = json.loads((tmp_results_dir / eid / "metrics.json").read_text())
    assert metrics["ic_mode_used"] == "time_series"
    # n_obs for time_series IC == number of symbols with a valid IC (>0, not 0.0)
    assert metrics["ic_nobs_full"] > 0
    # The headline mean IC must be a real (non-degenerate) number, not 0.0
    assert metrics["ic_mean_full"] != 0.0
    # ic_series.parquet for time_series mode is an empty {ts, ic} frame (CS concept)
    ic_df = pd.read_parquet(tmp_results_dir / eid / "ic_series.parquet")
    assert list(ic_df.columns) == ["ts", "ic"]
    assert len(ic_df) == 0


def test_meta_has_seed_code_version_data_hash(tmp_results_dir: Path):
    """meta.json must carry seed, code_version (non-empty), data_hash."""
    cfg = _cfg(oos=False)
    symbols = cfg.resolved_universe()
    bars, fwd = _make_universe(symbols)
    runner = ExperimentRunner(_FakeFeed(bars, fwd), tmp_results_dir)
    eid = runner.run(cfg, n_trials=1)
    meta = json.loads((tmp_results_dir / eid / "meta.json").read_text())
    assert isinstance(meta["seed"], int)
    assert isinstance(meta["code_version"], str) and meta["code_version"]
    assert isinstance(meta["data_hash"], str) and meta["data_hash"]
