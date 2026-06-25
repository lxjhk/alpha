"""Tests for alpha.service.worker — run_worker + _drain_once.

TDD approach (per task brief):
  * _drain_once tested in-process with a _FakeFeed (no child processes).
  * run_worker tested end-to-end with real child processes + a seeded data.duckdb.
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from alpha.data.cache import DataCache
from alpha.data.calendar import TradingCalendar
from alpha.data.forward_returns import ForwardReturnStore
from alpha.experiment.config import ExperimentConfig
from alpha.experiment.runner import ExperimentRunner
from alpha.service.jobqueue import JobQueue
from alpha.service.worker import _drain_once, run_worker


# ---------------------------------------------------------------------------
# Minimal in-process fake feed (no process boundary)
# ---------------------------------------------------------------------------

class _FakeFeed:
    def __init__(self, bars, fwd):
        self._bars, self._fwd = bars, fwd

    def get_universe(self, symbols, start, end, min_adv_usd=10_000_000):
        return {s: self._bars[s] for s in symbols if s in self._bars}

    @property
    def fwd_store(self):
        outer = self

        class _S:
            def get_panel(self, symbols, start, end, horizon):
                return outer._fwd[horizon][symbols]

        return _S()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _universe():
    symbols = [f"S{i}" for i in range(25)]
    # Two sessions: Jan 2 + Jan 3 so the DB covers [2024-01-02, 2024-01-03]
    # (DataCache.get returns None if ANY requested day is absent from cached_dates)
    idx_day1 = pd.date_range("2024-01-02 09:30", periods=120, freq="1min", tz="UTC")
    idx_day2 = pd.date_range("2024-01-03 09:30", periods=120, freq="1min", tz="UTC")
    idx = idx_day1.append(idx_day2)
    n = len(idx)
    rng = np.random.default_rng(0)
    bars, fwd = {}, {h: pd.DataFrame(index=idx, columns=symbols, dtype=float) for h in [1, 5]}
    for s in symbols:
        close = 100 + np.cumsum(rng.normal(0, 0.1, n))
        bars[s] = pd.DataFrame(
            {"open": close, "high": close + 0.1, "low": close - 0.1, "close": close,
             "volume": rng.integers(1_000_000, 5_000_000, n).astype(float)},
            index=idx,
        )
        for h in [1, 5]:
            fwd[h][s] = bars[s]["close"].pct_change(h).shift(-h)
    return symbols, bars, fwd


def _seed_data_db(db_path: Path) -> list[str]:
    """Write real bars + forward returns so DataFeed.from_paths works in child processes.

    Seeds two sessions (Jan 2 + Jan 3 2024) covering the full [2024-01-02, 2024-01-03]
    range used in experiment configs.
    """
    symbols, bars, _ = _universe()
    cache = DataCache(db_path, read_only=False)
    fwd_store = ForwardReturnStore(db_path, read_only=False)
    calendar = TradingCalendar()
    for s in symbols:
        cache.put(s, bars[s])
        fwd_store.precompute(s, bars[s], calendar, horizons=[1, 5])
    return symbols


def _cfg(symbols) -> ExperimentConfig:
    return ExperimentConfig.model_validate({
        "experiment": {"name": "w", "universe": symbols,
                       "start_date": date(2024, 1, 2), "end_date": date(2024, 1, 3)},
        "strategy": {"class": "FactorStrategy", "params": {"expr": "ts_zscore(-returns(close,5),20)"}},
        "eval": {"ic_mode": "cross_sectional", "horizons": [1, 5]},
    })


# ---------------------------------------------------------------------------
# _drain_once — in-process, no child processes
# ---------------------------------------------------------------------------

def test_drain_once_runs_and_completes_one_job(tmp_results_dir: Path):
    symbols, bars, fwd = _universe()
    q = JobQueue(tmp_results_dir)
    q.enqueue("wjob", _cfg(symbols))
    runner = ExperimentRunner(_FakeFeed(bars, fwd), tmp_results_dir)

    claimed = _drain_once(q, runner)
    assert claimed is True
    meta = json.loads((tmp_results_dir / "wjob" / "meta.json").read_text())
    assert meta["status"] == "completed"
    # running marker removed on complete
    assert not (tmp_results_dir / "_queue" / "running" / "wjob.json").exists()


def test_drain_once_returns_false_when_empty(tmp_results_dir: Path):
    q = JobQueue(tmp_results_dir)
    runner = ExperimentRunner(_FakeFeed({}, {}), tmp_results_dir)
    assert _drain_once(q, runner) is False


# ---------------------------------------------------------------------------
# run_worker — real multiprocessing, real DataFeed.from_paths
# ---------------------------------------------------------------------------

def test_run_worker_drain_processes_all_then_exits(tmp_results_dir: Path, tmp_path: Path):
    db = tmp_path / "data.duckdb"
    symbols = _seed_data_db(db)
    q = JobQueue(tmp_results_dir)
    for i in range(3):
        q.enqueue(f"wjob{i}", _cfg(symbols))

    # drain=True: process the 3 jobs across real worker processes, then return.
    run_worker(tmp_results_dir, db, n_workers=2, poll_interval=0.05, drain=True)

    for i in range(3):
        meta = json.loads((tmp_results_dir / f"wjob{i}" / "meta.json").read_text())
        assert meta["status"] == "completed"
    # all running markers cleared
    assert not list((tmp_results_dir / "_queue" / "running").glob("*.json"))
