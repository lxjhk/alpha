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
from alpha.service.worker import _drain_once, _worker_loop, run_worker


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


def _bad_cfg() -> ExperimentConfig:
    """A config whose empty universe makes the runner raise RuntimeError."""
    return ExperimentConfig.model_validate({
        "experiment": {"name": "bad", "universe": [],
                       "start_date": date(2024, 1, 2), "end_date": date(2024, 1, 3)},
        "strategy": {"class": "FactorStrategy", "params": {"expr": "returns(close,1)"}},
        "eval": {"ic_mode": "cross_sectional", "horizons": [1]},
    })


def test_drain_once_failing_job_does_not_propagate(tmp_results_dir: Path):
    """A failing experiment must NOT kill the worker: _drain_once swallows the
    re-raised runner exception, stamps the marker complete, and returns True."""
    q = JobQueue(tmp_results_dir)
    q.enqueue("badjob", _bad_cfg())
    runner = ExperimentRunner(_FakeFeed({}, {}), tmp_results_dir)

    # Must NOT raise even though the runner re-raises on failure.
    claimed = _drain_once(q, runner)
    assert claimed is True
    meta = json.loads((tmp_results_dir / "badjob" / "meta.json").read_text())
    assert meta["status"] == "failed"
    # running marker still removed so the job is not reprocessed forever
    assert not (tmp_results_dir / "_queue" / "running" / "badjob.json").exists()


def test_drain_failure_isolation_one_bad_others_complete(tmp_results_dir: Path, tmp_path: Path):
    """run drain over a mix: the bad config fails, the good ones complete, and
    the worker (drain loop) does not die — drain returns normally."""
    db = tmp_path / "data.duckdb"
    symbols = _seed_data_db(db)
    q = JobQueue(tmp_results_dir)
    q.enqueue("bad0", _bad_cfg())
    q.enqueue("good0", _cfg(symbols))
    q.enqueue("good1", _cfg(symbols))

    # drain=True must return even though bad0 fails.
    run_worker(tmp_results_dir, db, n_workers=1, poll_interval=0.05, drain=True)

    bad_meta = json.loads((tmp_results_dir / "bad0" / "meta.json").read_text())
    assert bad_meta["status"] == "failed"
    for eid in ("good0", "good1"):
        meta = json.loads((tmp_results_dir / eid / "meta.json").read_text())
        assert meta["status"] == "completed"
    assert not list((tmp_results_dir / "_queue" / "running").glob("*.json"))


def test_daemon_idle_cycle_requeues_stale_jobs(tmp_results_dir: Path, tmp_path: Path):
    """In daemon mode (drain=False), the idle branch must call requeue_stale()
    so a hard-crashed child's running/ marker is recovered. We age a running
    marker, then run one daemon idle cycle in-process and assert it requeues."""
    import os
    import time

    db = tmp_path / "data.duckdb"
    q = JobQueue(tmp_results_dir)
    # Simulate a crashed worker: a job sitting in running/ with no live process.
    q.enqueue("stale", _bad_cfg())
    q.claim()  # moves stale -> running/
    running = tmp_results_dir / "_queue" / "running" / "stale.json"
    old = time.time() - 10_000
    os.utime(running, (old, old))

    # One daemon idle cycle: claim()==None -> requeue_stale (timeout small) -> sleep.
    # max_idle_cycles=1 makes the otherwise-forever daemon loop terminate for the test.
    _worker_loop(str(tmp_results_dir), str(db), poll_interval=0.0, drain=False,
                 max_idle_cycles=1, stale_timeout_s=1800.0)

    # The stale running marker must have been moved back to pending for retry.
    assert (tmp_results_dir / "_queue" / "pending" / "stale.json").exists()
    assert not running.exists()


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


# ---------------------------------------------------------------------------
# Teeth test for Fix 2: heartbeated running marker is NOT requeued; stale one IS.
#
# The property tested: "an actively-running long job is not requeued."
# We exercise JobQueue.heartbeat() directly (the mechanism _drain_once uses
# via its background thread) rather than spawning a real long-running child —
# this makes the test fast, deterministic, and isolated.
# ---------------------------------------------------------------------------

def test_heartbeated_running_marker_is_not_requeued(tmp_results_dir: Path):
    """A running marker that is heartbeated (mtime kept fresh) must NOT be
    requeued even after the stale timeout has nominally elapsed.

    Teeth: before Fix 2, there was no heartbeat mechanism — only stale markers
    were distinguished from live ones by the initial claim-time mtime, which was
    never refreshed. A long job (> timeout_s) would always get requeued.
    This test verifies that heartbeat() refreshes the mtime so requeue_stale
    does NOT fire for an actively-running job.
    """
    import os
    import time

    q = JobQueue(tmp_results_dir)
    q.enqueue("live_job", _bad_cfg())
    q.claim()  # moves live_job -> running/
    running = tmp_results_dir / "_queue" / "running" / "live_job.json"
    assert running.exists()

    # Age the marker to look stale (beyond the timeout window)
    ancient = time.time() - 10_000
    os.utime(running, (ancient, ancient))

    # Heartbeat refreshes the mtime to "now"
    q.heartbeat("live_job")

    # requeue_stale with a 1-second window: the heartbeated marker is fresh → NOT requeued
    n = q.requeue_stale(timeout_s=1.0)
    assert n == 0, (
        f"requeued {n} jobs; expected 0 — heartbeated running marker must not be requeued"
    )
    assert running.exists(), "running marker must still exist after heartbeat + requeue_stale"
    assert not (tmp_results_dir / "_queue" / "pending" / "live_job.json").exists()


def test_stale_running_marker_without_heartbeat_is_requeued(tmp_results_dir: Path):
    """A running marker that is NOT heartbeated (mtime left stale) IS requeued.

    Paired with the heartbeat test above: confirms the stale path still works
    so we haven't broken recovery of genuinely crashed workers.
    """
    import os
    import time

    q = JobQueue(tmp_results_dir)
    q.enqueue("stale_job", _bad_cfg())
    q.claim()  # moves stale_job -> running/
    running = tmp_results_dir / "_queue" / "running" / "stale_job.json"

    # Age the marker past the timeout — no heartbeat
    ancient = time.time() - 10_000
    os.utime(running, (ancient, ancient))

    n = q.requeue_stale(timeout_s=1.0)
    assert n == 1, f"expected 1 requeue; got {n}"
    assert not running.exists()
    assert (tmp_results_dir / "_queue" / "pending" / "stale_job.json").exists()
