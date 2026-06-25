"""Tests for ExperimentQueue and _run_one (Task 7 — Plan B)."""
import json
import pickle
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from alpha.data.cache import DataCache
from alpha.data.calendar import TradingCalendar
from alpha.data.forward_returns import ForwardReturnStore
from alpha.experiment.config import ExperimentConfig
from alpha.experiment.executor import LocalExecutor
from alpha.experiment.queue import ExperimentQueue, _run_one
from alpha.experiment.store import ResultStore


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _seed_data_db(db_path: Path) -> list[str]:
    """Write real bars + forward returns to a data.duckdb so DataFeed.from_paths works
    inside a child process (no monkeypatching across the process boundary).

    Seeds two sessions (Jan 2 + Jan 3 2024) so the cache covers the full
    [2024-01-02, 2024-01-03] range used in configs (DataCache.get returns None
    if ANY requested day is absent from cached_dates).
    """
    symbols = [f"S{i}" for i in range(25)]
    # Two sessions: Jan 2 09:30 UTC (120 bars) + Jan 3 09:30 UTC (120 bars)
    idx_day1 = pd.date_range("2024-01-02 09:30", periods=120, freq="1min", tz="UTC")
    idx_day2 = pd.date_range("2024-01-03 09:30", periods=120, freq="1min", tz="UTC")
    idx = idx_day1.append(idx_day2)
    n = len(idx)
    rng = np.random.default_rng(0)
    cache = DataCache(db_path, read_only=False)
    fwd_store = ForwardReturnStore(db_path, read_only=False)
    calendar = TradingCalendar()
    for s in symbols:
        close = 100 + np.cumsum(rng.normal(0, 0.1, n))
        bars = pd.DataFrame(
            {"open": close, "high": close + 0.1, "low": close - 0.1, "close": close,
             "volume": rng.integers(1_000_000, 5_000_000, n).astype(float)},
            index=idx,
        )
        cache.put(s, bars)
        fwd_store.precompute(s, bars, calendar, horizons=[1, 5, 10])
    return symbols


def _cfgs(symbols: list[str]) -> list[ExperimentConfig]:
    cfgs = []
    for w in (5, 10):
        cfgs.append(ExperimentConfig.model_validate({
            "experiment": {"name": f"q{w}", "universe": symbols,
                           "start_date": date(2024, 1, 2), "end_date": date(2024, 1, 3), "seed": w},
            "strategy": {"class": "FactorStrategy",
                         "params": {"expr": f"ts_zscore(-returns(close,{w}),20)"}},
            "eval": {"ic_mode": "cross_sectional", "horizons": [1, 5]},
        }))
    return cfgs


# ---------------------------------------------------------------------------
# Test: _run_one is picklable (module-level)
# ---------------------------------------------------------------------------

def test_run_one_is_picklable():
    """_run_one must be a module-level function; pickle.dumps must not raise."""
    pickled = pickle.dumps(_run_one)
    reloaded = pickle.loads(pickled)
    assert callable(reloaded)


# ---------------------------------------------------------------------------
# Test: payload is plain JSON-serializable dict
# ---------------------------------------------------------------------------

def test_submit_payloads_are_json_serializable(tmp_results_dir: Path, tmp_path: Path):
    """Payloads stashed by submit() must be plain dicts serializable to JSON."""
    db = tmp_path / "data.duckdb"
    symbols = _seed_data_db(db)
    cfgs = _cfgs(symbols)
    store = ResultStore(tmp_results_dir)

    # Use a serial executor so we can inspect payloads without running workers
    class _CaptureExecutor:
        def __init__(self):
            self.received = []

        def map(self, fn, items):
            self.received.extend(items)
            return []

    cap = _CaptureExecutor()
    q = ExperimentQueue(store=store, executor=cap, data_db_path=db)
    q.submit(cfgs)
    q.wait()

    for payload in cap.received:
        # Must not raise
        encoded = json.dumps(payload)
        decoded = json.loads(encoded)
        assert decoded == payload


# ---------------------------------------------------------------------------
# Test: _run_one (in-process) runs one experiment to completion
# ---------------------------------------------------------------------------

def test_run_one_module_level_runs_one_experiment(tmp_results_dir: Path, tmp_path: Path):
    db = tmp_path / "data.duckdb"
    symbols = _seed_data_db(db)
    cfg = _cfgs(symbols)[0]
    store = ResultStore(tmp_results_dir)
    eid = store.init_experiment(cfg)
    payload = {
        "config_json": cfg.model_dump_json(),
        "id": eid,
        "n_trials": 2,
        "results_dir": str(tmp_results_dir),
        "data_db_path": str(db),
    }
    out = _run_one(payload)  # in-process call of the picklable entry
    assert out == eid
    meta = json.loads((tmp_results_dir / eid / "meta.json").read_text())
    assert meta["status"] == "completed"
    assert meta["n_trials"] == 2


# ---------------------------------------------------------------------------
# Test: submit returns ids in order + creates pending dirs; wait() completes
# ---------------------------------------------------------------------------

def test_submit_creates_pending_dirs_then_completes_via_processes(tmp_results_dir: Path, tmp_path: Path):
    db = tmp_path / "data.duckdb"
    symbols = _seed_data_db(db)
    cfgs = _cfgs(symbols)
    store = ResultStore(tmp_results_dir)
    q = ExperimentQueue(store=store, executor=LocalExecutor(n_workers=2), data_db_path=db)
    ids = q.submit(cfgs, sweep_id="sw1")
    # parent wrote pending dirs before fan-out
    for eid in ids:
        assert json.loads((tmp_results_dir / eid / "meta.json").read_text())["status"] == "pending"
    q.wait()
    assert len(ids) == 2
    for eid in ids:
        meta = json.loads((tmp_results_dir / eid / "meta.json").read_text())
        assert meta["status"] == "completed"
        assert meta["sweep_id"] == "sw1"
        assert meta["n_trials"] == 2  # n_trials == len(configs)


# ---------------------------------------------------------------------------
# Test: submit_files loads YAML then submits
# ---------------------------------------------------------------------------

def test_submit_files(tmp_path: Path, tmp_results_dir: Path):
    db = tmp_path / "data.duckdb"
    symbols = _seed_data_db(db)
    import yaml
    paths = []
    for i, c in enumerate(_cfgs(symbols)):
        p = tmp_path / f"c{i}.yaml"
        p.write_text(yaml.safe_dump(c.model_dump(mode="json", by_alias=True)))
        paths.append(p)
    store = ResultStore(tmp_results_dir)
    q = ExperimentQueue(store=store, executor=LocalExecutor(n_workers=2), data_db_path=db)
    ids = q.submit_files(paths)
    q.wait()
    assert len(ids) == 2
    for eid in ids:
        assert json.loads((tmp_results_dir / eid / "meta.json").read_text())["status"] == "completed"


# ---------------------------------------------------------------------------
# Test: one failing config does not abort the others (fault isolation)
# ---------------------------------------------------------------------------

def test_one_failure_does_not_abort_others(tmp_results_dir: Path, tmp_path: Path):
    """A config with an empty universe should fail; the other experiment completes."""
    db = tmp_path / "data.duckdb"
    symbols = _seed_data_db(db)
    good_cfg = _cfgs(symbols)[0]

    # Build a config with an empty universe — will fail at runner stage
    bad_cfg = ExperimentConfig.model_validate({
        "experiment": {
            "name": "bad_exp",
            "universe": [],  # empty — will raise RuntimeError in runner
            "start_date": date(2024, 1, 2),
            "end_date": date(2024, 1, 3),
            "seed": 99,
        },
        "strategy": {"class": "FactorStrategy", "params": {"expr": "returns(close,1)"}},
        "eval": {"ic_mode": "cross_sectional", "horizons": [1]},
    })

    store = ResultStore(tmp_results_dir)

    # Use a serial in-process executor so we control the environment tightly
    class _SerialExecutor:
        def map(self, fn, items):
            results = []
            for item in items:
                try:
                    results.append(fn(item))
                except Exception as exc:
                    results.append(exc)
            return results

    q = ExperimentQueue(store=store, executor=_SerialExecutor(), data_db_path=db)
    ids = q.submit([bad_cfg, good_cfg])
    q.wait()  # must not raise even though bad_cfg fails

    bad_id, good_id = ids
    bad_meta = json.loads((tmp_results_dir / bad_id / "meta.json").read_text())
    good_meta = json.loads((tmp_results_dir / good_id / "meta.json").read_text())

    assert bad_meta["status"] == "failed", f"Expected failed, got {bad_meta['status']}"
    assert good_meta["status"] == "completed", f"Expected completed, got {good_meta['status']}"
