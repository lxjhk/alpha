"""Tests for the agent SDK (alpha/api.py) — contract §4.8."""
import json
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

import alpha.api as api


@pytest.fixture(autouse=True)
def _results_env(tmp_results_dir, monkeypatch):
    monkeypatch.setenv("ALPHA_RESULTS_DIR", str(tmp_results_dir))
    return tmp_results_dir


def _cfg_dict() -> dict:
    return {
        "experiment": {"name": "api", "universe": ["AAPL"],
                       "start_date": "2024-01-02", "end_date": "2024-01-31"},
        "strategy": {"class": "MomentumStrategy"},
    }


def _write_completed(results_dir: Path, eid: str, **metrics):
    d = results_dir / eid
    d.mkdir(parents=True, exist_ok=True)
    (d / "meta.json").write_text(json.dumps({
        "id": eid, "name": eid, "status": "completed", "created_at": "2024-01-01T00:00:00",
        "started_at": None, "completed_at": None, "sweep_id": None, "search_id": None,
        "seed": 1, "code_version": "x", "data_hash": "y", "n_trials": 1, "error": None,
    }))
    (d / "metrics.json").write_text(json.dumps(metrics))
    pd.DataFrame({"ts": pd.to_datetime(["2024-01-02T14:30:00Z"]), "nav": [1.0]}).to_parquet(
        d / "equity.parquet", index=False)


def test_submit_enqueues_and_returns_queued(_results_env):
    out = api.submit(_cfg_dict())
    assert out["status"] == "queued"
    eid = out["id"]                       # canonical identifier KEY is "id"
    assert "experiment_id" not in out
    assert (_results_env / "_queue" / "pending" / f"{eid}.json").exists()


def test_status_returns_meta(_results_env):
    _write_completed(_results_env, "e1", sharpe_oos=1.0)
    s = api.status("e1")
    assert s["id"] == "e1" and s["status"] == "completed"


def test_results_returns_list_of_dicts(_results_env):
    _write_completed(_results_env, "e1", ic_ir_oos=2.0)
    _write_completed(_results_env, "e2", ic_ir_oos=3.0)
    rows = api.results()
    assert isinstance(rows, list)
    assert {r["id"] for r in rows} == {"e1", "e2"}
    assert all(isinstance(r, dict) for r in rows)


def test_results_filter_narrows_rows(_results_env):
    # e1 completed + high IC; e2 completed + low IC; e3 pending
    _write_completed(_results_env, "e1", ic_ir_oos=2.0)
    _write_completed(_results_env, "e2", ic_ir_oos=0.5)
    d3 = _results_env / "e3"
    d3.mkdir(parents=True, exist_ok=True)
    (d3 / "meta.json").write_text(json.dumps({
        "id": "e3", "name": "e3", "status": "pending", "created_at": "2024-01-01T00:00:00",
        "started_at": None, "completed_at": None, "sweep_id": None, "search_id": None,
        "seed": 1, "code_version": "x", "data_hash": "y", "n_trials": 1, "error": None,
    }))

    # equality filter on status
    completed = api.results({"status": "completed"})
    assert {r["id"] for r in completed} == {"e1", "e2"}

    # min_ prefix filter narrows by metric threshold
    high_ic = api.results({"min_ic_ir_oos": 1.5})
    assert {r["id"] for r in high_ic} == {"e1"}

    # max_ prefix filter narrows the other direction
    low_ic = api.results({"max_ic_ir_oos": 1.0})
    assert {r["id"] for r in low_ic} == {"e2"}


def test_evaluate_returns_all_required_keys(_results_env):
    _write_completed(
        _results_env, "e1",
        ic_ir_oos=2.0, ic_mean_oos=0.04, ic_tstat_oos=3.1,
        deflated_sharpe=0.8, sharpe_oos=1.5, n_trials=4,
        ic_decay_h1=0.06, ic_decay_h5=0.04, ic_decay_h10=0.02,  # |IC| non-increasing -> sane
    )
    ev = api.evaluate("e1")
    assert set(ev) == {
        "id", "ic_ir_oos", "ic_mean_oos", "ic_tstat_oos", "deflated_sharpe",
        "max_corr_to_library", "ic_decay", "ic_decay_sane", "n_trials",
    }
    assert ev["id"] == "e1"
    assert "experiment_id" not in ev
    assert ev["ic_ir_oos"] == pytest.approx(2.0)
    assert ev["ic_mean_oos"] == pytest.approx(0.04)
    assert ev["ic_tstat_oos"] == pytest.approx(3.1)
    assert ev["deflated_sharpe"] == pytest.approx(0.8)
    assert ev["n_trials"] == pytest.approx(4)
    assert ev["ic_decay"] == {1: pytest.approx(0.06), 5: pytest.approx(0.04), 10: pytest.approx(0.02)}
    assert ev["ic_decay_sane"] is True
    assert "max_corr_to_library" in ev
    # JSON-serializable round-trip
    assert json.dumps(ev) is not None


def test_evaluate_ic_decay_sane_false_when_magnitude_grows(_results_env):
    _write_completed(
        _results_env, "e2",
        ic_ir_oos=1.0, ic_mean_oos=0.01, ic_tstat_oos=2.0,
        deflated_sharpe=0.2, sharpe_oos=0.5, n_trials=1,
        ic_decay_h1=0.01, ic_decay_h5=0.05, ic_decay_h10=0.09,  # |IC| increasing -> NOT sane
    )
    ev = api.evaluate("e2")
    assert ev["ic_decay_sane"] is False


def test_write_verdict_and_promote_and_library(_results_env):
    _write_completed(_results_env, "e1", ic_ir_oos=2.0)
    api.write_verdict("e1", {"decision": "promote", "score": 1.0})
    assert (_results_env / "e1" / "verdict.json").exists()
    api.promote("e1")
    lib = api.library()
    assert [r["id"] for r in lib] == ["e1"]
