"""Tests for alpha/cli.py — Click CLI entry point (contract §4.9, Task 14)."""
import json
from pathlib import Path

import pandas as pd
import pytest
from click.testing import CliRunner

from alpha.cli import cli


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


# ---- help smoke tests -------------------------------------------------------

def test_cli_help():
    runner = CliRunner()
    res = runner.invoke(cli, ["--help"])
    assert res.exit_code == 0


def test_results_help():
    runner = CliRunner()
    res = runner.invoke(cli, ["results", "--help"])
    assert res.exit_code == 0


def test_data_help():
    runner = CliRunner()
    res = runner.invoke(cli, ["data", "--help"])
    assert res.exit_code == 0


# ---- results list / show ----------------------------------------------------

def test_results_list_json(tmp_results_dir: Path, monkeypatch):
    monkeypatch.setenv("ALPHA_RESULTS_DIR", str(tmp_results_dir))
    _write_completed(tmp_results_dir, "e1", ic_ir_oos=2.0)
    runner = CliRunner()
    res = runner.invoke(cli, ["results", "list", "--json"])
    assert res.exit_code == 0, res.output
    rows = json.loads(res.output)
    assert any(r["id"] == "e1" for r in rows)


def test_results_list_empty_json(tmp_results_dir: Path, monkeypatch):
    monkeypatch.setenv("ALPHA_RESULTS_DIR", str(tmp_results_dir))
    res = CliRunner().invoke(cli, ["results", "list", "--json"])
    assert res.exit_code == 0, res.output
    assert json.loads(res.output) == []


def test_results_show_json(tmp_results_dir: Path, monkeypatch):
    monkeypatch.setenv("ALPHA_RESULTS_DIR", str(tmp_results_dir))
    _write_completed(tmp_results_dir, "e1", sharpe_oos=1.0)
    res = CliRunner().invoke(cli, ["results", "show", "e1", "--json"])
    assert res.exit_code == 0, res.output
    out = json.loads(res.output)
    assert out["meta"]["id"] == "e1"
    assert out["metrics"]["sharpe_oos"] == 1.0


# ---- submit / status / evaluate / promote / library -------------------------

def test_submit_json_enqueues(tmp_results_dir: Path, tmp_path: Path, monkeypatch):
    monkeypatch.setenv("ALPHA_RESULTS_DIR", str(tmp_results_dir))
    cfg = tmp_path / "c.yaml"
    cfg.write_text(
        "experiment:\n  name: c\n  universe: [AAPL]\n"
        "  start_date: 2024-01-02\n  end_date: 2024-01-31\n"
        "strategy:\n  class: MomentumStrategy\n"
    )
    res = CliRunner().invoke(cli, ["submit", str(cfg), "--json"])
    assert res.exit_code == 0, res.output
    out = json.loads(res.output)
    assert out["status"] == "queued"
    assert "experiment_id" not in out           # canonical key is "id"
    assert (tmp_results_dir / "_queue" / "pending" / f"{out['id']}.json").exists()


def test_status_json(tmp_results_dir: Path, monkeypatch):
    monkeypatch.setenv("ALPHA_RESULTS_DIR", str(tmp_results_dir))
    _write_completed(tmp_results_dir, "e1", sharpe_oos=1.0)
    res = CliRunner().invoke(cli, ["status", "e1", "--json"])
    assert res.exit_code == 0, res.output
    assert json.loads(res.output)["status"] == "completed"


def test_evaluate_json(tmp_results_dir: Path, monkeypatch):
    monkeypatch.setenv("ALPHA_RESULTS_DIR", str(tmp_results_dir))
    _write_completed(
        tmp_results_dir, "e1",
        ic_ir_oos=2.0, ic_mean_oos=0.04, ic_tstat_oos=3.1,
        deflated_sharpe=0.8, sharpe_oos=1.5, n_trials=4,
    )
    res = CliRunner().invoke(cli, ["evaluate", "e1", "--json"])
    assert res.exit_code == 0, res.output
    out = json.loads(res.output)
    assert out["id"] == "e1"
    assert "ic_ir_oos" in out


def test_promote_json(tmp_results_dir: Path, monkeypatch):
    monkeypatch.setenv("ALPHA_RESULTS_DIR", str(tmp_results_dir))
    _write_completed(tmp_results_dir, "e1", ic_ir_oos=2.0)
    res = CliRunner().invoke(cli, ["promote", "e1", "--json"])
    assert res.exit_code == 0, res.output
    out = json.loads(res.output)
    assert out["id"] == "e1"
    assert out["promoted"] is True


def test_library_json_empty(tmp_results_dir: Path, monkeypatch):
    monkeypatch.setenv("ALPHA_RESULTS_DIR", str(tmp_results_dir))
    res = CliRunner().invoke(cli, ["library", "--json"])
    assert res.exit_code == 0, res.output
    assert json.loads(res.output) == []


def test_library_json_after_promote(tmp_results_dir: Path, monkeypatch):
    monkeypatch.setenv("ALPHA_RESULTS_DIR", str(tmp_results_dir))
    _write_completed(tmp_results_dir, "e1", ic_ir_oos=2.0)
    import alpha.api as api
    api.promote("e1")
    res = CliRunner().invoke(cli, ["library", "--json"])
    assert res.exit_code == 0, res.output
    rows = json.loads(res.output)
    assert any(r["id"] == "e1" for r in rows)


# ---- serve (monkeypatched so it doesn't actually start) ---------------------

def test_serve_invocable(tmp_results_dir: Path, monkeypatch):
    """serve creates the app and calls run() — monkeypatched to avoid blocking."""
    monkeypatch.setenv("ALPHA_RESULTS_DIR", str(tmp_results_dir))
    called = {}

    def fake_main(port: int = 8050) -> None:
        called["port"] = port

    import alpha.dashboard.app as dash_app
    monkeypatch.setattr(dash_app, "main", fake_main)

    res = CliRunner().invoke(cli, ["serve", "--port", "8052"])
    assert res.exit_code == 0, res.output
    assert called.get("port") == 8052
