"""Tests for alpha/cli.py — Click CLI entry point (contract §4.9, Task 14)."""
import json
import os
from pathlib import Path

import pandas as pd
import pytest
from click.testing import CliRunner

from alpha.cli import cli, _load_dotenv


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


# ---- results list sort guard ------------------------------------------------

def test_results_list_sort_when_first_row_lacks_metric(tmp_results_dir: Path, monkeypatch):
    """Non-empty result set whose FIRST row lacks the sort metric still sorts."""
    monkeypatch.setenv("ALPHA_RESULTS_DIR", str(tmp_results_dir))
    # e_pending sorts first by id but has no ic_ir_oos metric (pending experiment).
    d = tmp_results_dir / "e_pending"
    d.mkdir(parents=True, exist_ok=True)
    (d / "meta.json").write_text(json.dumps({
        "id": "e_pending", "name": "e_pending", "status": "pending",
        "created_at": "2024-01-01T00:00:00", "started_at": None, "completed_at": None,
        "sweep_id": None, "search_id": None, "seed": 1, "code_version": "x",
        "data_hash": "y", "n_trials": 1, "error": None,
    }))
    (d / "metrics.json").write_text(json.dumps({}))
    _write_completed(tmp_results_dir, "z1", ic_ir_oos=1.0)
    _write_completed(tmp_results_dir, "z2", ic_ir_oos=3.0)

    res = CliRunner().invoke(cli, ["results", "list", "--sort", "ic_ir_oos", "--json"])
    assert res.exit_code == 0, res.output
    rows = json.loads(res.output)
    # Highest ic_ir_oos first; the metric-less pending row sorts to the end.
    completed = [r for r in rows if r.get("ic_ir_oos") is not None]
    assert completed[0]["id"] == "z2"
    assert rows[-1]["id"] == "e_pending"


# ---- data precompute-returns ------------------------------------------------

def _seed_cached_bars(db_path: Path, symbol: str):
    """Write OHLCV bars into DataCache only (NOT forward returns).

    Also initializes the ForwardReturnStore schema (empty fwd table), exactly
    as a real writer-mode feed would, without computing any forward returns.
    """
    from datetime import date

    from alpha.data.cache import DataCache
    from alpha.data.forward_returns import ForwardReturnStore
    from tests.conftest import make_bars

    bars = make_bars(symbol, n_bars=390, start="2024-01-02 09:30", seed=7)
    DataCache(db_path, read_only=False).put(symbol, bars)
    ForwardReturnStore(db_path, read_only=False)  # create empty fwd table
    return date(2024, 1, 2), date(2024, 1, 2)


def test_precompute_returns_writes_forward_returns(tmp_path: Path, monkeypatch):
    """precompute-returns computes forward returns from already-cached bars."""
    from alpha.data.forward_returns import ForwardReturnStore

    db = tmp_path / "data.duckdb"
    monkeypatch.setenv("ALPHA_DATA_DB", str(db))
    start, end = _seed_cached_bars(db, "AAA")

    # Before: forward-return store is initialized (schema) but empty for AAA.
    fwd_before = ForwardReturnStore(db, read_only=True).get_panel(
        ["AAA"], start, end, horizon=5)
    assert fwd_before.dropna().empty

    uni = tmp_path / "u.txt"
    uni.write_text("AAA\n")
    res = CliRunner().invoke(cli, [
        "data", "precompute-returns",
        "--universe-file", str(uni),
        "--start", "2024-01-02", "--end", "2024-01-02",
        "--horizons", "5", "--json",
    ])
    assert res.exit_code == 0, res.output
    out = json.loads(res.output)
    assert "AAA" in out["precomputed"]
    assert out["horizons"] == [5]

    # After: forward returns exist for horizon 5.
    fwd_after = ForwardReturnStore(db, read_only=True).get_panel(
        ["AAA"], start, end, horizon=5)
    assert not fwd_after.dropna().empty


def test_precompute_returns_warns_when_bars_not_cached(tmp_path: Path, monkeypatch):
    """precompute-returns tells the user to fetch first when bars are missing."""
    db = tmp_path / "data.duckdb"
    monkeypatch.setenv("ALPHA_DATA_DB", str(db))
    # Initialize the cache schema (empty) so the file exists.
    from alpha.data.cache import DataCache
    DataCache(db, read_only=False)

    uni = tmp_path / "u.txt"
    uni.write_text("ZZZ\n")
    res = CliRunner().invoke(cli, [
        "data", "precompute-returns",
        "--universe-file", str(uni),
        "--start", "2024-01-02", "--end", "2024-01-02",
        "--json",
    ])
    assert res.exit_code == 0, res.output
    out = json.loads(res.output)
    assert out["precomputed"] == []
    assert "ZZZ" in out["missing"]


# ---- search ranks only its own batch ----------------------------------------

def test_search_ranks_only_its_own_batch(tmp_results_dir: Path, tmp_path: Path, monkeypatch):
    """search must not let a pre-existing unrelated experiment pollute ranking."""
    monkeypatch.setenv("ALPHA_RESULTS_DIR", str(tmp_results_dir))
    monkeypatch.setenv("ALPHA_DATA_DB", str(tmp_path / "data.duckdb"))

    # Pre-existing unrelated experiment with a strong metric — must NOT appear.
    _write_completed(
        tmp_results_dir, "preexisting",
        ic_ir_oos=99.0, ic_ir_is=99.0, ic_tstat_oos=99.0, sharpe_oos=99.0, n_obs=5000,
    )

    captured = {}

    # Stub the queue so we don't actually run backtests; record submitted ids
    # and synthesize completed metrics for exactly those ids.
    import alpha.cli as cli_mod

    class _FakeQueue:
        def __init__(self, store, executor, data_db_path):
            self.store = store
            self._ids = []

        def submit(self, cfgs, sweep_id=None):
            for i, _ in enumerate(cfgs):
                eid = f"search_{i}"
                d = self.store.results_dir / eid
                d.mkdir(parents=True, exist_ok=True)
                (d / "meta.json").write_text(json.dumps({
                    "id": eid, "name": eid, "status": "completed",
                    "created_at": "2024-01-01T00:00:00", "started_at": None,
                    "completed_at": None, "sweep_id": None, "search_id": None,
                    "seed": 1, "code_version": "x", "data_hash": "y",
                    "n_trials": len(cfgs), "error": None,
                }))
                (d / "metrics.json").write_text(json.dumps({
                    "ic_ir_oos": 2.0, "ic_ir_is": 2.0, "ic_tstat_oos": 5.0,
                    "sharpe_oos": 1.5, "n_obs": 5000,
                }))
                self._ids.append(eid)
            captured["ids"] = list(self._ids)
            return self._ids

        def wait(self):
            pass

    monkeypatch.setattr(cli_mod, "ExperimentQueue", _FakeQueue)

    space = tmp_path / "search.yaml"
    space.write_text(
        "base:\n"
        "  experiment:\n    name: s\n    universe: [AAA]\n"
        "    start_date: 2024-01-02\n    end_date: 2024-01-31\n"
        "  strategy:\n    class: MomentumStrategy\n"
        "method: grid\n"
        "params:\n  strategy.params.lookback: [5, 10]\n"
        "rank_by: ic_ir_oos\n"
    )
    res = CliRunner().invoke(cli, ["search", str(space), "--json"])
    assert res.exit_code == 0, res.output
    out = json.loads(res.output)
    # Ranked survivors must be drawn ONLY from this search's own ids.
    assert set(out["ranked"]).issubset(set(captured["ids"]))
    assert "preexisting" not in out["ranked"]


# ---- .env auto-loader -------------------------------------------------------


def test_dotenv_loader_sets_env_vars(tmp_path: Path, monkeypatch):
    """_load_dotenv reads KEY=VALUE lines and sets them into os.environ."""
    env_file = tmp_path / ".env"
    env_file.write_text(
        "MASSIVE_API_KEY=test_key_value\n"
        "MASSIVE_API_URL=https://api.massive.com/v3\n"
        "ALPHA_CUSTOM_VAR=hello\n"
        "# this is a comment\n"
        "\n"
        "QUOTED_VAR=\"quoted_value\"\n"
    )
    # Make sure none of these are set before loading
    for key in ("MASSIVE_API_KEY", "MASSIVE_API_URL", "ALPHA_CUSTOM_VAR", "QUOTED_VAR"):
        monkeypatch.delenv(key, raising=False)

    _load_dotenv(env_file)

    assert os.environ.get("MASSIVE_API_KEY") == "test_key_value"
    assert os.environ.get("MASSIVE_API_URL") == "https://api.massive.com/v3"
    assert os.environ.get("ALPHA_CUSTOM_VAR") == "hello"
    assert os.environ.get("QUOTED_VAR") == "quoted_value"


def test_dotenv_loader_does_not_override_existing_env(tmp_path: Path, monkeypatch):
    """_load_dotenv must NOT override a variable that is already set."""
    env_file = tmp_path / ".env"
    env_file.write_text("MASSIVE_API_KEY=from_dotenv\n")

    # Pre-set the variable
    monkeypatch.setenv("MASSIVE_API_KEY", "pre_existing_value")

    _load_dotenv(env_file)

    # Must NOT have been overwritten
    assert os.environ["MASSIVE_API_KEY"] == "pre_existing_value"


def test_dotenv_loader_handles_missing_file(tmp_path: Path):
    """_load_dotenv with a non-existent file raises no error."""
    missing = tmp_path / ".env.nonexistent"
    # Should complete without raising
    _load_dotenv(missing)


def test_dotenv_loader_handles_comments_and_blanks(tmp_path: Path, monkeypatch):
    """Comments and blank lines in .env are silently ignored."""
    env_file = tmp_path / ".env"
    env_file.write_text(
        "# full-line comment\n"
        "\n"
        "  # indented comment\n"
        "VALID_KEY=valid_value\n"
    )
    monkeypatch.delenv("VALID_KEY", raising=False)
    _load_dotenv(env_file)
    assert os.environ.get("VALID_KEY") == "valid_value"
