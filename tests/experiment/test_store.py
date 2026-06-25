import json
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from alpha.experiment.config import ExperimentConfig
from alpha.experiment.store import ResultStore


def _cfg() -> ExperimentConfig:
    return ExperimentConfig.model_validate(
        {
            "experiment": {
                "name": "t",
                "universe": ["AAPL", "MSFT"],
                "start_date": date(2024, 1, 2),
                "end_date": date(2024, 1, 31),
                "seed": 11,
            },
            "strategy": {"class": "MomentumStrategy"},
        }
    )


def _write_completed(results_dir: Path, eid: str, ic_oos: float, status: str = "completed"):
    d = results_dir / eid
    d.mkdir(parents=True, exist_ok=True)
    (d / "meta.json").write_text(
        json.dumps(
            {
                "id": eid,
                "name": eid,
                "status": status,
                "created_at": "2024-01-01T00:00:00",
                "started_at": "2024-01-01T00:00:01",
                "completed_at": "2024-01-01T00:00:02",
                "sweep_id": None,
                "search_id": None,
                "seed": 11,
                "code_version": "abc123",
                "data_hash": "deadbeef",
                "n_trials": 1,
                "error": None,
            }
        )
    )
    (d / "metrics.json").write_text(
        json.dumps({"ic_mean_oos": ic_oos, "sharpe_oos": 1.2, "ic_mode_used": "cross_sectional"})
    )
    pd.DataFrame(
        {"ts": pd.to_datetime(["2024-01-02T14:30:00Z", "2024-01-02T14:31:00Z"]), "nav": [1.0, 1.01]}
    ).to_parquet(d / "equity.parquet", index=False)
    pd.DataFrame({"ts": pd.to_datetime(["2024-01-02T14:30:00Z"]), "ic": [0.05]}).to_parquet(
        d / "ic_series.parquet", index=False
    )
    pd.DataFrame(
        {
            "symbol": ["AAPL"],
            "entry_ts": pd.to_datetime(["2024-01-02T14:30:00Z"]),
            "exit_ts": pd.to_datetime(["2024-01-02T14:31:00Z"]),
            "side": ["long"],
            "qty": [10.0],
            "entry_px": [100.0],
            "exit_px": [101.0],
            "pnl": [10.0],
            "return_pct": [0.01],
        }
    ).to_parquet(d / "trades.parquet", index=False)


def test_init_experiment_writes_pending_meta(tmp_results_dir: Path):
    store = ResultStore(tmp_results_dir)
    eid = store.init_experiment(_cfg(), sweep_id="sw1")
    meta = json.loads((tmp_results_dir / eid / "meta.json").read_text())
    assert meta["status"] == "pending"
    assert meta["sweep_id"] == "sw1"
    assert meta["seed"] == 11
    cfg_on_disk = json.loads((tmp_results_dir / eid / "config.json").read_text())
    assert cfg_on_disk["experiment"]["name"] == "t"


def test_init_experiment_generates_full_uuid(tmp_results_dir: Path):
    store = ResultStore(tmp_results_dir)
    eid = store.init_experiment(_cfg())
    assert len(eid) == 32  # full uuid4 hex, not a 12-char truncation


def test_init_experiment_refuses_to_clobber_existing_explicit_id(tmp_results_dir: Path):
    store = ResultStore(tmp_results_dir)
    eid = store.init_experiment(_cfg(), experiment_id="exp_fixed")
    assert eid == "exp_fixed"
    with pytest.raises(FileExistsError):
        store.init_experiment(_cfg(), experiment_id="exp_fixed")


def test_get_all_joins_meta_and_metrics(tmp_results_dir: Path):
    _write_completed(tmp_results_dir, "exp_a", ic_oos=0.03)
    _write_completed(tmp_results_dir, "exp_b", ic_oos=0.07)
    store = ResultStore(tmp_results_dir)
    df = store.get_all()
    assert set(df["id"]) == {"exp_a", "exp_b"}
    row_b = df[df["id"] == "exp_b"].iloc[0]
    assert row_b["status"] == "completed"
    assert row_b["ic_mean_oos"] == pytest.approx(0.07)
    assert row_b["sharpe_oos"] == pytest.approx(1.2)


def test_get_all_empty_returns_empty_frame(tmp_results_dir: Path):
    store = ResultStore(tmp_results_dir)
    assert store.get_all().empty


def test_getters_read_individual_artifacts(tmp_results_dir: Path):
    _write_completed(tmp_results_dir, "exp_a", ic_oos=0.03)
    store = ResultStore(tmp_results_dir)
    assert store.get_meta("exp_a")["status"] == "completed"
    assert store.get_metrics("exp_a")["ic_mean_oos"] == pytest.approx(0.03)
    eq = store.get_equity("exp_a")
    assert isinstance(eq, pd.Series) and len(eq) == 2 and eq.iloc[-1] == pytest.approx(1.01)
    ic = store.get_ic_series("exp_a")
    assert isinstance(ic, pd.Series) and ic.iloc[0] == pytest.approx(0.05)
    tr = store.get_trades("exp_a")
    assert list(tr["symbol"]) == ["AAPL"]


def test_list_running(tmp_results_dir: Path):
    _write_completed(tmp_results_dir, "done", ic_oos=0.01, status="completed")
    _write_completed(tmp_results_dir, "live", ic_oos=0.01, status="running")
    store = ResultStore(tmp_results_dir)
    running = store.list_running()
    assert [r["id"] for r in running] == ["live"]


def test_verdict_roundtrip(tmp_results_dir: Path):
    _write_completed(tmp_results_dir, "exp_a", ic_oos=0.03)
    store = ResultStore(tmp_results_dir)
    assert store.get_verdict("exp_a") is None
    verdict = {"decision": "promote", "score": 0.9}
    store.write_verdict("exp_a", verdict)
    assert store.get_verdict("exp_a")["decision"] == "promote"


def test_promote_and_library(tmp_results_dir: Path):
    _write_completed(tmp_results_dir, "exp_a", ic_oos=0.03)
    store = ResultStore(tmp_results_dir)
    store.promote("exp_a")
    assert (tmp_results_dir / "promoted" / "exp_a" / "meta.json").exists()
    lib = store.library()
    assert [r["id"] for r in lib] == ["exp_a"]
