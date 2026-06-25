"""End-to-end campaign smoke test (offline, synthetic data).

Proves the agent loop's platform contract works: submit -> drain -> evaluate -> write_verdict
-> promote -> library. Uses ONLY alpha.api (the agent surface) plus the worker drain.
"""
import json

from tests.integration.conftest import make_smoke_config

# Verdict schema (contract §5.3) — the exact required keys.
VERDICT_KEYS = {"decision", "score", "metrics_snapshot", "rationale",
                "suggested_next", "evaluated_by", "evaluated_at"}
SNAPSHOT_KEYS = {"ic_ir_oos", "ic_mean_oos", "deflated_sharpe", "max_corr_to_library"}
# evaluate() is contractually guaranteed to return exactly these keys.
EVALUATE_KEYS = {"id", "ic_ir_oos", "ic_mean_oos", "ic_tstat_oos", "deflated_sharpe",
                 "max_corr_to_library", "ic_decay", "ic_decay_sane", "n_trials"}


def test_campaign_smoke(campaign_env):
    results_dir, data_db = campaign_env
    import alpha.api as api
    from alpha.service.worker import run_worker  # drain the queue synchronously in-test

    # 1. Researcher step: submit 2 trivial experiments (non-blocking).
    cfgs = [
        make_smoke_config("smoke_reversal_5", "ts_zscore(-returns(close, 5), 60)"),
        make_smoke_config("smoke_reversal_10", "rank(-returns(close, 10))"),
    ]
    ids = []
    for c in cfgs:
        resp = api.submit(c)
        assert resp["status"] == "queued", resp
        ids.append(resp["id"])          # submit() returns {"id", "status"}
    assert len(ids) == 2

    # 2. Worker drain: process all claimable jobs, then exit (contract drain mode).
    #    run_worker(results_dir, data_db_path, n_workers=1, drain=True) is deterministic.
    run_worker(results_dir, data_db, n_workers=1, drain=True)

    # 3. Each experiment completed with the required artifacts.
    for eid in ids:
        meta = json.loads((results_dir / eid / "meta.json").read_text())
        assert meta["status"] == "completed", (eid, meta.get("status"), meta.get("error"))
        assert (results_dir / eid / "metrics.json").exists()
        st = api.status(eid)
        assert st["status"] == "completed"

    # 4. Evaluator step: evaluate each, write a §5.3-shaped verdict, promote one survivor.
    survivor = None
    for eid in ids:
        ev = api.evaluate(eid)
        assert EVALUATE_KEYS <= set(ev), (eid, sorted(EVALUATE_KEYS - set(ev)))
        assert isinstance(ev["ic_decay"], dict) and isinstance(ev["ic_decay_sane"], bool)
        assert ev["id"] == eid
        verdict = {
            "decision": "promote" if survivor is None else "iterate",
            "score": 0.5,
            "metrics_snapshot": {
                "ic_ir_oos": float(ev["ic_ir_oos"]),
                "ic_mean_oos": float(ev["ic_mean_oos"]),
                "deflated_sharpe": float(ev["deflated_sharpe"]),
                "max_corr_to_library": float(ev["max_corr_to_library"]),
            },
            "rationale": "smoke-test verdict",
            "suggested_next": ["ts_zscore(-returns(close, 20), 120)"],
            "evaluated_by": "smoke-evaluator",
            "evaluated_at": "2026-06-24T00:00:00+00:00",
        }
        api.write_verdict(eid, verdict)
        vpath = results_dir / eid / "verdict.json"
        assert vpath.exists(), eid
        written = json.loads(vpath.read_text())
        assert set(written) == VERDICT_KEYS, sorted(written)
        assert set(written["metrics_snapshot"]) == SNAPSHOT_KEYS, sorted(written["metrics_snapshot"])
        assert written["decision"] in {"promote", "iterate", "reject"}
        if survivor is None:
            survivor = eid

    # 5. Promote the survivor; assert it appears in the library.
    api.promote(survivor)
    lib = api.library()
    lib_ids = {row["id"] for row in lib}     # library rows key on "id"
    assert survivor in lib_ids, (survivor, lib_ids)


def test_run_campaign_round(campaign_env, monkeypatch):
    """The orchestrator's run_round() drives the full loop on synthetic data."""
    results_dir, data_db = campaign_env
    import importlib.util, sys, threading
    from pathlib import Path
    from alpha.service.worker import run_worker

    # import scripts/run_campaign.py as a module
    spec = importlib.util.spec_from_file_location(
        "run_campaign", str(Path(__file__).resolve().parents[2] / "scripts" / "run_campaign.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["run_campaign"] = mod
    spec.loader.exec_module(mod)

    # run_round polls api.status until terminal, so we need a worker draining the queue
    # concurrently. Start a daemon thread that drains all queued jobs then exits.
    def drain():
        run_worker(results_dir, data_db, n_workers=1, drain=True)

    worker_thread = threading.Thread(target=drain, daemon=True)
    worker_thread.start()

    summary = mod.run_round(
        candidates=[
            ("smoke_a", "ts_zscore(-returns(close, 5), 60)"),
            ("smoke_b", "rank(-returns(close, 10))"),
        ],
        universe=["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META"],
        start_date="2024-01-02", end_date="2024-01-05",
        oos_split_date="2024-01-04", n_trials=2,
        poll_timeout_s=30.0,
    )
    worker_thread.join(timeout=30.0)

    assert summary["submitted"] == 2
    assert summary["completed"] == 2
    assert summary["verdicts_written"] == 2
    assert 0 <= summary["promoted"] <= summary["completed"]
    assert isinstance(summary["suggested_next"], list)

    # Verify the promote path end-to-end: any verdict the orchestrator promoted must
    # actually land in the library.
    import alpha.api as api
    lib_ids = {row["id"] for row in api.library()}
    promoted_ids = [eid for eid in summary["experiment_ids"]
                    if (results_dir / eid / "verdict.json").exists()
                    and json.loads((results_dir / eid / "verdict.json").read_text())["decision"] == "promote"]
    assert len(promoted_ids) == summary["promoted"]
    for eid in promoted_ids:
        assert eid in lib_ids, (eid, lib_ids)


def test_run_campaign_imports_only_api():
    """Orchestrator purity (Plan C global constraint): scripts/run_campaign.py imports
    ONLY alpha.api + stdlib — no alpha.experiment / alpha.service / alpha.data anywhere."""
    import re
    from pathlib import Path

    src = (Path(__file__).resolve().parents[2] / "scripts" / "run_campaign.py").read_text()
    forbidden = re.findall(
        r"^\s*(?:from|import)\s+alpha\.(experiment|service|data)\b", src, flags=re.MULTILINE)
    assert forbidden == [], f"orchestrator imports forbidden platform internals: {forbidden}"

    # The only alpha import allowed is alpha.api.
    alpha_imports = re.findall(r"^\s*(?:from|import)\s+(alpha\.[A-Za-z_.]+)", src, flags=re.MULTILINE)
    assert all(imp == "alpha.api" or imp.startswith("alpha.api") for imp in alpha_imports), \
        f"orchestrator imports non-api alpha modules: {alpha_imports}"
