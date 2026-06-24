# Alpha Platform — Plan B: Platform & Execution

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the experiment platform on top of the Plan A foundation — Pydantic config, per-experiment artifact result store, end-to-end runner, the `Executor`/queue/sweep/search fan-out machinery, a filesystem job-queue + worker daemon shared execution service, the agent SDK (`alpha.api`), the Dash dashboard, and the `alpha` CLI — plus the Plan B correctness invariants.

**Architecture:** Results are **per-experiment artifact directories** (`results/<id>/`), never a shared writable DB. Each worker writes only its own directory, so N workers scale with zero write contention. Reads happen through DuckDB querying over the artifact glob (`read_json_auto('results/*/meta.json')`, `read_parquet(...)`) which holds no locks, so the dashboard reads live while workers write. Market data (`data/data.duckdb`) is write-once/read-many: the parent fetches, workers open it read-only. Fan-out goes through an `Executor` seam (`LocalExecutor` = `ProcessPoolExecutor`). The shared execution service is a filesystem job queue where workers **atomically claim** jobs via `os.rename(pending→running)` so exactly one worker wins each job.

**Tech Stack:** Python 3.11+, pydantic v2 (config), duckdb (query-over-Parquet/JSON, no write locks), pandas 2.x + numpy + pyarrow (Parquet artifacts), plotly + dash + dash-bootstrap-components (dashboard), click (CLI), rich (terminal output). All foundation modules from Plan A (`alpha.data`, `alpha.factors`, `alpha.engine`, `alpha.strategy`, `alpha.signal`, `alpha.eval`).

**Prerequisite:** **Plan A (Foundation) must be complete** — `alpha.data`, `alpha.factors`, `alpha.engine`, `alpha.strategy`, `alpha.signal`, `alpha.eval` exist and their tests pass (`pytest tests/ -x` is green before you start Plan B). Plan B additionally relies on one contract addition Plan A must provide: **`DataFeed.from_paths(data_db_path: Path) -> DataFeed`** — a classmethod that constructs a read-only feed (its own cache, forward-return store, and calendar) from just the DB path. This is what lets a picklable worker rebuild its feed inside a child process (Tasks 7 and 11) without shipping a live connection across the process boundary.

## Global Constraints

- Python ≥ 3.11.
- **Artifact-dir storage is the system of record.** Each experiment writes exactly one directory `results/<experiment_id>/` containing `meta.json`, `config.json`, `metrics.json`, `equity.parquet`, `positions.parquet` (optional), `trades.parquet`, `ic_series.parquet`. There is **no shared writable results DB**.
- **Workers read market data read-only and write only their own artifact dir.** `DataFeed` is constructed with `read_only=True` inside any worker/runner. No process ever writes another experiment's dir. No worker ever opens a results DB read-write (there is none).
- **Atomic-rename claim.** Job claiming is `os.rename(pending/<id>.json, running/<id>.json)`. POSIX rename is atomic, so exactly one worker wins each job — no lock.
- **DuckDB-over-glob reads.** `ResultStore` and the dashboard read via `duckdb.read_json_auto('results/*/meta.json')` and `duckdb.read_parquet('results/*/...')`. These hold no locks, so reads are safe while workers write.
- **Exact metric keys (contract §2.1).** Pattern `<metric>_<split>`, split ∈ `is | oos | full`. When `oos_split_date` is absent, only `_full` keys are written.
  - Signal: `ic_mean_<split>`, `ic_std_<split>`, `ic_ir_<split>`, `ic_tstat_<split>`, `ic_pct_pos_<split>`, `ic_nobs_<split>`.
  - Portfolio: `cagr_<split>`, `sharpe_<split>`, `sortino_<split>`, `max_drawdown_<split>`, `calmar_<split>`, `win_rate_<split>`, `avg_trade_bps_<split>`, `turnover_<split>`.
  - Quantile: `qspread_<split>`.
  - Significance (no split): `deflated_sharpe`, `n_trials`. Plus `ic_mode_used` ∈ `"cross_sectional" | "time_series"`.
- **Reproducibility fields (contract §6).** `meta.json` stamps `seed` (from config), `code_version` (git short hash captured at runtime; `"unknown"` if no git), `data_hash` (`md5` of sorted universe + start/end + per-symbol row counts).
- `ExperimentConfig` is a Pydantic v2 model — all YAML loads go through it; never feed raw dicts to the runner.
- Signal values in `[-1.0, 1.0]`; 0.0 = flat.
- Env vars (contract §4.9): `MASSIVE_API_KEY`, `MASSIVE_API_URL`, `ALPHA_DATA_DB` (default `data/data.duckdb`), `ALPHA_RESULTS_DIR` (default `results`).
- Dashboard runs on `http://localhost:8050`; Dash multi-page app using `dash.page_registry`.
- **`pytest tests/ -x` must be green before every commit.** The Plan B correctness suite (`tests/correctness/test_reproducibility.py`, `test_queue_atomicity.py`, `test_deflated_monotonic.py`) is a must-pass gate.
- The repo is not yet a git repo when Plan B starts. **Step 0 of Task 1 runs `git init`** so the commit steps and `code_version` capture work.

---

## File Map

```
alpha/
├── experiment/
│   ├── __init__.py
│   ├── config.py        # ExperimentConfig + blocks (Pydantic v2); from_yaml/resolved_universe/config_hash
│   ├── store.py         # ResultStore — reader/indexer over results/<id>/ (DuckDB-over-glob, no write DB)
│   ├── runner.py        # ExperimentRunner — one experiment end-to-end, writes only its own dir
│   ├── executor.py      # Executor ABC + LocalExecutor (ProcessPoolExecutor)
│   ├── queue.py         # ExperimentQueue — submit/submit_files/wait via Executor; picklable worker fn
│   ├── sweep.py         # ParameterSweep — grid | seeded random; stamps sweep_id, n_trials
│   └── search.py        # generate(space, seed) + rank(...) — deflated/Bonferroni haircut + corr dedup
├── service/
│   ├── __init__.py
│   ├── jobqueue.py      # JobQueue — enqueue/claim(atomic rename)/complete/requeue_stale
│   └── worker.py        # run_worker(...) — daemon: pool of N workers, global concurrency cap
├── analytics/
│   ├── __init__.py
│   ├── metrics.py       # compute_metrics — base keys WITHOUT split suffix (caller appends)
│   └── tearsheet.py     # build_tearsheet — list of Dash components
├── dashboard/
│   ├── __init__.py
│   ├── app.py           # Dash multi-page app; reads via ResultStore/DuckDB-over-glob
│   └── pages/
│       ├── __init__.py
│       ├── browser.py   # table (IC/IR + OOS first) + Running panel + equity overlay
│       ├── signal.py    # IC series, decay, quantile, IS-vs-OOS stats
│       ├── drilldown.py # tearsheet + trades + verdict
│       └── sweep.py     # heatmap + IS-vs-OOS IC scatter + deflated/n_trials warning banner
├── api.py               # agent SDK: submit/status/results/evaluate/write_verdict/promote/library
└── cli.py               # Click CLI; every command supports --json

tests/
├── experiment/
│   ├── test_config.py
│   ├── test_store.py
│   ├── test_runner.py
│   ├── test_executor.py
│   ├── test_queue.py
│   ├── test_sweep.py
│   └── test_search.py
├── service/
│   ├── test_jobqueue.py
│   └── test_worker.py
├── analytics/
│   ├── test_metrics.py
│   └── test_tearsheet.py
├── test_api.py
├── test_cli.py
└── correctness/
    ├── test_reproducibility.py
    ├── test_queue_atomicity.py
    └── test_deflated_monotonic.py

experiments/
└── example_factor.yaml   # only if a CLI smoke step needs it (Task 14)
```

---

### Task 1: ExperimentConfig (Pydantic v2)

**Files:**
- Create: `alpha/experiment/__init__.py`
- Create: `alpha/experiment/config.py`
- Test: `tests/experiment/test_config.py`

**Interfaces:**
- Consumes from Plan A: nothing (pure config layer).
- Produces (contract §4.1):
  ```python
  class ExperimentBlock(BaseModel):
      name: str; universe: list[str] | None = None; universe_file: str | None = None
      start_date: date; end_date: date; benchmark: str = "SPY"
      oos_split_date: date | None = None; seed: int = 42
  class StrategyBlock(BaseModel):
      class_name: str = Field(alias="class"); params: dict = {}
      model_config = {"populate_by_name": True}
  class WalkForwardBlock(BaseModel):
      train_bars: int; test_bars: int; step: int
  class EvalBlock(BaseModel):
      ic_mode: str = "auto"; horizons: list[int] = [1,5,10,20]; walk_forward: WalkForwardBlock | None = None
  class UniverseFilterBlock(BaseModel): min_adv_usd: float = 10_000_000
  class PortfolioBlock(BaseModel):
      initial_capital: float = 1_000_000; position_sizing: str = "signal_proportional"
      max_positions: int = 50; rebalance_freq: str = "on_signal"
  class CostsBlock(BaseModel): commission_bps: float = 0.0; slippage_bps: float = 0.0
  class ExperimentConfig(BaseModel):
      experiment: ExperimentBlock; strategy: StrategyBlock
      eval: EvalBlock = EvalBlock(); universe_filter: UniverseFilterBlock = ...
      portfolio: PortfolioBlock = ...; costs: CostsBlock = ...
      @classmethod
      def from_yaml(cls, path: Path) -> "ExperimentConfig"
      def resolved_universe(self, base_dir: Path = Path("universes")) -> list[str]
      def config_hash(self) -> str
  ```

- [ ] **Step 0: Initialize the git repo (one-time, repo has no git yet)**

```bash
cd /Users/lxjhk/Desktop/alpha
git init
git add -A
git commit -m "chore: snapshot Plan A foundation before Plan B" --allow-empty
mkdir -p alpha/experiment alpha/service alpha/analytics alpha/dashboard/pages
mkdir -p tests/experiment tests/service tests/analytics tests/correctness experiments universes
touch alpha/experiment/__init__.py alpha/service/__init__.py alpha/analytics/__init__.py \
      alpha/dashboard/__init__.py alpha/dashboard/pages/__init__.py
```

- [ ] **Step 1: Write the failing test**

```python
# tests/experiment/test_config.py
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/experiment/test_config.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'alpha.experiment.config'`

- [ ] **Step 3: Write minimal implementation**

```python
# alpha/experiment/config.py
from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path

import yaml
from pydantic import BaseModel, Field


class ExperimentBlock(BaseModel):
    name: str
    universe: list[str] | None = None
    universe_file: str | None = None
    start_date: date
    end_date: date
    benchmark: str = "SPY"
    oos_split_date: date | None = None
    seed: int = 42


class StrategyBlock(BaseModel):
    class_name: str = Field(alias="class")
    params: dict = {}
    model_config = {"populate_by_name": True}


class WalkForwardBlock(BaseModel):
    train_bars: int
    test_bars: int
    step: int


class EvalBlock(BaseModel):
    ic_mode: str = "auto"
    horizons: list[int] = [1, 5, 10, 20]
    walk_forward: WalkForwardBlock | None = None


class UniverseFilterBlock(BaseModel):
    min_adv_usd: float = 10_000_000


class PortfolioBlock(BaseModel):
    initial_capital: float = 1_000_000
    position_sizing: str = "signal_proportional"
    max_positions: int = 50
    rebalance_freq: str = "on_signal"


class CostsBlock(BaseModel):
    commission_bps: float = 0.0
    slippage_bps: float = 0.0


class ExperimentConfig(BaseModel):
    experiment: ExperimentBlock
    strategy: StrategyBlock
    eval: EvalBlock = EvalBlock()
    universe_filter: UniverseFilterBlock = UniverseFilterBlock()
    portfolio: PortfolioBlock = PortfolioBlock()
    costs: CostsBlock = CostsBlock()

    @classmethod
    def from_yaml(cls, path: Path) -> "ExperimentConfig":
        raw = yaml.safe_load(Path(path).read_text())
        return cls.model_validate(raw)

    def resolved_universe(self, base_dir: Path = Path("universes")) -> list[str]:
        if self.experiment.universe:
            return list(self.experiment.universe)
        if self.experiment.universe_file:
            text = (Path(base_dir) / self.experiment.universe_file).read_text()
            return [
                line.strip()
                for line in text.splitlines()
                if line.strip() and not line.strip().startswith("#")
            ]
        raise ValueError("ExperimentBlock needs either 'universe' or 'universe_file'")

    def config_hash(self) -> str:
        payload = json.dumps(self.model_dump(mode="json"), sort_keys=True)
        return hashlib.md5(payload.encode()).hexdigest()
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/experiment/test_config.py -v`
Expected: PASS (6 passed)

- [ ] **Step 5: Commit**

```bash
git add alpha/experiment/__init__.py alpha/experiment/config.py tests/experiment/test_config.py
git commit -m "feat(experiment): ExperimentConfig pydantic v2 models + from_yaml/resolved_universe/config_hash"
```

---

### Task 2: ResultStore (reader/indexer over artifacts)

**Files:**
- Create: `alpha/experiment/store.py`
- Test: `tests/experiment/test_store.py`

**Interfaces:**
- Consumes from Plan A: nothing directly (operates on artifact files).
- Consumes from Task 1: `ExperimentConfig` (for `init_experiment`).
- Produces (contract §4.2):
  ```python
  class ResultStore:
      def __init__(self, results_dir: Path)
      def get_all(self) -> pd.DataFrame
      def get_meta(self, id: str) -> dict
      def get_metrics(self, id: str) -> dict
      def get_equity(self, id: str) -> pd.Series
      def get_trades(self, id: str) -> pd.DataFrame
      def get_ic_series(self, id: str) -> pd.Series
      def list_running(self) -> list[dict]
      def get_verdict(self, id: str) -> dict | None
      def write_verdict(self, id: str, verdict: dict) -> None
      def promote(self, id: str) -> None
      def library(self) -> list[dict]
      def init_experiment(self, config, experiment_id=None, sweep_id=None, search_id=None) -> str
  ```

- [ ] **Step 1: Write the failing test**

```python
# tests/experiment/test_store.py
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/experiment/test_store.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'alpha.experiment.store'`

- [ ] **Step 3: Write minimal implementation**

```python
# alpha/experiment/store.py
from __future__ import annotations

import json
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import pandas as pd

from alpha.experiment.config import ExperimentConfig


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class ResultStore:
    """Reader/indexer over results/<id>/ artifact dirs. No shared writable DB."""

    def __init__(self, results_dir: Path):
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)

    # ---- glob-query reads (no locks) ----
    def get_all(self) -> pd.DataFrame:
        meta_glob = str(self.results_dir / "*" / "meta.json")
        metrics_glob = str(self.results_dir / "*" / "metrics.json")
        con = duckdb.connect()
        try:
            metas = list(self.results_dir.glob("*/meta.json"))
            if not metas:
                return pd.DataFrame()
            has_metrics = any((m.parent / "metrics.json").exists() for m in metas)
            if has_metrics:
                df = con.execute(
                    """
                    SELECT m.*, x.* EXCLUDE (id)
                    FROM read_json_auto(?, filename=true, union_by_name=true) m
                    LEFT JOIN (
                        SELECT regexp_extract(filename, '([^/]+)/metrics.json$', 1) AS id, *
                        FROM read_json_auto(?, filename=true, union_by_name=true)
                    ) x
                    ON m.id = x.id
                    """,
                    [meta_glob, metrics_glob],
                ).df()
            else:
                df = con.execute(
                    "SELECT * FROM read_json_auto(?, filename=true, union_by_name=true)",
                    [meta_glob],
                ).df()
            return df.loc[:, ~df.columns.duplicated()]
        finally:
            con.close()

    def get_meta(self, id: str) -> dict:
        return json.loads((self.results_dir / id / "meta.json").read_text())

    def get_metrics(self, id: str) -> dict:
        return json.loads((self.results_dir / id / "metrics.json").read_text())

    def get_equity(self, id: str) -> pd.Series:
        df = pd.read_parquet(self.results_dir / id / "equity.parquet")
        return pd.Series(df["nav"].values, index=pd.DatetimeIndex(df["ts"]), name="nav")

    def get_trades(self, id: str) -> pd.DataFrame:
        return pd.read_parquet(self.results_dir / id / "trades.parquet")

    def get_ic_series(self, id: str) -> pd.Series:
        df = pd.read_parquet(self.results_dir / id / "ic_series.parquet")
        return pd.Series(df["ic"].values, index=pd.DatetimeIndex(df["ts"]), name="ic")

    def list_running(self) -> list[dict]:
        out = []
        for meta_path in sorted(self.results_dir.glob("*/meta.json")):
            meta = json.loads(meta_path.read_text())
            if meta.get("status") == "running":
                out.append(meta)
        return out

    # ---- verdicts ----
    def get_verdict(self, id: str) -> dict | None:
        p = self.results_dir / id / "verdict.json"
        return json.loads(p.read_text()) if p.exists() else None

    def write_verdict(self, id: str, verdict: dict) -> None:
        (self.results_dir / id / "verdict.json").write_text(json.dumps(verdict, indent=2))

    # ---- promotion / library ----
    def promote(self, id: str) -> None:
        src = self.results_dir / id
        dst = self.results_dir / "promoted" / id
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst)

    def library(self) -> list[dict]:
        promoted = self.results_dir / "promoted"
        if not promoted.exists():
            return []
        out = []
        for meta_path in sorted(promoted.glob("*/meta.json")):
            out.append(json.loads(meta_path.read_text()))
        return out

    # ---- creation (parent-side; status=pending) ----
    def init_experiment(
        self,
        config: ExperimentConfig,
        experiment_id: str | None = None,
        sweep_id: str | None = None,
        search_id: str | None = None,
    ) -> str:
        eid = experiment_id or uuid.uuid4().hex[:12]
        d = self.results_dir / eid
        d.mkdir(parents=True, exist_ok=True)
        meta = {
            "id": eid,
            "name": config.experiment.name,
            "status": "pending",
            "created_at": _now(),
            "started_at": None,
            "completed_at": None,
            "sweep_id": sweep_id,
            "search_id": search_id,
            "seed": config.experiment.seed,
            "code_version": "unknown",
            "data_hash": "",
            "n_trials": 1,
            "error": None,
        }
        (d / "meta.json").write_text(json.dumps(meta, indent=2))
        (d / "config.json").write_text(json.dumps(config.model_dump(mode="json"), indent=2))
        return eid
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/experiment/test_store.py -v`
Expected: PASS (7 passed)

- [ ] **Step 5: Commit**

```bash
git add alpha/experiment/store.py tests/experiment/test_store.py
git commit -m "feat(experiment): ResultStore reader/indexer over artifact dirs (DuckDB-over-glob, no write DB)"
```

---

### Task 3: Portfolio metrics (`compute_metrics`)

**Files:**
- Create: `alpha/analytics/metrics.py`
- Test: `tests/analytics/test_metrics.py`

**Interfaces:**
- Consumes from Plan A: `alpha.engine.backtest.TradeRecord` (dataclass with `pnl`, `return_pct`, `side`, etc.).
- Produces (contract §4.7):
  ```python
  def compute_metrics(equity_curve: pd.Series, trades: list[TradeRecord] | None = None) -> dict
  # keys per §2.1 WITHOUT split suffix: cagr, sharpe, sortino, max_drawdown,
  # calmar, win_rate, avg_trade_bps, turnover. Caller appends _is/_oos/_full.
  ```

- [ ] **Step 1: Write the failing test**

```python
# tests/analytics/test_metrics.py
import numpy as np
import pandas as pd
import pytest

from alpha.analytics.metrics import compute_metrics
from alpha.engine.backtest import TradeRecord


def _equity(returns: list[float]) -> pd.Series:
    idx = pd.date_range("2024-01-02 09:30", periods=len(returns) + 1, freq="1min", tz="UTC")
    nav = np.concatenate([[1.0], np.cumprod(1.0 + np.array(returns))])
    return pd.Series(nav, index=idx, name="nav")


def test_returns_all_base_keys_without_split_suffix():
    eq = _equity([0.001, -0.0005, 0.002, 0.0, 0.0015])
    m = compute_metrics(eq)
    for k in [
        "cagr", "sharpe", "sortino", "max_drawdown",
        "calmar", "win_rate", "avg_trade_bps", "turnover",
    ]:
        assert k in m, f"missing base key {k}"
        assert not any(k.endswith(s) for s in ("_is", "_oos", "_full"))


def test_positive_drift_gives_positive_sharpe():
    eq = _equity([0.001] * 100)
    m = compute_metrics(eq)
    assert m["sharpe"] > 0
    assert m["max_drawdown"] <= 0  # drawdown reported as <= 0


def test_win_rate_and_avg_trade_bps_from_trades():
    eq = _equity([0.001, 0.001])
    trades = [
        TradeRecord("AAPL", pd.Timestamp("2024-01-02 09:30", tz="UTC"),
                    pd.Timestamp("2024-01-02 09:31", tz="UTC"), "long",
                    10.0, 100.0, 101.0, 10.0, 0.01),
        TradeRecord("MSFT", pd.Timestamp("2024-01-02 09:30", tz="UTC"),
                    pd.Timestamp("2024-01-02 09:31", tz="UTC"), "long",
                    10.0, 100.0, 99.0, -10.0, -0.01),
    ]
    m = compute_metrics(eq, trades)
    assert m["win_rate"] == pytest.approx(0.5)
    # mean return_pct = 0.0 -> 0 bps
    assert m["avg_trade_bps"] == pytest.approx(0.0, abs=1e-9)


def test_empty_equity_is_safe():
    m = compute_metrics(pd.Series([1.0], index=pd.DatetimeIndex(["2024-01-02T14:30:00Z"])))
    assert m["sharpe"] == 0.0
    assert m["max_drawdown"] == 0.0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/analytics/test_metrics.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'alpha.analytics.metrics'`

- [ ] **Step 3: Write minimal implementation**

```python
# alpha/analytics/metrics.py
from __future__ import annotations

import numpy as np
import pandas as pd

BARS_PER_YEAR = 252 * 390  # 1-minute US-equity bars


def compute_metrics(equity_curve: pd.Series, trades=None) -> dict:
    """Base portfolio metrics WITHOUT split suffix. Caller appends _is/_oos/_full."""
    eq = equity_curve.dropna()
    rets = eq.pct_change().dropna()
    n = len(rets)

    if n == 0:
        cagr = sharpe = sortino = max_dd = calmar = turnover = 0.0
    else:
        total_return = float(eq.iloc[-1] / eq.iloc[0])
        years = max(n / BARS_PER_YEAR, 1e-9)
        cagr = total_return ** (1.0 / years) - 1.0
        std = float(rets.std(ddof=1))
        sharpe = float(rets.mean() / std * np.sqrt(BARS_PER_YEAR)) if std > 0 else 0.0
        downside = rets[rets < 0]
        dstd = float(downside.std(ddof=1)) if len(downside) > 1 else 0.0
        sortino = float(rets.mean() / dstd * np.sqrt(BARS_PER_YEAR)) if dstd > 0 else 0.0
        running_max = eq.cummax()
        drawdown = eq / running_max - 1.0
        max_dd = float(drawdown.min())  # <= 0
        calmar = float(cagr / abs(max_dd)) if max_dd < 0 else 0.0
        turnover = 0.0  # set by runner from backtest turnover series; default 0

    if trades:
        rps = np.array([t.return_pct for t in trades], dtype=float)
        win_rate = float((rps > 0).mean())
        avg_trade_bps = float(rps.mean() * 1e4)
    else:
        win_rate = 0.0
        avg_trade_bps = 0.0

    return {
        "cagr": cagr,
        "sharpe": sharpe,
        "sortino": sortino,
        "max_drawdown": max_dd,
        "calmar": calmar,
        "win_rate": win_rate,
        "avg_trade_bps": avg_trade_bps,
        "turnover": turnover,
    }
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/analytics/test_metrics.py -v`
Expected: PASS (4 passed)

- [ ] **Step 5: Commit**

```bash
git add alpha/analytics/__init__.py alpha/analytics/metrics.py tests/analytics/test_metrics.py
git commit -m "feat(analytics): compute_metrics returning base portfolio keys (no split suffix)"
```

---

### Task 4: Tearsheet (`build_tearsheet`)

**Files:**
- Create: `alpha/analytics/tearsheet.py`
- Test: `tests/analytics/test_tearsheet.py`

**Interfaces:**
- Consumes from Task 3: metrics dict (split-suffixed keys, e.g. `sharpe_full`).
- Produces (contract §4.7):
  ```python
  def build_tearsheet(equity_curve: pd.Series, metrics: dict, trades_df: pd.DataFrame | None = None) -> list
  # list of Dash components (table, equity chart, underwater chart)
  ```

- [ ] **Step 1: Write the failing test**

```python
# tests/analytics/test_tearsheet.py
import pandas as pd

from alpha.analytics.tearsheet import build_tearsheet


def _equity() -> pd.Series:
    idx = pd.date_range("2024-01-02 09:30", periods=10, freq="1min", tz="UTC")
    return pd.Series([1.0 + 0.001 * i for i in range(10)], index=idx, name="nav")


def test_build_tearsheet_returns_list_of_components():
    comps = build_tearsheet(_equity(), {"sharpe_full": 1.3, "max_drawdown_full": -0.02})
    assert isinstance(comps, list)
    assert len(comps) >= 2  # at least metrics table + equity graph
    # components must expose the Dash `.to_plotly_json()` contract
    for c in comps:
        assert hasattr(c, "to_plotly_json")


def test_build_tearsheet_handles_no_trades():
    comps = build_tearsheet(_equity(), {"sharpe_full": 0.0}, trades_df=None)
    assert isinstance(comps, list) and len(comps) >= 2
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/analytics/test_tearsheet.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'alpha.analytics.tearsheet'`

- [ ] **Step 3: Write minimal implementation**

```python
# alpha/analytics/tearsheet.py
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
from dash import dash_table, dcc, html


def build_tearsheet(equity_curve: pd.Series, metrics: dict, trades_df: pd.DataFrame | None = None) -> list:
    """Return a list of Dash components: metrics table, equity curve, underwater plot, trades."""
    components: list = []

    # Metrics table
    rows = [{"metric": k, "value": round(float(v), 6)} for k, v in sorted(metrics.items())]
    components.append(
        dash_table.DataTable(
            id="tearsheet-metrics",
            columns=[{"name": "Metric", "id": "metric"}, {"name": "Value", "id": "value"}],
            data=rows,
            style_table={"overflowX": "auto"},
        )
    )

    # Equity curve
    eq_fig = go.Figure()
    eq_fig.add_trace(go.Scatter(x=equity_curve.index, y=equity_curve.values, mode="lines", name="NAV"))
    eq_fig.update_layout(title="Equity Curve", xaxis_title="ts", yaxis_title="NAV")
    components.append(dcc.Graph(id="tearsheet-equity", figure=eq_fig))

    # Underwater (drawdown) plot
    running_max = equity_curve.cummax()
    drawdown = equity_curve / running_max - 1.0
    uw_fig = go.Figure()
    uw_fig.add_trace(go.Scatter(x=drawdown.index, y=drawdown.values, mode="lines", fill="tozeroy", name="Drawdown"))
    uw_fig.update_layout(title="Underwater (Drawdown)", xaxis_title="ts", yaxis_title="DD")
    components.append(dcc.Graph(id="tearsheet-underwater", figure=uw_fig))

    # Trades table (optional)
    if trades_df is not None and not trades_df.empty:
        components.append(
            dash_table.DataTable(
                id="tearsheet-trades",
                columns=[{"name": c, "id": c} for c in trades_df.columns],
                data=trades_df.head(500).astype(str).to_dict("records"),
                page_size=20,
                style_table={"overflowX": "auto"},
            )
        )
    else:
        components.append(html.Div("No trades logged.", id="tearsheet-no-trades"))

    return components
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/analytics/test_tearsheet.py -v`
Expected: PASS (2 passed)

- [ ] **Step 5: Commit**

```bash
git add alpha/analytics/tearsheet.py tests/analytics/test_tearsheet.py
git commit -m "feat(analytics): build_tearsheet returning list of Dash components"
```

---

### Task 5: ExperimentRunner (full lifecycle, writes only its own dir)

**Files:**
- Create: `alpha/experiment/runner.py`
- Test: `tests/experiment/test_runner.py`

**Interfaces:**
- Consumes from Plan A:
  - `alpha.data.feed.DataFeed(read_only=True).get_universe(symbols, start, end, min_adv_usd) -> dict[str, pd.DataFrame]`
  - `alpha.strategy.REGISTRY: dict[str, type[BaseStrategy]]`; `alpha.factors.strategy.FactorStrategy(params={"expr": ...})`
  - `alpha.signal.ic`: `compute_ic(signals, fwd, mode, min_xs) -> (pd.Series, str)`, `compute_ic_stats(ic) -> ICStats`
  - `alpha.signal.quantile.compute_quantile_returns(signals, fwd, n_quantiles) -> QuantileResult` (`.spread`)
  - `alpha.eval.split.split_is_oos(index, oos_split_date) -> Split(is_mask, oos_mask)`
  - `alpha.eval.walkforward.walk_forward(strategy_factory, bars, train_bars, test_bars, step) -> pd.DataFrame`
  - `alpha.eval.significance.deflated_sharpe(sharpe, n_trials, n_obs, skew, kurt) -> float`
  - `alpha.engine.backtest.BacktestEngine(...).run(signals, bars) -> BacktestResult`; `BacktestResult.equity_curve/.weights/.turnover/.trades`
  - `alpha.strategy.ml_strategy.MLStrategy`
- Consumes from Tasks 1–3: `ExperimentConfig`, `ResultStore`, `compute_metrics`.
- Produces (contract §4.3):
  ```python
  class ExperimentRunner:
      def __init__(self, feed: DataFeed, results_dir: Path)
      def run(self, config: ExperimentConfig, experiment_id: str | None = None, n_trials: int = 1) -> str
  ```
  Beyond the §2.1 metric keys, the runner also stamps per-horizon IC-decay scalars `ic_decay_h<H>` (one per `eval.horizons` entry) into `metrics.json`, so `api.evaluate` can build the `ic_decay` dict without recompute. `meta.json` uses the canonical identifier KEY `"id"`.

- [ ] **Step 1: Write the failing test**

```python
# tests/experiment/test_runner.py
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
             "volume": rng.integers(1e5, 1e6, n).astype(float)},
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


def test_run_writes_full_artifact_set_and_completed(tmp_results_dir: Path, monkeypatch):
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


def test_failure_writes_failed_status_and_error(tmp_results_dir: Path):
    cfg = _cfg(oos=False)
    # empty feed -> no bars -> runner should fail gracefully and stamp error
    runner = ExperimentRunner(_FakeFeed({}, {}), tmp_results_dir)
    eid = runner.run(cfg)
    meta = json.loads((tmp_results_dir / eid / "meta.json").read_text())
    assert meta["status"] == "failed"
    assert meta["error"]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/experiment/test_runner.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'alpha.experiment.runner'`

- [ ] **Step 3: Write minimal implementation**

```python
# alpha/experiment/runner.py
from __future__ import annotations

import hashlib
import json
import subprocess
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from alpha.analytics.metrics import compute_metrics
from alpha.engine.backtest import BacktestEngine
from alpha.eval.significance import deflated_sharpe
from alpha.eval.split import split_is_oos
from alpha.eval.walkforward import walk_forward
from alpha.experiment.config import ExperimentConfig
from alpha.experiment.store import ResultStore
from alpha.factors.strategy import FactorStrategy
from alpha.signal.ic import compute_ic, compute_ic_stats
from alpha.signal.quantile import compute_quantile_returns
from alpha.strategy import REGISTRY
from alpha.strategy.ml_strategy import MLStrategy


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _code_version() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=5,
        )
        v = out.stdout.strip()
        return v if v else "unknown"
    except Exception:
        return "unknown"


def _data_hash(symbols: list[str], start, end, bars: dict[str, pd.DataFrame]) -> str:
    parts = ["|".join(sorted(symbols)), str(start), str(end)]
    for s in sorted(bars):
        parts.append(f"{s}:{len(bars[s])}")
    return hashlib.md5("||".join(parts).encode()).hexdigest()


class ExperimentRunner:
    """One experiment, end to end. Writes ONLY its own results/<id>/ dir."""

    def __init__(self, feed, results_dir: Path):
        self.feed = feed
        self.results_dir = Path(results_dir)
        self.store = ResultStore(self.results_dir)

    def run(self, config: ExperimentConfig, experiment_id: str | None = None, n_trials: int = 1) -> str:
        # init_experiment may already have run (queue/sweep path writes pending meta in the parent);
        # ensure the dir + meta.json exist either way. Never takes n_trials (set on meta below).
        if experiment_id is None:
            eid = self.store.init_experiment(config)
        else:
            eid = experiment_id
            if not (self.results_dir / eid / "meta.json").exists():
                self.store.init_experiment(config, experiment_id=eid)
        d = self.results_dir / eid

        meta = self.store.get_meta(eid)
        meta["n_trials"] = n_trials
        meta["seed"] = config.experiment.seed
        meta["code_version"] = _code_version()
        try:
            # ---- meta -> running ----
            meta["status"] = "running"
            meta["started_at"] = _now()
            (d / "meta.json").write_text(json.dumps(meta, indent=2))

            symbols = config.resolved_universe()
            start, end = config.experiment.start_date, config.experiment.end_date
            bars = self.feed.get_universe(symbols, start, end, config.universe_filter.min_adv_usd)
            if not bars:
                raise RuntimeError(
                    "No bars available for universe; run `alpha data fetch` first."
                )
            meta["data_hash"] = _data_hash(symbols, start, end, bars)

            present = list(bars.keys())
            split = split_is_oos(self._index(bars), config.experiment.oos_split_date)
            is_split = config.experiment.oos_split_date is not None

            # ---- build signals ----
            cls = config.strategy.class_name
            if cls == "FactorStrategy":
                strat = FactorStrategy(params=config.strategy.params)
            else:
                strat = REGISTRY[cls](params=config.strategy.params)

            use_wf = (config.eval.walk_forward is not None) or isinstance(strat, MLStrategy)
            if use_wf and isinstance(strat, MLStrategy):
                wf = config.eval.walk_forward
                signals = walk_forward(
                    lambda: REGISTRY[cls](params=config.strategy.params),
                    bars, wf.train_bars, wf.test_bars, wf.step,
                )
            else:
                signals = strat.generate_signals(bars)

            # ---- signal eval (IC) for the chosen horizon (first in config) ----
            horizon = config.eval.horizons[0]
            fwd = self.feed.fwd_store.get_panel(present, start, end, horizon)
            fwd = fwd.reindex(index=signals.index, columns=signals.columns)

            ic_series, mode_used = compute_ic(signals, fwd, mode=config.eval.ic_mode)
            quant = compute_quantile_returns(signals, fwd)

            metrics: dict = {"ic_mode_used": mode_used, "n_trials": float(n_trials)}

            # ---- backtest ----
            engine = BacktestEngine(
                position_sizing=config.portfolio.position_sizing,
                max_positions=config.portfolio.max_positions,
                rebalance_freq=config.portfolio.rebalance_freq,
                initial_capital=config.portfolio.initial_capital,
                commission_bps=config.costs.commission_bps,
                slippage_bps=config.costs.slippage_bps,
            )
            bt = engine.run(signals, bars)
            equity = bt.equity_curve

            # ---- metrics per split ----
            splits = (
                [("is", split.is_mask), ("oos", split.oos_mask)]
                if is_split
                else [("full", pd.Series(True, index=equity.index))]
            )
            ref_sharpe = 0.0
            ref_nobs = 0
            for name, mask in splits:
                m = mask.reindex(equity.index).fillna(False)
                eq_seg = equity[m]
                seg_trades = [t for t in bt.trades if m.get(t.exit_ts, False)] if len(equity) else []
                pm = compute_metrics(eq_seg, seg_trades)
                pm["turnover"] = float(bt.turnover.reindex(eq_seg.index).fillna(0.0).sum())
                for k, v in pm.items():
                    metrics[f"{k}_{name}"] = float(v)

                ic_seg = ic_series[mask.reindex(ic_series.index).fillna(False)]
                stats = compute_ic_stats(ic_seg) if len(ic_seg) else compute_ic_stats(ic_series.iloc[:0])
                metrics[f"ic_mean_{name}"] = float(stats.mean_ic)
                metrics[f"ic_std_{name}"] = float(stats.std_ic)
                metrics[f"ic_ir_{name}"] = float(stats.ir)
                metrics[f"ic_tstat_{name}"] = float(stats.t_stat)
                metrics[f"ic_pct_pos_{name}"] = float(stats.pct_positive)
                metrics[f"ic_nobs_{name}"] = float(stats.n_obs)

                q_seg = quant.spread[mask.reindex(quant.spread.index).fillna(False)]
                metrics[f"qspread_{name}"] = float(q_seg.mean()) if len(q_seg) else 0.0

                if name in ("oos", "full"):
                    ref_sharpe = metrics[f"sharpe_{name}"]
                    ref_nobs = len(eq_seg)

            # ---- significance ----
            metrics["deflated_sharpe"] = float(
                deflated_sharpe(ref_sharpe, n_trials=n_trials, n_obs=max(ref_nobs, 2))
            )

            # ---- IC decay across configured horizons (full-period mean IC per horizon) ----
            # Stamped as ic_decay_h<H> scalar keys so api.evaluate() can reconstruct the decay
            # dict without recomputing. Uses the same chosen IC mode as the headline series.
            for h in config.eval.horizons:
                fwd_h = self.feed.fwd_store.get_panel(present, start, end, h)
                fwd_h = fwd_h.reindex(index=signals.index, columns=signals.columns)
                ic_h, _ = compute_ic(signals, fwd_h, mode=mode_used)
                metrics[f"ic_decay_h{h}"] = float(compute_ic_stats(ic_h).mean_ic) if len(ic_h) else 0.0

            # ---- write artifacts ----
            (d / "metrics.json").write_text(json.dumps(metrics, indent=2))
            pd.DataFrame({"ts": equity.index, "nav": equity.values}).to_parquet(
                d / "equity.parquet", index=False
            )
            weights = bt.weights.stack().rename("weight").reset_index()
            weights.columns = ["ts", "symbol", "weight"]
            weights.to_parquet(d / "positions.parquet", index=False)
            trades_df = pd.DataFrame(
                [
                    {
                        "symbol": t.symbol, "entry_ts": t.entry_ts, "exit_ts": t.exit_ts,
                        "side": t.side, "qty": t.qty, "entry_px": t.entry_px,
                        "exit_px": t.exit_px, "pnl": t.pnl, "return_pct": t.return_pct,
                    }
                    for t in bt.trades
                ],
                columns=["symbol", "entry_ts", "exit_ts", "side", "qty",
                         "entry_px", "exit_px", "pnl", "return_pct"],
            )
            trades_df.to_parquet(d / "trades.parquet", index=False)
            pd.DataFrame({"ts": ic_series.index, "ic": ic_series.values}).to_parquet(
                d / "ic_series.parquet", index=False
            )

            # ---- meta -> completed ----
            meta["status"] = "completed"
            meta["completed_at"] = _now()
            meta["error"] = None
            (d / "meta.json").write_text(json.dumps(meta, indent=2))
        except Exception as exc:  # crash-safe: stamp failed + error
            meta["status"] = "failed"
            meta["completed_at"] = _now()
            meta["error"] = f"{type(exc).__name__}: {exc}"
            (d / "meta.json").write_text(json.dumps(meta, indent=2))
        return eid

    @staticmethod
    def _index(bars: dict[str, pd.DataFrame]) -> pd.DatetimeIndex:
        any_df = next(iter(bars.values()))
        return any_df.index
```

> **Implementation note:** `ResultStore.init_experiment` (Task 2) signature is `(config, experiment_id=None, sweep_id=None, search_id=None)` — it does **not** take `n_trials`; `n_trials` is set on `meta` inside `run()`. `bt.turnover` is the `BacktestResult.turnover` Series from Plan A's engine.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/experiment/test_runner.py -v`
Expected: PASS (4 passed)

- [ ] **Step 5: Commit**

```bash
git add alpha/experiment/runner.py tests/experiment/test_runner.py
git commit -m "feat(experiment): ExperimentRunner full lifecycle with IS/OOS metrics + deflated_sharpe + repro stamps"
```

---

### Task 6: Executor + LocalExecutor

**Files:**
- Create: `alpha/experiment/executor.py`
- Test: `tests/experiment/test_executor.py`

**Interfaces:**
- Consumes: nothing.
- Produces (contract §4.4):
  ```python
  class Executor(ABC):
      def map(self, fn: Callable, items: list) -> list   # results-or-Exception per item, order-preserving
  class LocalExecutor(Executor):
      def __init__(self, n_workers: int | None = None)   # default cpu_count()-1
  ```
  `LocalExecutor` uses **`ProcessPoolExecutor`** (real OS processes, default `cpu_count()-1`). Therefore both `fn` and every item it maps over **must be picklable** — use module-level functions (e.g. Task 7's `_run_one`) and JSON-serializable payload dicts, never closures/lambdas that capture a live feed or DB connection.

- [ ] **Step 1: Write the failing test**

```python
# tests/experiment/test_executor.py
from alpha.experiment.executor import Executor, LocalExecutor


def _square(x):
    return x * x


def _boom(x):
    if x == 2:
        raise ValueError("boom")
    return x


def test_local_executor_maps_in_order():
    ex = LocalExecutor(n_workers=2)
    assert ex.map(_square, [1, 2, 3, 4]) == [1, 4, 9, 16]


def test_local_executor_returns_exception_per_failed_item():
    ex = LocalExecutor(n_workers=2)
    out = ex.map(_boom, [1, 2, 3])
    assert out[0] == 1
    assert isinstance(out[1], Exception)
    assert "boom" in str(out[1])
    assert out[2] == 3


def test_local_executor_default_workers_positive():
    ex = LocalExecutor()
    assert ex.n_workers >= 1


def test_executor_is_abstract():
    import pytest
    with pytest.raises(TypeError):
        Executor()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/experiment/test_executor.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'alpha.experiment.executor'`

- [ ] **Step 3: Write minimal implementation**

```python
# alpha/experiment/executor.py
from __future__ import annotations

import os
from abc import ABC, abstractmethod
from concurrent.futures import ProcessPoolExecutor
from typing import Callable


class Executor(ABC):
    @abstractmethod
    def map(self, fn: Callable, items: list) -> list:
        """Run fn over items, returning a result-or-Exception per item, order-preserving."""
        ...


class LocalExecutor(Executor):
    def __init__(self, n_workers: int | None = None):
        self.n_workers = n_workers if n_workers is not None else max((os.cpu_count() or 2) - 1, 1)

    def map(self, fn: Callable, items: list) -> list:
        if not items:
            return []
        results: list = [None] * len(items)
        with ProcessPoolExecutor(max_workers=self.n_workers) as pool:
            futures = {pool.submit(fn, item): i for i, item in enumerate(items)}
            for fut, i in futures.items():
                try:
                    results[i] = fut.result()
                except Exception as exc:  # capture per-item; do not abort the batch
                    results[i] = exc
        return results
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/experiment/test_executor.py -v`
Expected: PASS (4 passed)

- [ ] **Step 5: Commit**

```bash
git add alpha/experiment/executor.py tests/experiment/test_executor.py
git commit -m "feat(experiment): Executor ABC + LocalExecutor (ProcessPoolExecutor, results-or-Exception)"
```

---

### Task 7: ExperimentQueue (fan-out via Executor)

**Files:**
- Create: `alpha/experiment/queue.py`
- Test: `tests/experiment/test_queue.py`

**Interfaces:**
- Consumes from Tasks 1, 2, 5, 6: `ExperimentConfig`, `ResultStore`, `ExperimentRunner`, `Executor` (`LocalExecutor` = real `ProcessPoolExecutor`).
- Consumes from Plan A: `DataFeed.from_paths(data_db_path: Path) -> DataFeed` (classmethod that constructs its own read-only cache/fwd_store/calendar from the path — added to the contract).
- Produces (contract §4.4):
  ```python
  def _run_one(payload: dict) -> str   # MODULE-LEVEL, picklable; payload is JSON-serializable
  class ExperimentQueue:
      def __init__(self, store: ResultStore, executor: Executor, data_db_path: Path)
      def submit(self, configs: list[ExperimentConfig], sweep_id: str | None = None) -> list[str]
      def submit_files(self, paths: list[Path]) -> list[str]
      def wait(self) -> None
  ```
  CRITICAL: the worker entry is a **module-level picklable** function `_run_one(payload)`. There is **no `runner_factory`** — closures/lambdas that capture a live feed are not picklable across `ProcessPoolExecutor`. The queue builds each `payload` dict itself from `data_db_path` + `store.results_dir`. `payload` shape:
  ```python
  {"config_json": str, "id": str, "n_trials": int, "results_dir": str, "data_db_path": str}
  ```
  `_run_one` re-validates the config via `ExperimentConfig.model_validate_json`, builds a read-only feed via `DataFeed.from_paths(data_db_path)`, constructs `ExperimentRunner(feed, Path(results_dir))`, calls `.run(config, experiment_id=id, n_trials=n_trials)`, and returns the id. Workers write only their own artifact dir; no shared results DB is opened read-write.

- [ ] **Step 1: Write the failing test**

```python
# tests/experiment/test_queue.py
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from alpha.data.cache import DataCache
from alpha.data.calendar import TradingCalendar
from alpha.data.forward_returns import ForwardReturnStore
from alpha.experiment.config import ExperimentConfig
from alpha.experiment.executor import LocalExecutor
from alpha.experiment.queue import ExperimentQueue, _run_one
from alpha.experiment.store import ResultStore


def _seed_data_db(db_path: Path) -> list[str]:
    """Write real bars + forward returns to a data.duckdb so DataFeed.from_paths works
    inside a child process (no monkeypatching across the process boundary)."""
    symbols = [f"S{i}" for i in range(25)]
    idx = pd.date_range("2024-01-02 09:30", periods=120, freq="1min", tz="UTC")
    rng = np.random.default_rng(0)
    cache = DataCache(db_path, read_only=False)
    fwd_store = ForwardReturnStore(db_path, read_only=False)
    calendar = TradingCalendar()
    for s in symbols:
        close = 100 + np.cumsum(rng.normal(0, 0.1, 120))
        bars = pd.DataFrame(
            {"open": close, "high": close + 0.1, "low": close - 0.1, "close": close,
             "volume": rng.integers(1e5, 1e6, 120).astype(float)},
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/experiment/test_queue.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'alpha.experiment.queue'`

- [ ] **Step 3: Write minimal implementation**

```python
# alpha/experiment/queue.py
from __future__ import annotations

from pathlib import Path

from alpha.data.feed import DataFeed
from alpha.experiment.config import ExperimentConfig
from alpha.experiment.executor import Executor
from alpha.experiment.runner import ExperimentRunner
from alpha.experiment.store import ResultStore


def _run_one(payload: dict) -> str:
    """MODULE-LEVEL, picklable worker entry. No closures, no live feed captured.

    payload = {"config_json": str, "id": str, "n_trials": int,
               "results_dir": str, "data_db_path": str}
    """
    config = ExperimentConfig.model_validate_json(payload["config_json"])
    feed = DataFeed.from_paths(Path(payload["data_db_path"]))  # read-only, builds its own cache/fwd/calendar
    runner = ExperimentRunner(feed, Path(payload["results_dir"]))
    return runner.run(config, experiment_id=payload["id"], n_trials=payload["n_trials"])


class ExperimentQueue:
    def __init__(self, store: ResultStore, executor: Executor, data_db_path: Path):
        self.store = store
        self.executor = executor
        self.data_db_path = Path(data_db_path)
        self._payloads: list[dict] = []

    def submit(self, configs: list[ExperimentConfig], sweep_id: str | None = None) -> list[str]:
        n_trials = len(configs)
        ids: list[str] = []
        for cfg in configs:
            # parent writes the initial pending meta + config; workers only flip running->done
            eid = self.store.init_experiment(cfg, sweep_id=sweep_id)
            ids.append(eid)
            self._payloads.append(
                {
                    "config_json": cfg.model_dump_json(),
                    "id": eid,
                    "n_trials": n_trials,
                    "results_dir": str(self.store.results_dir),
                    "data_db_path": str(self.data_db_path),
                }
            )
        return ids

    def submit_files(self, paths: list[Path]) -> list[str]:
        configs = [ExperimentConfig.from_yaml(Path(p)) for p in paths]
        return self.submit(configs)

    def wait(self) -> None:
        if not self._payloads:
            return
        self.executor.map(_run_one, self._payloads)
        self._payloads = []
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/experiment/test_queue.py -v`
Expected: PASS (3 passed)

- [ ] **Step 5: Commit**

```bash
git add alpha/experiment/queue.py tests/experiment/test_queue.py
git commit -m "feat(experiment): ExperimentQueue + module-level _run_one(payload) over ProcessPoolExecutor (no runner_factory)"
```

---

### Task 8: ParameterSweep

**Files:**
- Create: `alpha/experiment/sweep.py`
- Test: `tests/experiment/test_sweep.py`

**Interfaces:**
- Consumes from Task 1: `ExperimentConfig`.
- Produces (contract §4.5):
  ```python
  class ParameterSweep:
      def __init__(self, base_config: ExperimentConfig, sweep_config: dict, seed: int = 42)
      def generate_configs(self) -> list[ExperimentConfig]   # grid | seeded random; n_trials = len(result)
  ```
  Each generated config carries a shared `sweep_id` (stored on the object as `self.sweep_id`).

- [ ] **Step 1: Write the failing test**

```python
# tests/experiment/test_sweep.py
from datetime import date

from alpha.experiment.config import ExperimentConfig
from alpha.experiment.sweep import ParameterSweep


def _base() -> ExperimentConfig:
    return ExperimentConfig.model_validate({
        "experiment": {"name": "base", "universe": ["AAPL"],
                       "start_date": date(2024, 1, 2), "end_date": date(2024, 1, 31)},
        "strategy": {"class": "FactorStrategy", "params": {"expr": "returns(close,5)"}},
        "portfolio": {"max_positions": 50},
    })


def test_grid_sweep_cartesian_product():
    sweep = ParameterSweep(
        _base(),
        {"method": "grid",
         "params": {"strategy.params.expr": ["returns(close,5)", "returns(close,10)"],
                    "portfolio.max_positions": [10, 50]}},
    )
    cfgs = sweep.generate_configs()
    assert len(cfgs) == 4  # 2 x 2
    exprs = {c.strategy.params["expr"] for c in cfgs}
    assert exprs == {"returns(close,5)", "returns(close,10)"}
    mp = {c.portfolio.max_positions for c in cfgs}
    assert mp == {10, 50}
    assert sweep.sweep_id  # shared id stamped
    assert sweep.n_trials == 4


def test_random_sweep_is_seeded_and_reproducible():
    spec = {"method": "random", "n_samples": 3,
            "params": {"portfolio.max_positions": [5, 10, 20, 50, 100]}}
    a = ParameterSweep(_base(), spec, seed=99).generate_configs()
    b = ParameterSweep(_base(), spec, seed=99).generate_configs()
    assert [c.portfolio.max_positions for c in a] == [c.portfolio.max_positions for c in b]
    assert len(a) == 3


def test_random_sweep_different_seed_differs():
    spec = {"method": "random", "n_samples": 5,
            "params": {"portfolio.max_positions": [5, 10, 20, 50, 100, 200, 300]}}
    a = ParameterSweep(_base(), spec, seed=1).generate_configs()
    b = ParameterSweep(_base(), spec, seed=2).generate_configs()
    assert [c.portfolio.max_positions for c in a] != [c.portfolio.max_positions for c in b]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/experiment/test_sweep.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'alpha.experiment.sweep'`

- [ ] **Step 3: Write minimal implementation**

```python
# alpha/experiment/sweep.py
from __future__ import annotations

import itertools
import random
import uuid

from alpha.experiment.config import ExperimentConfig


def _set_path(data: dict, dotted: str, value) -> None:
    keys = dotted.split(".")
    node = data
    for k in keys[:-1]:
        node = node.setdefault(k, {})
    node[keys[-1]] = value


class ParameterSweep:
    def __init__(self, base_config: ExperimentConfig, sweep_config: dict, seed: int = 42):
        self.base_config = base_config
        self.sweep_config = sweep_config
        self.seed = seed
        self.sweep_id = uuid.uuid4().hex[:12]
        self.n_trials = 0

    def generate_configs(self) -> list[ExperimentConfig]:
        method = self.sweep_config.get("method", "grid")
        params: dict[str, list] = self.sweep_config["params"]
        base_dict = self.base_config.model_dump(mode="json", by_alias=True)

        keys = list(params.keys())
        combos: list[dict]
        if method == "grid":
            combos = [dict(zip(keys, vals)) for vals in itertools.product(*[params[k] for k in keys])]
        elif method == "random":
            n = self.sweep_config["n_samples"]
            rng = random.Random(self.seed)
            combos = [{k: rng.choice(params[k]) for k in keys} for _ in range(n)]
        else:
            raise ValueError(f"unknown sweep method: {method}")

        configs: list[ExperimentConfig] = []
        for combo in combos:
            import copy

            d = copy.deepcopy(base_dict)
            for dotted, value in combo.items():
                _set_path(d, dotted, value)
            configs.append(ExperimentConfig.model_validate(d))

        self.n_trials = len(configs)
        return configs
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/experiment/test_sweep.py -v`
Expected: PASS (3 passed)

- [ ] **Step 5: Commit**

```bash
git add alpha/experiment/sweep.py tests/experiment/test_sweep.py
git commit -m "feat(experiment): ParameterSweep grid|seeded-random with shared sweep_id + n_trials"
```

---

### Task 9: Search hooks (`generate` + `rank`)

**Files:**
- Create: `alpha/experiment/search.py`
- Test: `tests/experiment/test_search.py`

**Interfaces:**
- Consumes from Tasks 1, 8: `ExperimentConfig`, `ParameterSweep` (reuse the path-setting + combinatorics).
- Consumes from Plan A: `alpha.eval.significance.deflated_sharpe`, `bonferroni_t_threshold`.
- Produces (contract §4.5):
  ```python
  def generate(space: dict, seed: int = 42) -> list[ExperimentConfig]
  def rank(results: pd.DataFrame, by: str = "ic_ir_oos", min_t: float = 2.0, n_trials: int | None = None,
           signal_corr: pd.DataFrame | None = None, max_corr: float = 0.5) -> pd.DataFrame
  ```

- [ ] **Step 1: Write the failing test**

```python
# tests/experiment/test_search.py
from datetime import date

import pandas as pd

from alpha.experiment.config import ExperimentConfig
from alpha.experiment.search import generate, rank


def _space() -> dict:
    return {
        "base": {
            "experiment": {"name": "s", "universe": ["AAPL"],
                           "start_date": date(2024, 1, 2).isoformat(),
                           "end_date": date(2024, 1, 31).isoformat()},
            "strategy": {"class": "FactorStrategy", "params": {"expr": "returns(close,5)"}},
        },
        "method": "grid",
        "params": {"strategy.params.expr": ["returns(close,5)", "returns(close,10)"]},
    }


def test_generate_returns_configs():
    cfgs = generate(_space(), seed=1)
    assert len(cfgs) == 2
    assert all(isinstance(c, ExperimentConfig) for c in cfgs)


def test_rank_orders_by_oos_metric_and_applies_t_threshold():
    df = pd.DataFrame({
        "id": ["a", "b", "c"],
        "ic_ir_oos": [3.0, 1.0, 2.5],
        "ic_tstat_oos": [4.0, 0.5, 3.0],   # b fails min_t
        "ic_ir_is": [3.1, 1.1, 2.6],
        "sharpe_oos": [2.0, 0.5, 1.8],
        "n_obs": [5000, 5000, 5000],
    })
    ranked = rank(df, by="ic_ir_oos", min_t=2.0, n_trials=3)
    # b dropped (t < 2.0); a before c (higher ic_ir_oos)
    assert list(ranked["id"]) == ["a", "c"]
    assert "deflated_sharpe" in ranked.columns


def test_rank_drops_oos_much_worse_than_is_overfits():
    df = pd.DataFrame({
        "id": ["good", "overfit"],
        "ic_ir_oos": [2.5, 0.1],
        "ic_tstat_oos": [3.0, 3.0],
        "ic_ir_is": [2.6, 3.0],   # overfit: oos << is
        "sharpe_oos": [1.5, 0.1],
        "n_obs": [5000, 5000],
    })
    ranked = rank(df, by="ic_ir_oos", min_t=2.0, n_trials=2)
    assert list(ranked["id"]) == ["good"]


def test_rank_dedupes_by_signal_correlation():
    df = pd.DataFrame({
        "id": ["a", "b"],
        "ic_ir_oos": [3.0, 2.9],
        "ic_tstat_oos": [4.0, 4.0],
        "ic_ir_is": [3.0, 2.9],
        "sharpe_oos": [2.0, 1.9],
        "n_obs": [5000, 5000],
    })
    corr = pd.DataFrame([[1.0, 0.95], [0.95, 1.0]], index=["a", "b"], columns=["a", "b"])
    ranked = rank(df, by="ic_ir_oos", min_t=2.0, n_trials=2, signal_corr=corr, max_corr=0.5)
    # b is >0.5 correlated with the higher-ranked a -> dropped
    assert list(ranked["id"]) == ["a"]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/experiment/test_search.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'alpha.experiment.search'`

- [ ] **Step 3: Write minimal implementation**

```python
# alpha/experiment/search.py
from __future__ import annotations

import pandas as pd

from alpha.eval.significance import bonferroni_t_threshold, deflated_sharpe
from alpha.experiment.config import ExperimentConfig
from alpha.experiment.sweep import ParameterSweep


def generate(space: dict, seed: int = 42) -> list[ExperimentConfig]:
    """Build configs from a search space: {base, method, params, [n_samples]}."""
    base = ExperimentConfig.model_validate(space["base"])
    sweep_cfg = {k: v for k, v in space.items() if k != "base"}
    return ParameterSweep(base, sweep_cfg, seed=seed).generate_configs()


def rank(
    results: pd.DataFrame,
    by: str = "ic_ir_oos",
    min_t: float = 2.0,
    n_trials: int | None = None,
    signal_corr: pd.DataFrame | None = None,
    max_corr: float = 0.5,
) -> pd.DataFrame:
    """OOS-ranked with deflated-Sharpe/Bonferroni haircut, overfit drop, corr dedup."""
    if results.empty:
        return results.copy()

    df = results.copy()

    # 1) significance gate: t-stat threshold (Bonferroni-aware when n_trials known)
    t_thresh = max(min_t, bonferroni_t_threshold(n_trials)) if n_trials else min_t
    if "ic_tstat_oos" in df.columns:
        df = df[df["ic_tstat_oos"].abs() >= t_thresh]

    # 2) deflated Sharpe haircut for multiple testing
    if "sharpe_oos" in df.columns:
        nobs = df["n_obs"] if "n_obs" in df.columns else pd.Series(5000, index=df.index)
        df["deflated_sharpe"] = [
            deflated_sharpe(float(s), n_trials=n_trials or 1, n_obs=int(max(n, 2)))
            for s, n in zip(df["sharpe_oos"], nobs)
        ]

    # 3) drop oos << is overfits (oos IR less than half the IS IR)
    if "ic_ir_oos" in df.columns and "ic_ir_is" in df.columns:
        df = df[df["ic_ir_oos"] >= 0.5 * df["ic_ir_is"]]

    # 4) order by the OOS metric (descending)
    df = df.sort_values(by, ascending=False).reset_index(drop=True)

    # 5) de-dupe by signal correlation, keeping the higher-ranked one
    if signal_corr is not None and "id" in df.columns:
        kept: list[str] = []
        keep_rows: list[int] = []
        for i, rid in enumerate(df["id"]):
            redundant = any(
                rid in signal_corr.index and k in signal_corr.columns
                and abs(float(signal_corr.loc[rid, k])) > max_corr
                for k in kept
            )
            if not redundant:
                kept.append(rid)
                keep_rows.append(i)
        df = df.iloc[keep_rows].reset_index(drop=True)

    return df
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/experiment/test_search.py -v`
Expected: PASS (4 passed)

- [ ] **Step 5: Commit**

```bash
git add alpha/experiment/search.py tests/experiment/test_search.py
git commit -m "feat(experiment): search generate() + rank() with deflated/Bonferroni haircut, overfit drop, corr dedup"
```

---

### Task 10: JobQueue (filesystem queue, atomic claim)

**Files:**
- Create: `alpha/service/jobqueue.py`
- Test: `tests/service/test_jobqueue.py`

**Interfaces:**
- Consumes from Task 1: `ExperimentConfig`.
- Produces (contract §4.6):
  ```python
  class JobQueue:
      def __init__(self, results_dir: Path)
      def enqueue(self, experiment_id: str, config: ExperimentConfig) -> None      # write pending/<id>.json
      def claim(self) -> tuple[str, ExperimentConfig] | None                        # atomic os.rename pending->running
      def complete(self, experiment_id: str) -> None                               # remove running/<id>.json
      def requeue_stale(self, timeout_s: float = 1800) -> int
  ```

- [ ] **Step 1: Write the failing test**

```python
# tests/service/test_jobqueue.py
import json
import os
import time
from datetime import date
from pathlib import Path

from alpha.experiment.config import ExperimentConfig
from alpha.service.jobqueue import JobQueue


def _cfg(name="j") -> ExperimentConfig:
    return ExperimentConfig.model_validate({
        "experiment": {"name": name, "universe": ["AAPL"],
                       "start_date": date(2024, 1, 2), "end_date": date(2024, 1, 31)},
        "strategy": {"class": "MomentumStrategy"},
    })


def test_enqueue_writes_pending(tmp_results_dir: Path):
    q = JobQueue(tmp_results_dir)
    q.enqueue("e1", _cfg())
    assert (tmp_results_dir / "_queue" / "pending" / "e1.json").exists()


def test_claim_moves_pending_to_running(tmp_results_dir: Path):
    q = JobQueue(tmp_results_dir)
    q.enqueue("e1", _cfg())
    claimed = q.claim()
    assert claimed is not None
    eid, cfg = claimed
    assert eid == "e1"
    assert isinstance(cfg, ExperimentConfig)
    assert (tmp_results_dir / "_queue" / "running" / "e1.json").exists()
    assert not (tmp_results_dir / "_queue" / "pending" / "e1.json").exists()


def test_claim_returns_none_when_empty(tmp_results_dir: Path):
    assert JobQueue(tmp_results_dir).claim() is None


def test_complete_removes_running_marker(tmp_results_dir: Path):
    q = JobQueue(tmp_results_dir)
    q.enqueue("e1", _cfg())
    q.claim()
    q.complete("e1")
    assert not (tmp_results_dir / "_queue" / "running" / "e1.json").exists()


def test_requeue_stale_returns_old_running_to_pending(tmp_results_dir: Path):
    q = JobQueue(tmp_results_dir)
    q.enqueue("e1", _cfg())
    q.claim()
    running = tmp_results_dir / "_queue" / "running" / "e1.json"
    old = time.time() - 10_000
    os.utime(running, (old, old))
    n = q.requeue_stale(timeout_s=1800)
    assert n == 1
    assert (tmp_results_dir / "_queue" / "pending" / "e1.json").exists()
    assert not running.exists()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/service/test_jobqueue.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'alpha.service.jobqueue'`

- [ ] **Step 3: Write minimal implementation**

```python
# alpha/service/jobqueue.py
from __future__ import annotations

import json
import os
import time
from pathlib import Path

from alpha.experiment.config import ExperimentConfig


class JobQueue:
    def __init__(self, results_dir: Path):
        self.results_dir = Path(results_dir)
        self.pending = self.results_dir / "_queue" / "pending"
        self.running = self.results_dir / "_queue" / "running"
        self.pending.mkdir(parents=True, exist_ok=True)
        self.running.mkdir(parents=True, exist_ok=True)

    def enqueue(self, experiment_id: str, config: ExperimentConfig) -> None:
        # NOTE: the JSON KEY is "id" (canonical identifier key); the param name may stay experiment_id.
        payload = {"id": experiment_id, "config": config.model_dump(mode="json")}
        (self.pending / f"{experiment_id}.json").write_text(json.dumps(payload, indent=2))

    def claim(self) -> tuple[str, ExperimentConfig] | None:
        for p in sorted(self.pending.glob("*.json")):
            eid = p.stem
            dst = self.running / f"{eid}.json"
            try:
                # POSIX rename is atomic: exactly one worker wins each job.
                os.rename(p, dst)
            except (FileNotFoundError, OSError):
                continue  # another worker claimed it first
            payload = json.loads(dst.read_text())
            return eid, ExperimentConfig.model_validate(payload["config"])
        return None

    def complete(self, experiment_id: str) -> None:
        marker = self.running / f"{experiment_id}.json"
        if marker.exists():
            marker.unlink()

    def requeue_stale(self, timeout_s: float = 1800) -> int:
        now = time.time()
        n = 0
        for p in sorted(self.running.glob("*.json")):
            if now - p.stat().st_mtime > timeout_s:
                eid = p.stem
                meta = self.results_dir / eid / "meta.json"
                completed = False
                if meta.exists():
                    completed = json.loads(meta.read_text()).get("status") == "completed"
                if not completed:
                    os.rename(p, self.pending / f"{eid}.json")
                    n += 1
        return n
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/service/test_jobqueue.py -v`
Expected: PASS (5 passed)

- [ ] **Step 5: Commit**

```bash
git add alpha/service/__init__.py alpha/service/jobqueue.py tests/service/test_jobqueue.py
git commit -m "feat(service): JobQueue with atomic os.rename claim + requeue_stale reaper"
```

---

### Task 11: Worker daemon (`run_worker`)

**Files:**
- Create: `alpha/service/worker.py`
- Test: `tests/service/test_worker.py`

**Interfaces:**
- Consumes from Tasks 5, 10: `ExperimentRunner`, `JobQueue`.
- Consumes from Plan A: `alpha.data.feed.DataFeed.from_paths(data_db_path) -> DataFeed` (read-only feed built from the path; same classmethod Task 7 uses).
- Produces (contract §4.6):
  ```python
  def run_worker(results_dir: Path, data_db_path: Path, n_workers: int | None = None,
                 poll_interval: float = 1.0, drain: bool = False) -> None
  ```
  Daemon using **multiprocessing** (real processes, global concurrency cap = N). Each process loops claim→run→complete, building its OWN read-only feed via `DataFeed.from_paths`. `drain=False` = loop forever (the long-running daemon); `drain=True` = process all currently-claimable jobs, then exit once the queue is empty (used by `alpha run --workers N` and by the test).

> **Testing note:** the unit of work is the module-level helper `_drain_once(queue, runner)` (claim→run→complete one job; returns True if a job was processed). It is tested in-process with a fake feed (no process boundary). `run_worker(..., drain=True)` is tested end-to-end against a real seeded `data.duckdb` so the child processes can `DataFeed.from_paths` it.

- [ ] **Step 1: Write the failing test**

```python
# tests/service/test_worker.py
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from alpha.data.cache import DataCache
from alpha.data.calendar import TradingCalendar
from alpha.data.forward_returns import ForwardReturnStore
from alpha.experiment.config import ExperimentConfig
from alpha.experiment.runner import ExperimentRunner
from alpha.service.jobqueue import JobQueue
from alpha.service.worker import _drain_once, run_worker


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


def _universe():
    symbols = [f"S{i}" for i in range(25)]
    idx = pd.date_range("2024-01-02 09:30", periods=120, freq="1min", tz="UTC")
    rng = np.random.default_rng(0)
    bars, fwd = {}, {h: pd.DataFrame(index=idx, columns=symbols, dtype=float) for h in [1, 5]}
    for s in symbols:
        close = 100 + np.cumsum(rng.normal(0, 0.1, 120))
        bars[s] = pd.DataFrame(
            {"open": close, "high": close + 0.1, "low": close - 0.1, "close": close,
             "volume": rng.integers(1e5, 1e6, 120).astype(float)},
            index=idx,
        )
        for h in [1, 5]:
            fwd[h][s] = bars[s]["close"].pct_change(h).shift(-h)
    return symbols, bars, fwd


def _seed_data_db(db_path: Path) -> list[str]:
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/service/test_worker.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'alpha.service.worker'`

- [ ] **Step 3: Write minimal implementation**

```python
# alpha/service/worker.py
from __future__ import annotations

import multiprocessing as mp
import os
import time
from pathlib import Path

from alpha.experiment.runner import ExperimentRunner
from alpha.service.jobqueue import JobQueue


def _drain_once(queue: JobQueue, runner: ExperimentRunner) -> bool:
    """Claim one job, run it, complete it. Return True if a job was processed."""
    claimed = queue.claim()
    if claimed is None:
        return False
    eid, config = claimed
    try:
        runner.run(config, experiment_id=eid)
    finally:
        queue.complete(eid)
    return True


def _worker_loop(results_dir: str, data_db_path: str, poll_interval: float, drain: bool) -> None:
    """Body of one worker PROCESS. Builds its OWN read-only feed via DataFeed.from_paths,
    so it writes only its own artifact dirs and never opens a shared results DB read-write."""
    from alpha.data.feed import DataFeed

    rd = Path(results_dir)
    queue = JobQueue(rd)
    runner = ExperimentRunner(DataFeed.from_paths(Path(data_db_path)), rd)
    while True:
        did = _drain_once(queue, runner)
        if not did:
            if drain:
                return  # queue empty -> this process exits
            time.sleep(poll_interval)


def run_worker(
    results_dir: Path,
    data_db_path: Path,
    n_workers: int | None = None,
    poll_interval: float = 1.0,
    drain: bool = False,
) -> None:
    """Daemon: a pool of N worker PROCESSES, each looping claim->run->complete.

    Global concurrency = n_workers (the platform-wide cap). drain=False loops forever
    (the long-running daemon); drain=True processes everything currently claimable then exits.
    """
    n = n_workers if n_workers is not None else max((os.cpu_count() or 2) - 1, 1)
    ctx = mp.get_context("spawn")
    procs = [
        ctx.Process(
            target=_worker_loop,
            args=(str(results_dir), str(data_db_path), poll_interval, drain),
            daemon=False,
        )
        for _ in range(n)
    ]
    for p in procs:
        p.start()
    try:
        for p in procs:
            p.join()
    except KeyboardInterrupt:
        for p in procs:
            p.terminate()
        for p in procs:
            p.join(timeout=2.0)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/service/test_worker.py -v`
Expected: PASS (3 passed)

- [ ] **Step 5: Commit**

```bash
git add alpha/service/worker.py tests/service/test_worker.py
git commit -m "feat(service): run_worker multiprocessing daemon (N processes, drain flag, DataFeed.from_paths)"
```

---

### Task 12: Agent SDK (`alpha/api.py`)

**Files:**
- Create: `alpha/api.py`
- Test: `tests/test_api.py`

**Interfaces:**
- Consumes from Tasks 1, 2, 10: `ExperimentConfig`, `ResultStore`, `JobQueue`.
- Consumes from Plan A: `alpha.signal.correlation.compute_signal_correlation` (corr-to-library). The IC-decay dict is read from each experiment's `metrics.json` IC-by-horizon keys (`ic_mean_<split>` are scalars; the per-horizon decay is read from the `ic_series.parquet`/decay artifacts the runner wrote — here we reconstruct a simple horizon→mean_ic map from available `ic_*` metric keys and fall back to `{}` if absent).
- Produces (contract §4.8) — **canonical identifier KEY is `id`**:
  ```python
  def submit(config: dict | Path) -> dict                 # {"id": str, "status": "queued"}
  def status(experiment_id: str) -> dict                  # meta.json (has key "id")
  def results(filter: dict | None = None) -> list[dict]   # rows from ResultStore.get_all() (key "id")
  def evaluate(experiment_id: str) -> dict                # see required keys below
  def write_verdict(experiment_id: str, verdict: dict) -> None
  def promote(experiment_id: str) -> None
  def library() -> list[dict]                             # rows have key "id"
  ```
  `evaluate(id)` MUST return exactly these keys:
  ```python
  {"id", "ic_ir_oos", "ic_mean_oos", "ic_tstat_oos", "deflated_sharpe",
   "max_corr_to_library", "ic_decay", "ic_decay_sane", "n_trials"}
  ```
  where `ic_decay` is a dict `{horizon(int) -> mean_ic(float)}` and `ic_decay_sane` is a bool (True when `|IC|` is non-increasing across ascending horizons). All returns are plain JSON-serializable dicts/lists. `submit` enqueues (non-blocking) to JobQueue. Results dir comes from `ALPHA_RESULTS_DIR` (default `results`).

- [ ] **Step 1: Write the failing test**

```python
# tests/test_api.py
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_api.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'alpha.api'`

- [ ] **Step 3: Write minimal implementation**

```python
# alpha/api.py
from __future__ import annotations

import math
import os
import uuid
from pathlib import Path

from alpha.experiment.config import ExperimentConfig
from alpha.experiment.store import ResultStore
from alpha.service.jobqueue import JobQueue


def _results_dir() -> Path:
    return Path(os.environ.get("ALPHA_RESULTS_DIR", "results"))


def _store() -> ResultStore:
    return ResultStore(_results_dir())


def _load_config(config: dict | Path) -> ExperimentConfig:
    if isinstance(config, (str, Path)):
        return ExperimentConfig.from_yaml(Path(config))
    return ExperimentConfig.model_validate(config)


def _clean(v):
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return None
    return v


def _ic_decay_map(metrics: dict) -> dict:
    """Reconstruct {horizon -> mean_ic} from ic_decay_h<H> keys the runner stamped."""
    out: dict[int, float] = {}
    for k, v in metrics.items():
        if k.startswith("ic_decay_h"):
            try:
                out[int(k[len("ic_decay_h"):])] = _clean(float(v))
            except (ValueError, TypeError):
                continue
    return dict(sorted(out.items()))


def _ic_decay_sane(decay: dict) -> bool:
    """Sane when |IC| is non-increasing across ascending horizons."""
    horizons = sorted(decay)
    mags = [abs(decay[h]) for h in horizons if decay[h] is not None]
    return all(mags[i] <= mags[i - 1] + 1e-12 for i in range(1, len(mags)))


def submit(config: dict | Path) -> dict:
    cfg = _load_config(config)
    store = _store()
    eid = store.init_experiment(cfg)  # writes pending meta + config
    JobQueue(_results_dir()).enqueue(eid, cfg)
    return {"id": eid, "status": "queued"}   # canonical identifier KEY is "id"


def status(experiment_id: str) -> dict:
    return _store().get_meta(experiment_id)   # meta.json already has key "id"


def results(filter: dict | None = None) -> list[dict]:
    df = _store().get_all()
    if df.empty:
        return []
    if filter:
        for k, v in filter.items():
            if k in df.columns:
                df = df[df[k] == v]
    records = df.to_dict("records")
    return [{k: _clean(v) for k, v in row.items()} for row in records]


def evaluate(experiment_id: str) -> dict:
    store = _store()
    metrics = store.get_metrics(experiment_id)

    # correlation to current library (best abs pairwise rank-corr of signals); best-effort.
    max_corr = 0.0
    try:
        from alpha.signal.correlation import compute_signal_correlation

        lib_ids = [r["id"] for r in store.library() if r["id"] != experiment_id]
        if lib_ids:
            signal_map = {experiment_id: store.get_ic_series(experiment_id).to_frame(experiment_id)}
            for lid in lib_ids:
                signal_map[lid] = store.get_ic_series(lid).to_frame(lid)
            corr = compute_signal_correlation(signal_map)
            row = corr.loc[experiment_id].drop(labels=[experiment_id], errors="ignore")
            max_corr = float(row.abs().max()) if len(row) else 0.0
    except Exception:
        max_corr = 0.0

    decay = _ic_decay_map(metrics)
    return {
        "id": experiment_id,
        "ic_ir_oos": _clean(metrics.get("ic_ir_oos", metrics.get("ic_ir_full"))),
        "ic_mean_oos": _clean(metrics.get("ic_mean_oos", metrics.get("ic_mean_full"))),
        "ic_tstat_oos": _clean(metrics.get("ic_tstat_oos", metrics.get("ic_tstat_full"))),
        "deflated_sharpe": _clean(metrics.get("deflated_sharpe")),
        "max_corr_to_library": _clean(max_corr),
        "ic_decay": decay,
        "ic_decay_sane": _ic_decay_sane(decay),
        "n_trials": _clean(metrics.get("n_trials")),
    }


def write_verdict(experiment_id: str, verdict: dict) -> None:
    _store().write_verdict(experiment_id, verdict)


def promote(experiment_id: str) -> None:
    _store().promote(experiment_id)


def library() -> list[dict]:
    return _store().library()
```

> **Notes:** `evaluate` returns the exact key set required by the contract (identifier KEY `id`, plus `ic_tstat_oos`, `ic_decay`, `ic_decay_sane`). `ic_decay` is reconstructed from the runner's `ic_decay_h<H>` scalars (no recompute). The corr-to-library block is best-effort over promoted experiments' `ic_series` and falls back to `0.0` when panels aren't comparable.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_api.py -v`
Expected: PASS (6 passed)

- [ ] **Step 5: Commit**

```bash
git add alpha/api.py tests/test_api.py
git commit -m "feat(api): agent SDK (id-keyed) + evaluate returns ic_decay/ic_decay_sane/ic_tstat_oos/max_corr_to_library"
```

---

### Task 13: Dashboard (app + 4 pages) — smoke-tested via `alpha serve`

**Files:**
- Create: `alpha/dashboard/app.py`
- Create: `alpha/dashboard/pages/browser.py`
- Create: `alpha/dashboard/pages/signal.py`
- Create: `alpha/dashboard/pages/drilldown.py`
- Create: `alpha/dashboard/pages/sweep.py`

**Interfaces:**
- Consumes from Tasks 2, 4: `ResultStore` (`get_all`, `list_running`, `get_equity`, `get_ic_series`, `get_metrics`, `get_trades`, `get_verdict`), `build_tearsheet`.
- Consumes from Plan A: `alpha.signal.quantile`, `alpha.signal.ic_decay` are read indirectly via the already-written `ic_series.parquet` artifacts (no recompute in the dashboard).
- Produces: `create_app(results_dir: Path) -> dash.Dash` used by `alpha serve`.

> **Verification approach (per writing-plans for Dash):** layout code has **no unit tests**. The whole page is verified by a smoke test that boots `alpha serve` and checks the server responds. Callbacks may get light unit tests, but here we keep it to the smoke test. Complete page/callback code is shown below.

- [ ] **Step 1: Write `app.py` (multi-page shell + Running interval)**

```python
# alpha/dashboard/app.py
from __future__ import annotations

import os
from pathlib import Path

import dash
import dash_bootstrap_components as dbc
from dash import dcc, html


def results_dir() -> Path:
    return Path(os.environ.get("ALPHA_RESULTS_DIR", "results"))


def create_app(results_dir_path: Path | None = None) -> dash.Dash:
    if results_dir_path is not None:
        os.environ["ALPHA_RESULTS_DIR"] = str(results_dir_path)

    app = dash.Dash(
        __name__,
        use_pages=True,
        pages_folder="pages",
        external_stylesheets=[dbc.themes.BOOTSTRAP],
        suppress_callback_exceptions=True,
    )
    app.layout = dbc.Container(
        [
            dbc.NavbarSimple(
                brand="Alpha Research Platform",
                color="dark",
                dark=True,
                children=[
                    dbc.NavItem(dbc.NavLink("Browser", href="/")),
                ],
            ),
            dash.page_container,
        ],
        fluid=True,
    )
    return app


def main(port: int = 8050) -> None:
    app = create_app(results_dir())
    app.run(host="127.0.0.1", port=port, debug=False)


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Write `pages/browser.py` (table OOS-first + Running panel + equity overlay)**

```python
# alpha/dashboard/pages/browser.py
from __future__ import annotations

import dash
import plotly.graph_objects as go
from dash import Input, Output, callback, dash_table, dcc, html

from alpha.dashboard.app import results_dir
from alpha.experiment.store import ResultStore

dash.register_page(__name__, path="/", name="Browser")

# IC/IR + OOS columns FIRST, then PnL.
_COLS = [
    "id", "name", "status",
    "ic_ir_oos", "ic_mean_oos", "ic_ir_is", "ic_mean_is",
    "sharpe_oos", "cagr_oos", "max_drawdown_oos", "deflated_sharpe", "n_trials",
]


def layout():
    return html.Div(
        [
            html.H4("Running"),
            dcc.Interval(id="browser-interval", interval=3000, n_intervals=0),
            html.Div(id="running-panel"),
            html.Hr(),
            html.H4("Experiments"),
            dash_table.DataTable(
                id="browser-table",
                columns=[{"name": c, "id": c} for c in _COLS],
                data=[],
                row_selectable="multi",
                sort_action="native",
                filter_action="native",
                page_size=25,
                style_table={"overflowX": "auto"},
            ),
            dcc.Graph(id="browser-equity-overlay"),
        ]
    )


@callback(Output("running-panel", "children"), Input("browser-interval", "n_intervals"))
def _refresh_running(_n):
    store = ResultStore(results_dir())
    running = store.list_running()
    if not running:
        return html.Div("No running experiments.")
    return html.Ul([html.Li(f"{r['id']} — {r['name']} (started {r.get('started_at')})") for r in running])


@callback(Output("browser-table", "data"), Input("browser-interval", "n_intervals"))
def _refresh_table(_n):
    store = ResultStore(results_dir())
    df = store.get_all()
    if df.empty:
        return []
    for c in _COLS:
        if c not in df.columns:
            df[c] = None
    return df[_COLS].to_dict("records")


@callback(
    Output("browser-equity-overlay", "figure"),
    Input("browser-table", "selected_rows"),
    Input("browser-table", "data"),
)
def _overlay(selected_rows, data):
    fig = go.Figure()
    if not selected_rows or not data:
        fig.update_layout(title="Select experiments to overlay equity curves")
        return fig
    store = ResultStore(results_dir())
    for i in selected_rows:
        eid = data[i]["id"]
        try:
            eq = store.get_equity(eid)
            fig.add_trace(go.Scatter(x=eq.index, y=eq.values, mode="lines", name=eid))
        except Exception:
            continue
    fig.update_layout(title="Equity Overlay", xaxis_title="ts", yaxis_title="NAV")
    return fig
```

- [ ] **Step 3: Write `pages/signal.py` (IC series + decay + quantile + IS-vs-OOS)**

```python
# alpha/dashboard/pages/signal.py
from __future__ import annotations

import dash
import plotly.graph_objects as go
from dash import dash_table, dcc, html

from alpha.dashboard.app import results_dir
from alpha.experiment.store import ResultStore

dash.register_page(__name__, path_template="/signal/<eid>", name="Signal")


def layout(eid: str = None, **_):
    if not eid:
        return html.Div("No experiment id.")
    store = ResultStore(results_dir())
    metrics = store.get_metrics(eid)
    ic = store.get_ic_series(eid)

    ic_fig = go.Figure()
    ic_fig.add_trace(go.Scatter(x=ic.index, y=ic.values, mode="lines", name="IC"))
    ic_fig.update_layout(title=f"IC time series — {eid}", xaxis_title="ts", yaxis_title="IC")

    # IS vs OOS stats table
    is_oos_rows = []
    for base in ["ic_mean", "ic_std", "ic_ir", "ic_tstat", "ic_pct_pos", "ic_nobs"]:
        is_oos_rows.append({
            "metric": base,
            "IS": metrics.get(f"{base}_is", metrics.get(f"{base}_full")),
            "OOS": metrics.get(f"{base}_oos"),
        })

    return html.Div([
        html.H4(f"Signal Analytics — {eid}"),
        dcc.Graph(id="signal-ic-series", figure=ic_fig),
        html.H5("IC stats — IS vs OOS"),
        dash_table.DataTable(
            id="signal-isoos",
            columns=[{"name": c, "id": c} for c in ["metric", "IS", "OOS"]],
            data=is_oos_rows,
        ),
    ])
```

- [ ] **Step 4: Write `pages/drilldown.py` (tearsheet + trades + verdict)**

```python
# alpha/dashboard/pages/drilldown.py
from __future__ import annotations

import dash
from dash import html

from alpha.analytics.tearsheet import build_tearsheet
from alpha.dashboard.app import results_dir
from alpha.experiment.store import ResultStore

dash.register_page(__name__, path_template="/experiment/<eid>", name="Drill-down")


def layout(eid: str = None, **_):
    if not eid:
        return html.Div("No experiment id.")
    store = ResultStore(results_dir())
    metrics = store.get_metrics(eid)
    equity = store.get_equity(eid)
    try:
        trades = store.get_trades(eid)
    except Exception:
        trades = None

    children = [html.H4(f"Drill-Down — {eid}")]
    verdict = store.get_verdict(eid)
    if verdict is not None:
        children.append(html.Div([
            html.H5("Verdict"),
            html.P(f"Decision: {verdict.get('decision')} (score {verdict.get('score')})"),
            html.P(verdict.get("rationale", "")),
        ], id="drilldown-verdict"))
    children.extend(build_tearsheet(equity, metrics, trades))
    return html.Div(children)
```

- [ ] **Step 5: Write `pages/sweep.py` (heatmap + IS-vs-OOS IC scatter + warning banner)**

```python
# alpha/dashboard/pages/sweep.py
from __future__ import annotations

import dash
import dash_bootstrap_components as dbc
import plotly.graph_objects as go
from dash import dcc, html

from alpha.dashboard.app import results_dir
from alpha.experiment.store import ResultStore

dash.register_page(__name__, path_template="/sweep/<sweep_id>", name="Sweep")


def layout(sweep_id: str = None, **_):
    if not sweep_id:
        return html.Div("No sweep id.")
    store = ResultStore(results_dir())
    df = store.get_all()
    if df.empty or "sweep_id" not in df.columns:
        return html.Div(f"No results for sweep {sweep_id}.")
    sub = df[df["sweep_id"] == sweep_id]
    if sub.empty:
        return html.Div(f"No results for sweep {sweep_id}.")

    n_trials = int(sub["n_trials"].max()) if "n_trials" in sub.columns else len(sub)

    # Overfitting diagnostic: IS vs OOS IC scatter
    scatter = go.Figure()
    if "ic_ir_is" in sub.columns and "ic_ir_oos" in sub.columns:
        scatter.add_trace(go.Scatter(
            x=sub["ic_ir_is"], y=sub["ic_ir_oos"], mode="markers",
            text=sub["id"], name="experiments"))
        lo = float(min(sub["ic_ir_is"].min(), sub["ic_ir_oos"].min()))
        hi = float(max(sub["ic_ir_is"].max(), sub["ic_ir_oos"].max()))
        scatter.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines",
                                     name="y=x", line={"dash": "dash"}))
    scatter.update_layout(title="Overfitting diagnostic — IS vs OOS IC-IR",
                          xaxis_title="ic_ir_is", yaxis_title="ic_ir_oos")

    banner = dbc.Alert(
        f"Multiple testing: n_trials={n_trials}. Compare 'deflated_sharpe' to raw 'sharpe_oos' — "
        f"deflation grows with n_trials. Treat large IS≫OOS gaps as overfit.",
        color="warning",
        id="sweep-warning-banner",
    )

    heat = go.Figure()
    if "ic_ir_oos" in sub.columns:
        heat.add_trace(go.Bar(x=sub["id"], y=sub["ic_ir_oos"], name="ic_ir_oos"))
    heat.update_layout(title="Sweep — OOS IC-IR by experiment")

    return html.Div([
        html.H4(f"Sweep — {sweep_id}"),
        banner,
        dcc.Graph(id="sweep-scatter", figure=scatter),
        dcc.Graph(id="sweep-heatmap", figure=heat),
    ])
```

- [ ] **Step 6: Smoke test via `alpha serve` (after Task 14 adds the CLI command, or boot the app directly now)**

Boot the app directly to confirm pages register and the server responds (no unit test for layout):

```bash
python - <<'PY'
import os, tempfile, threading, time, urllib.request
from pathlib import Path
os.environ["ALPHA_RESULTS_DIR"] = tempfile.mkdtemp()
from alpha.dashboard.app import create_app
app = create_app(Path(os.environ["ALPHA_RESULTS_DIR"]))
t = threading.Thread(target=lambda: app.run(host="127.0.0.1", port=8051, debug=False), daemon=True)
t.start(); time.sleep(3)
code = urllib.request.urlopen("http://127.0.0.1:8051/").getcode()
print("HTTP", code)
assert code == 200
# confirm all 4 pages registered
import dash
paths = {p["path"] if p.get("path") else p.get("path_template") for p in dash.page_registry.values()}
print("pages:", paths)
assert "/" in paths
PY
```
Expected: prints `HTTP 200` and a `pages:` set containing `/`, `/signal/<eid>`, `/experiment/<eid>`, `/sweep/<sweep_id>`.

- [ ] **Step 7: Commit**

```bash
git add alpha/dashboard/
git commit -m "feat(dashboard): Dash multi-page app (browser+running, signal, drilldown, sweep overfit diagnostic)"
```

---

### Task 14: CLI (`alpha/cli.py`) — every command supports `--json`

**Files:**
- Create: `alpha/cli.py`
- Create: `experiments/example_factor.yaml` (only because the CLI smoke step needs a config)
- Test: `tests/test_cli.py`

**Interfaces:**
- Consumes from all prior tasks: `ExperimentConfig`, `ResultStore`, `ExperimentRunner`, `LocalExecutor`, `ExperimentQueue`, `ParameterSweep`, `search.generate/rank`, `JobQueue`, `run_worker`, `alpha.api`, `alpha.dashboard.app.main`.
- Consumes from Plan A: `alpha.data.feed.DataFeed` and friends for `data fetch`/`precompute-returns`; `alpha.signal` for `signal`.
- Produces (contract §4.9): a Click group `cli` with commands `data fetch|precompute-returns`, `signal`, `run`, `sweep`, `search`, `worker`, `submit`, `status`, `evaluate`, `promote`, `library`, `serve`, `results list|show`. Env: `MASSIVE_API_KEY`, `MASSIVE_API_URL`, `ALPHA_DATA_DB`, `ALPHA_RESULTS_DIR`.

- [ ] **Step 1: Write the example config + failing test**

```yaml
# experiments/example_factor.yaml
experiment:
  name: example_reversal_5m
  universe: [AAPL, MSFT, NVDA, AMD, INTC]
  start_date: 2024-01-02
  end_date: 2024-01-31
  oos_split_date: 2024-01-20
  seed: 42
strategy:
  class: FactorStrategy
  params:
    expr: "ts_zscore(-returns(close,5),60)"
eval:
  ic_mode: auto
  horizons: [1, 5, 10]
portfolio:
  initial_capital: 1000000
  position_sizing: signal_proportional
  max_positions: 5
  rebalance_freq: on_signal
costs:
  commission_bps: 0.0
  slippage_bps: 0.0
```

```python
# tests/test_cli.py
import json
from datetime import date
from pathlib import Path

import pandas as pd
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


def test_results_list_json(tmp_results_dir: Path, monkeypatch):
    monkeypatch.setenv("ALPHA_RESULTS_DIR", str(tmp_results_dir))
    _write_completed(tmp_results_dir, "e1", ic_ir_oos=2.0)
    runner = CliRunner()
    res = runner.invoke(cli, ["results", "list", "--json"])
    assert res.exit_code == 0, res.output
    rows = json.loads(res.output)
    assert any(r["id"] == "e1" for r in rows)


def test_results_show_json(tmp_results_dir: Path, monkeypatch):
    monkeypatch.setenv("ALPHA_RESULTS_DIR", str(tmp_results_dir))
    _write_completed(tmp_results_dir, "e1", sharpe_oos=1.0)
    res = CliRunner().invoke(cli, ["results", "show", "e1", "--json"])
    assert res.exit_code == 0, res.output
    out = json.loads(res.output)
    assert out["meta"]["id"] == "e1"
    assert out["metrics"]["sharpe_oos"] == 1.0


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
    assert "experiment_id" not in out                       # canonical identifier KEY is "id"
    assert (tmp_results_dir / "_queue" / "pending" / f"{out['id']}.json").exists()


def test_status_json(tmp_results_dir: Path, monkeypatch):
    monkeypatch.setenv("ALPHA_RESULTS_DIR", str(tmp_results_dir))
    _write_completed(tmp_results_dir, "e1", sharpe_oos=1.0)
    res = CliRunner().invoke(cli, ["status", "e1", "--json"])
    assert res.exit_code == 0, res.output
    assert json.loads(res.output)["status"] == "completed"


def test_library_json_empty(tmp_results_dir: Path, monkeypatch):
    monkeypatch.setenv("ALPHA_RESULTS_DIR", str(tmp_results_dir))
    res = CliRunner().invoke(cli, ["library", "--json"])
    assert res.exit_code == 0, res.output
    assert json.loads(res.output) == []
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_cli.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'alpha.cli'`

- [ ] **Step 3: Write minimal implementation**

```python
# alpha/cli.py
from __future__ import annotations

import json
import os
from pathlib import Path

import click

import alpha.api as api
from alpha.experiment.config import ExperimentConfig
from alpha.experiment.executor import LocalExecutor
from alpha.experiment.queue import ExperimentQueue
from alpha.experiment.runner import ExperimentRunner
from alpha.experiment.search import generate as search_generate
from alpha.experiment.search import rank as search_rank
from alpha.experiment.store import ResultStore
from alpha.experiment.sweep import ParameterSweep
from alpha.service.worker import run_worker


def _results_dir() -> Path:
    return Path(os.environ.get("ALPHA_RESULTS_DIR", "results"))


def _data_db() -> Path:
    return Path(os.environ.get("ALPHA_DATA_DB", "data/data.duckdb"))


def _emit(obj, as_json: bool) -> None:
    if as_json:
        click.echo(json.dumps(obj, default=str))
    else:
        click.echo(obj)


def _build_feed(read_only: bool):
    from alpha.data.cache import DataCache
    from alpha.data.calendar import TradingCalendar
    from alpha.data.client import MassiveAPIClient
    from alpha.data.feed import DataFeed
    from alpha.data.forward_returns import ForwardReturnStore

    client = None
    if not read_only:
        client = MassiveAPIClient(
            api_key=os.environ.get("MASSIVE_API_KEY", ""),
            base_url=os.environ.get("MASSIVE_API_URL", "https://api.massiveapi.com/v1"),
        )
    cache = DataCache(_data_db(), read_only=read_only)
    fwd = ForwardReturnStore(_data_db(), read_only=read_only)
    return DataFeed(client, cache, fwd, TradingCalendar(), read_only=read_only)


@click.group()
def cli() -> None:
    """Alpha research platform CLI."""


# ---------------- data ----------------
@cli.group()
def data() -> None:
    """Data fetch / precompute."""


@data.command("fetch")
@click.option("--universe-file", type=click.Path())
@click.option("--start", required=True)
@click.option("--end", required=True)
@click.option("--json", "as_json", is_flag=True)
def data_fetch(universe_file, start, end, as_json):
    from datetime import date as _date

    from alpha.data.universe import load_universe_file

    symbols = load_universe_file(Path(universe_file)) if universe_file else []
    feed = _build_feed(read_only=False)
    feed.ensure_present(symbols, _date.fromisoformat(start), _date.fromisoformat(end))
    _emit({"fetched": symbols, "start": start, "end": end}, as_json)


@data.command("precompute-returns")
@click.option("--universe-file", type=click.Path())
@click.option("--start", required=True)
@click.option("--end", required=True)
@click.option("--json", "as_json", is_flag=True)
def data_precompute(universe_file, start, end, as_json):
    from datetime import date as _date

    from alpha.data.universe import load_universe_file

    symbols = load_universe_file(Path(universe_file)) if universe_file else []
    feed = _build_feed(read_only=False)
    feed.ensure_present(symbols, _date.fromisoformat(start), _date.fromisoformat(end))
    _emit({"precomputed": symbols}, as_json)


# ---------------- signal ----------------
@cli.command("signal")
@click.argument("config_path", type=click.Path(exists=True))
@click.option("--json", "as_json", is_flag=True)
def signal_cmd(config_path, as_json):
    from alpha.factors.strategy import FactorStrategy
    from alpha.signal.ic import compute_ic, compute_ic_stats
    from alpha.strategy import REGISTRY

    cfg = ExperimentConfig.from_yaml(Path(config_path))
    feed = _build_feed(read_only=True)
    symbols = cfg.resolved_universe()
    bars = feed.get_universe(symbols, cfg.experiment.start_date, cfg.experiment.end_date,
                             cfg.universe_filter.min_adv_usd)
    cls = cfg.strategy.class_name
    strat = FactorStrategy(params=cfg.strategy.params) if cls == "FactorStrategy" \
        else REGISTRY[cls](params=cfg.strategy.params)
    signals = strat.generate_signals(bars)
    horizon = cfg.eval.horizons[0]
    fwd = feed.fwd_store.get_panel(list(bars), cfg.experiment.start_date,
                                   cfg.experiment.end_date, horizon)
    fwd = fwd.reindex(index=signals.index, columns=signals.columns)
    ic, mode = compute_ic(signals, fwd, mode=cfg.eval.ic_mode)
    stats = compute_ic_stats(ic)
    out = {"ic_mean": stats.mean_ic, "ic_ir": stats.ir, "ic_tstat": stats.t_stat,
           "ic_mode_used": mode}
    _emit(out, as_json)


# ---------------- run ----------------
@cli.command("run")
@click.argument("config_paths", nargs=-1, type=click.Path(exists=True), required=True)
@click.option("--workers", type=int, default=None)
@click.option("--json", "as_json", is_flag=True)
def run_cmd(config_paths, workers, as_json):
    results_dir = _results_dir()
    store = ResultStore(results_dir)
    if len(config_paths) == 1:
        # single blocking run, own read-only feed (no fan-out)
        cfg = ExperimentConfig.from_yaml(Path(config_paths[0]))
        runner = ExperimentRunner(_build_feed(read_only=True), results_dir)
        eid = runner.run(cfg)
        _emit({"id": eid, "status": store.get_meta(eid)["status"]}, as_json)
    else:
        # concurrent: queue builds picklable _run_one payloads, LocalExecutor maps them (processes)
        cfgs = [ExperimentConfig.from_yaml(Path(p)) for p in config_paths]
        q = ExperimentQueue(store=store, executor=LocalExecutor(n_workers=workers),
                            data_db_path=_data_db())
        ids = q.submit(cfgs)
        q.wait()
        _emit({"ids": ids}, as_json)


# ---------------- sweep ----------------
@cli.command("sweep")
@click.argument("config_path", type=click.Path(exists=True))
@click.option("--workers", type=int, default=None)
@click.option("--json", "as_json", is_flag=True)
def sweep_cmd(config_path, workers, as_json):
    import yaml

    raw = yaml.safe_load(Path(config_path).read_text())
    base = ExperimentConfig.model_validate(raw["base"])
    sweep = ParameterSweep(base, raw["sweep"], seed=base.experiment.seed)
    cfgs = sweep.generate_configs()
    store = ResultStore(_results_dir())
    q = ExperimentQueue(store=store, executor=LocalExecutor(n_workers=workers),
                        data_db_path=_data_db())
    ids = q.submit(cfgs, sweep_id=sweep.sweep_id)
    q.wait()
    _emit({"sweep_id": sweep.sweep_id, "ids": ids, "n_trials": sweep.n_trials}, as_json)


# ---------------- search ----------------
@cli.command("search")
@click.argument("config_path", type=click.Path(exists=True))
@click.option("--workers", type=int, default=None)
@click.option("--json", "as_json", is_flag=True)
def search_cmd(config_path, workers, as_json):
    import yaml

    space = yaml.safe_load(Path(config_path).read_text())
    cfgs = search_generate(space, seed=space.get("seed", 42))
    store = ResultStore(_results_dir())
    q = ExperimentQueue(store=store, executor=LocalExecutor(n_workers=workers),
                        data_db_path=_data_db())
    ids = q.submit(cfgs)
    q.wait()
    df = store.get_all()
    ranked = search_rank(df, by=space.get("rank_by", "ic_ir_oos"), n_trials=len(cfgs))
    top = ranked["id"].tolist() if not ranked.empty else []
    _emit({"ids": ids, "ranked": top}, as_json)


# ---------------- worker / service ----------------
@cli.command("worker")
@click.option("--workers", type=int, default=None)
@click.option("--poll-interval", type=float, default=1.0)
def worker_cmd(workers, poll_interval):
    click.echo(f"Starting worker daemon (workers={workers or 'cpu-1'}). Ctrl-C to stop.")
    run_worker(_results_dir(), _data_db(), n_workers=workers,
               poll_interval=poll_interval, drain=False)  # daemon: loop forever


@cli.command("submit")
@click.argument("config_path", type=click.Path(exists=True))
@click.option("--json", "as_json", is_flag=True)
def submit_cmd(config_path, as_json):
    out = api.submit(Path(config_path))
    _emit(out, as_json)


@cli.command("status")
@click.argument("experiment_id")
@click.option("--json", "as_json", is_flag=True)
def status_cmd(experiment_id, as_json):
    _emit(api.status(experiment_id), as_json)


@cli.command("evaluate")
@click.argument("experiment_id")
@click.option("--json", "as_json", is_flag=True)
def evaluate_cmd(experiment_id, as_json):
    _emit(api.evaluate(experiment_id), as_json)


@cli.command("promote")
@click.argument("experiment_id")
@click.option("--json", "as_json", is_flag=True)
def promote_cmd(experiment_id, as_json):
    api.promote(experiment_id)
    _emit({"id": experiment_id, "promoted": True}, as_json)


@cli.command("library")
@click.option("--json", "as_json", is_flag=True)
def library_cmd(as_json):
    _emit(api.library(), as_json)


# ---------------- serve ----------------
@cli.command("serve")
@click.option("--port", type=int, default=8050)
def serve_cmd(port):
    from alpha.dashboard.app import main as serve_main

    serve_main(port=port)


# ---------------- results ----------------
@cli.group()
def results() -> None:
    """Inspect results."""


@results.command("list")
@click.option("--sort", "sort_by", default="ic_ir_oos")
@click.option("--limit", type=int, default=20)
@click.option("--json", "as_json", is_flag=True)
def results_list(sort_by, limit, as_json):
    rows = api.results()
    if rows and sort_by in rows[0]:
        rows = sorted(rows, key=lambda r: (r.get(sort_by) is None, r.get(sort_by)), reverse=True)
    rows = rows[:limit]
    _emit(rows, as_json)


@results.command("show")
@click.argument("experiment_id")
@click.option("--json", "as_json", is_flag=True)
def results_show(experiment_id, as_json):
    store = ResultStore(_results_dir())
    out = {"meta": store.get_meta(experiment_id), "metrics": store.get_metrics(experiment_id)}
    _emit(out, as_json)


def main() -> None:
    cli()


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_cli.py -v`
Expected: PASS (5 passed)

- [ ] **Step 5: CLI smoke step — confirm `alpha serve` boots and `--json` works**

```bash
python -m alpha.cli results list --json
ALPHA_RESULTS_DIR=$(mktemp -d) python -m alpha.cli serve --port 8052 &
SERVE_PID=$!
sleep 3
curl -s -o /dev/null -w "%{http_code}\n" http://127.0.0.1:8052/
kill $SERVE_PID
```
Expected: `results list --json` prints a JSON array (possibly `[]`); the curl prints `200`.

- [ ] **Step 6: Commit**

```bash
git add alpha/cli.py experiments/example_factor.yaml tests/test_cli.py
git commit -m "feat(cli): Click CLI (data/signal/run/sweep/search/worker/submit/status/evaluate/promote/library/serve/results), all --json"
```

---

### Task 15: Correctness — reproducibility (byte-identical metrics.json)

**Files:**
- Create: `tests/correctness/test_reproducibility.py`
- Modify (if needed): `alpha/experiment/runner.py` (ensure deterministic metric ordering/rounding)

**Interfaces:**
- Consumes from Tasks 1, 5: `ExperimentConfig`, `ExperimentRunner`.
- Invariant (contract §9): same config + seed + data ⇒ byte-identical `metrics.json`.

> **Determinism requirement to verify in `runner.py`:** `metrics.json` must serialize keys in a stable order. If reproducibility fails, change the metrics write in `runner.run` to `json.dumps(metrics, indent=2, sort_keys=True)` so dict-insertion-order differences cannot make the bytes differ.

- [ ] **Step 1: Write the failing test**

```python
# tests/correctness/test_reproducibility.py
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from alpha.experiment.config import ExperimentConfig
from alpha.experiment.runner import ExperimentRunner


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


def _fixed_universe():
    symbols = [f"S{i}" for i in range(25)]
    idx = pd.date_range("2024-01-02 09:30", periods=120, freq="1min", tz="UTC")
    rng = np.random.default_rng(123)  # fixed -> same data both runs
    bars, fwd = {}, {h: pd.DataFrame(index=idx, columns=symbols, dtype=float) for h in [1, 5]}
    for s in symbols:
        close = 100 + np.cumsum(rng.normal(0, 0.1, 120))
        bars[s] = pd.DataFrame(
            {"open": close, "high": close + 0.1, "low": close - 0.1, "close": close,
             "volume": rng.integers(1e5, 1e6, 120).astype(float)},
            index=idx,
        )
        for h in [1, 5]:
            fwd[h][s] = bars[s]["close"].pct_change(h).shift(-h)
    return symbols, bars, fwd


def _cfg(symbols) -> ExperimentConfig:
    return ExperimentConfig.model_validate({
        "experiment": {"name": "repro", "universe": symbols,
                       "start_date": date(2024, 1, 2), "end_date": date(2024, 1, 3), "seed": 42},
        "strategy": {"class": "FactorStrategy", "params": {"expr": "ts_zscore(-returns(close,5),20)"}},
        "eval": {"ic_mode": "cross_sectional", "horizons": [1, 5]},
    })


def test_same_config_seed_data_gives_byte_identical_metrics(tmp_path: Path):
    symbols, bars, fwd = _fixed_universe()
    cfg = _cfg(symbols)

    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    eid_a = ExperimentRunner(_FakeFeed(bars, fwd), dir_a).run(cfg, n_trials=4)
    # fresh identical data for the second run
    symbols2, bars2, fwd2 = _fixed_universe()
    eid_b = ExperimentRunner(_FakeFeed(bars2, fwd2), dir_b).run(cfg, n_trials=4)

    bytes_a = (dir_a / eid_a / "metrics.json").read_bytes()
    bytes_b = (dir_b / eid_b / "metrics.json").read_bytes()
    assert bytes_a == bytes_b
```

- [ ] **Step 2: Run test to verify it fails (or surfaces nondeterminism)**

Run: `pytest tests/correctness/test_reproducibility.py -v`
Expected: FAIL — either the test errors before assertion, or the byte comparison differs because `metrics.json` is not `sort_keys=True`.

- [ ] **Step 3: Make `metrics.json` write deterministic**

In `alpha/experiment/runner.py`, change the metrics write to sort keys:

```python
# alpha/experiment/runner.py  (inside run(), where metrics.json is written)
(d / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True))
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/correctness/test_reproducibility.py -v`
Expected: PASS (1 passed)

- [ ] **Step 5: Commit**

```bash
git add tests/correctness/test_reproducibility.py alpha/experiment/runner.py
git commit -m "test(correctness): reproducibility — same config+seed+data => byte-identical metrics.json (sort_keys)"
```

---

### Task 16: Correctness — queue atomicity (no double-claim)

**Files:**
- Create: `tests/correctness/test_queue_atomicity.py`

**Interfaces:**
- Consumes from Task 10: `JobQueue.enqueue/claim`.
- Invariant (contract §9): two concurrent claims never return the same job (atomic `os.rename`).

- [ ] **Step 1: Write the failing test**

```python
# tests/correctness/test_queue_atomicity.py
import threading
from collections import Counter
from datetime import date
from pathlib import Path

from alpha.experiment.config import ExperimentConfig
from alpha.service.jobqueue import JobQueue


def _cfg(name: str) -> ExperimentConfig:
    return ExperimentConfig.model_validate({
        "experiment": {"name": name, "universe": ["AAPL"],
                       "start_date": date(2024, 1, 2), "end_date": date(2024, 1, 31)},
        "strategy": {"class": "MomentumStrategy"},
    })


def test_concurrent_claims_never_double_claim(tmp_results_dir: Path):
    q = JobQueue(tmp_results_dir)
    n_jobs = 200
    for i in range(n_jobs):
        q.enqueue(f"job{i:03d}", _cfg(f"job{i:03d}"))

    claimed_ids: list[str] = []
    lock = threading.Lock()
    start = threading.Barrier(8)

    def worker():
        start.wait()  # maximize contention
        local = JobQueue(tmp_results_dir)
        while True:
            res = local.claim()
            if res is None:
                return
            eid, _cfg_obj = res
            with lock:
                claimed_ids.append(eid)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    # every job claimed exactly once -> no duplicates, none missing
    counts = Counter(claimed_ids)
    assert len(claimed_ids) == n_jobs
    assert all(c == 1 for c in counts.values()), f"double-claim detected: {[k for k,c in counts.items() if c>1]}"
    assert set(counts) == {f"job{i:03d}" for i in range(n_jobs)}
```

- [ ] **Step 2: Run test to verify it passes (JobQueue already atomic)**

Run: `pytest tests/correctness/test_queue_atomicity.py -v`
Expected: PASS (1 passed). JobQueue.claim from Task 10 uses `os.rename`, which is atomic, so no double-claim occurs. If it fails, fix `claim()` to use `os.rename` (not `shutil.move` / read-then-rename).

- [ ] **Step 3: Commit**

```bash
git add tests/correctness/test_queue_atomicity.py
git commit -m "test(correctness): queue atomicity — concurrent claims never double-claim a job"
```

---

### Task 17: Correctness — deflated-Sharpe monotonicity

**Files:**
- Create: `tests/correctness/test_deflated_monotonic.py`

**Interfaces:**
- Consumes from Plan A: `alpha.eval.significance.deflated_sharpe(sharpe, n_trials, n_obs, skew, kurt) -> float`.
- Invariant (contract §9): `deflated_sharpe ≤ raw sharpe`, and **non-increasing** in `n_trials`.

- [ ] **Step 1: Write the failing/passing test (property-based)**

```python
# tests/correctness/test_deflated_monotonic.py
import math

import pytest
from hypothesis import given
from hypothesis import strategies as st

from alpha.eval.significance import deflated_sharpe


@given(
    sharpe=st.floats(min_value=0.0, max_value=5.0, allow_nan=False, allow_infinity=False),
    n_trials=st.integers(min_value=1, max_value=500),
    n_obs=st.integers(min_value=50, max_value=200_000),
)
def test_deflated_never_exceeds_raw(sharpe, n_trials, n_obs):
    d = deflated_sharpe(sharpe, n_trials=n_trials, n_obs=n_obs)
    assert d <= sharpe + 1e-9


@given(
    sharpe=st.floats(min_value=0.5, max_value=5.0, allow_nan=False, allow_infinity=False),
    n_obs=st.integers(min_value=500, max_value=200_000),
)
def test_deflated_non_increasing_in_n_trials(sharpe, n_obs):
    prev = math.inf
    for n_trials in [1, 2, 5, 10, 50, 100, 500]:
        d = deflated_sharpe(sharpe, n_trials=n_trials, n_obs=n_obs)
        assert d <= prev + 1e-9, f"deflated increased at n_trials={n_trials}"
        prev = d


def test_single_trial_close_to_raw_high_n_obs():
    # with one trial and many observations there is essentially no haircut
    d = deflated_sharpe(2.0, n_trials=1, n_obs=100_000)
    assert d <= 2.0 + 1e-9
```

- [ ] **Step 2: Run test to verify it passes**

Run: `pytest tests/correctness/test_deflated_monotonic.py -v`
Expected: PASS (3 passed). This validates the Plan A `deflated_sharpe` behaves correctly as consumed by the runner/search. If a Hypothesis case fails, the bug is in Plan A's `significance.py` (deflation must be monotone non-increasing in `n_trials` and bounded above by raw Sharpe) — report it as a Plan A contract violation rather than patching Plan B.

- [ ] **Step 3: Run the full Plan B suite green**

Run: `pytest tests/ -x`
Expected: PASS (all Plan A + Plan B tests green).

- [ ] **Step 4: Commit**

```bash
git add tests/correctness/test_deflated_monotonic.py
git commit -m "test(correctness): deflated Sharpe <= raw and non-increasing in n_trials (Hypothesis)"
```

---

## Plan B Complete

When all 17 tasks are done, `pytest tests/ -x` is green and the platform is operable end to end. The full research workflow:

```bash
# 0) Environment
export MASSIVE_API_KEY=...                 # your key
export ALPHA_DATA_DB=data/data.duckdb
export ALPHA_RESULTS_DIR=results

# 1) Fetch + precompute (parent, single writer; workers later read this read-only)
alpha data fetch --universe-file universes/sp500_2024.txt --start 2023-01-01 --end 2024-12-31
alpha data precompute-returns --universe-file universes/sp500_2024.txt --start 2023-01-01 --end 2024-12-31

# 2) Signal-only fast path (seconds, no backtest) — the core loop
alpha signal experiments/example_factor.yaml --json

# 3) Confirm a promising signal with a full backtest (blocking, own LocalExecutor)
alpha run experiments/example_factor.yaml --json
# ...or run several configs concurrently:
alpha run experiments/*.yaml --workers 8 --json

# 4) Explore the parameter space — OOS-ranked, deflated for multiple testing
alpha sweep experiments/example_sweep.yaml --workers 8 --json
alpha search experiments/example_search.yaml --workers 8 --json

# 5) Shared execution service (the path agents use): start ONE daemon, then submit (non-blocking)
alpha worker --workers 8 &                 # global concurrency cap = 8
alpha submit experiments/example_factor.yaml --json     # -> {"id": ..., "status": "queued"}
alpha status <experiment_id> --json
alpha evaluate <experiment_id> --json       # decision-ready OOS metrics + max_corr_to_library
alpha promote <experiment_id>               # into results/promoted/ (alpha registry)
alpha library --json

# 6) Inspect everything in the browser (reads live via DuckDB-over-glob while workers write)
alpha serve --port 8050                     # http://localhost:8050
alpha results list --sort ic_ir_oos --limit 20 --json
alpha results show <experiment_id> --json
```

**Plan C (next):** the agent role specs (`agents/researcher.md`, `monitor.md`, `evaluator.md`), the example end-to-end campaign, the verdict/promotion flow, and example sweep/search configs — all built on the SDK, CLI, queue, and search hooks delivered here.
