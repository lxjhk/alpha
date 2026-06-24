# Alpha Platform — Shared Interface Contract (v2)

**Purpose:** The single source of truth for cross-module interfaces. Every plan (A/B/C) and every task must use these exact names, signatures, field names, and metric keys. If a plan needs something not here, it is a contract change — update this file, don't invent a local variant.

Companion to `2026-06-24-alpha-platform-design.md`. All DataFrames use a UTC `DatetimeIndex`. Panels are `index=ts, columns=symbol`.

---

## 1. Module → Plan ownership

| Module | Plan | Responsibility |
|---|---|---|
| `alpha/data/` | A | client, calendar, cache, forward_returns, universe, feed |
| `alpha/factors/` | A | ops, strategy (FactorStrategy) |
| `alpha/engine/` | A | backtest (vectorized), costs |
| `alpha/strategy/` | A | base + built-ins |
| `alpha/signal/` | A | ic, ic_decay, quantile, correlation |
| `alpha/eval/` | A | split, walkforward, significance |
| `alpha/experiment/` | B | config, store (reader), runner, executor, queue, sweep, search |
| `alpha/service/` | B | jobqueue, worker daemon |
| `alpha/analytics/` | B | metrics, tearsheet |
| `alpha/dashboard/` | B | app + 4 pages |
| `alpha/api.py`, `alpha/cli.py` | B | agent SDK + CLI |
| `agents/`, example campaign | C | researcher/monitor/evaluator role specs, verdict/promotion flow |
| `tests/correctness/` | A owns engine/signal/data invariants; B owns queue/repro/api invariants | see §9 |

---

## 2. Artifact layout & schemas (system of record)

```
results/<experiment_id>/
├── meta.json
├── config.json
├── metrics.json
├── equity.parquet
├── positions.parquet      # optional
├── trades.parquet
├── ic_series.parquet
└── verdict.json           # written later by evaluator
results/_queue/pending/<experiment_id>.json
results/_queue/running/<experiment_id>.json
results/promoted/<experiment_id>/   # copy of a promoted experiment dir
```

**`meta.json`**
```json
{"id": str, "name": str,
 "status": "queued|pending|running|completed|failed",
 "created_at": ISO8601, "started_at": ISO8601|null, "completed_at": ISO8601|null,
 "sweep_id": str|null, "search_id": str|null,
 "seed": int, "code_version": str, "data_hash": str,
 "n_trials": int, "error": str|null}
```

**`config.json`** = `ExperimentConfig.model_dump(mode="json")` (see §6).

**`metrics.json`** = flat `{str: float}` using the metric keys in §2.1, plus `"ic_mode_used": "cross_sectional"|"time_series"`.

**`equity.parquet`**: columns `ts: timestamptz, nav: double`.
**`positions.parquet`**: columns `ts: timestamptz, symbol: varchar, weight: double` (long format).
**`trades.parquet`**: `symbol, entry_ts, exit_ts, side, qty, entry_px, exit_px, pnl, return_pct` (capped at `max_trades_logged`, default 10000).
**`ic_series.parquet`**: columns `ts: timestamptz, ic: double` (chosen-mode, full period).
**`verdict.json`**: see §5.3.

### 2.1 Metric key convention (exact strings)
Pattern `<metric>_<split>`, split ∈ `is | oos | full`. When `oos_split_date` is absent, only `_full` keys are written.

Signal metrics: `ic_mean_<split>`, `ic_std_<split>`, `ic_ir_<split>`, `ic_tstat_<split>`, `ic_pct_pos_<split>`, `ic_nobs_<split>`.
Portfolio metrics: `cagr_<split>`, `sharpe_<split>`, `sortino_<split>`, `max_drawdown_<split>`, `calmar_<split>`, `win_rate_<split>`, `avg_trade_bps_<split>`, `turnover_<split>`.
Quantile: `qspread_<split>` (mean top-minus-bottom forward return).
Significance (scalars, no split): `deflated_sharpe`, `n_trials`.

---

## 3. Plan A interfaces

### 3.1 data
```python
# client.py
class MassiveAPIClient:
    def __init__(self, api_key: str, base_url: str = "https://api.massiveapi.com/v1")
    async def get_bars(self, symbol: str, start: date, end: date, freq: str = "1m") -> pd.DataFrame
    async def get_bars_batch(self, symbols: list[str], start: date, end: date, freq: str = "1m") -> dict[str, pd.DataFrame]
# bars DataFrame: DatetimeIndex(UTC) named "timestamp"; cols [open,high,low,close,volume]

# calendar.py
class TradingCalendar:
    def session_id(self, index: pd.DatetimeIndex) -> pd.Series      # trading-date label per ts (US/Eastern)
    def is_session_open(self, index: pd.DatetimeIndex) -> pd.Series

# cache.py
class DataCache:
    def __init__(self, db_path: Path, read_only: bool = False)
    def get(self, symbol: str, start: date, end: date) -> pd.DataFrame | None
    def put(self, symbol: str, df: pd.DataFrame) -> None
    def missing_ranges(self, symbol: str, start: date, end: date) -> list[tuple[date, date]]

# forward_returns.py  — SESSION-AWARE
class ForwardReturnStore:
    def __init__(self, db_path: Path, read_only: bool = False)
    def precompute(self, symbol: str, bars: pd.DataFrame, calendar: TradingCalendar,
                   horizons: list[int] = [1,5,10,20,60]) -> None
    def get_panel(self, symbols: list[str], start: date, end: date, horizon: int) -> pd.DataFrame  # ts x symbol

# universe.py
class LiquidityFilter:
    def filter(self, symbols: list[str], bars: dict[str, pd.DataFrame],
               min_adv_usd: float = 10_000_000, lookback_days: int = 20) -> list[str]
def load_universe_file(path: Path) -> list[str]

# feed.py
class DataFeed:
    def __init__(self, client, cache, fwd_store, calendar, horizons=[1,5,10,20,60], read_only: bool = False)
    # PUBLIC attributes (consumers rely on these): self.cache, self.fwd_store, self.calendar
    def get(self, symbol: str, start: date, end: date) -> pd.DataFrame
    def get_universe(self, symbols: list[str], start: date, end: date, min_adv_usd: float = 10_000_000) -> dict[str, pd.DataFrame]
    def forward_returns(self, symbols: list[str], start: date, end: date, horizon: int) -> pd.DataFrame  # delegates to self.fwd_store.get_panel
    def ensure_present(self, symbols, start, end) -> None   # parent-side prefetch; raises in read_only if missing
@classmethod
def from_paths(data_db_path: Path, api_key: str = "", base_url: str = "", read_only: bool = True) -> "DataFeed":
    ...   # MODULE-LEVEL constructor (picklable use): builds client/cache/fwd_store/calendar from paths.
          # This is how workers build their own read-only feed inside a child process.
```

### 3.2 factors
```python
# ops.py — every fn: panel(s) in, panel out (index=ts, cols=symbol). ts ops are SESSION-AWARE
# (take session_id; rolling windows reset per session).
def rank(x); def zscore(x); def scale(x, target_gross=1.0); def demean(x)
def winsorize(x, p=0.01); def neutralize(x, groups: pd.Series)
def delay(x, w); def ts_delta(x, w); def ts_mean(x, w); def ts_std(x, w)
def ts_zscore(x, w); def ts_rank(x, w); def ts_min(x, w); def ts_max(x, w)
def decay_linear(x, w); def ts_corr(x, y, w)
def returns(close, w=1); def vwap(bars, session_id=None); def dollar_volume(bars)
# vwap is SESSION-ANCHORED: when session_id is provided, the cumulative price*vol / vol
#   resets each session (intraday VWAP), never carrying prior-day volume into today.
#   session_id=None = whole-frame cumulative (standalone use); evaluate_expr injects session_id.
# Convention: ts_std / ts_zscore use ddof=0 (population) — consistent across the op library.

# strategy.py
class FactorStrategy(BaseStrategy):   # params: {"expr": str}
    def generate_signals(self, bars: dict[str, pd.DataFrame]) -> pd.DataFrame
def evaluate_expr(expr: str, panels: dict[str, pd.DataFrame], session_id: pd.Series) -> pd.DataFrame  # safe AST eval
```

### 3.3 strategy
```python
# base.py
class BaseStrategy(ABC):
    def __init__(self, params: dict)
    @abstractmethod
    def generate_signals(self, bars: dict[str, pd.DataFrame]) -> pd.DataFrame   # ts x symbol in [-1,1]

# momentum.py / mean_reversion.py / stat_arb.py : MomentumStrategy, MeanReversionStrategy, StatArbStrategy
# ml_strategy.py
class MLStrategy(BaseStrategy, ABC):
    @abstractmethod
    def fit(self, train_bars: dict[str, pd.DataFrame]) -> None
    @abstractmethod
    def predict(self, bars: dict[str, pd.DataFrame]) -> pd.DataFrame

# __init__.py
REGISTRY: dict[str, type[BaseStrategy]]   # includes "FactorStrategy","MomentumStrategy","MeanReversionStrategy","StatArbStrategy"
```

### 3.4 engine
```python
# costs.py
def turnover_cost(weights: pd.DataFrame, commission_bps: float, slippage_bps: float) -> pd.Series

# backtest.py — FULLY VECTORIZED (no per-bar python loop)
@dataclass
class TradeRecord:
    symbol: str; entry_ts: pd.Timestamp; exit_ts: pd.Timestamp; side: str
    qty: float; entry_px: float; exit_px: float; pnl: float; return_pct: float
@dataclass
class BacktestResult:
    equity_curve: pd.Series          # ts -> nav
    weights: pd.DataFrame            # ts x symbol target weights
    turnover: pd.Series
    trades: list[TradeRecord]
class BacktestEngine:
    def __init__(self, position_sizing: str = "signal_proportional", max_positions: int = 50,
                 rebalance_freq: str = "on_signal", initial_capital: float = 1_000_000,
                 commission_bps: float = 0.0, slippage_bps: float = 0.0,
                 calendar: TradingCalendar | None = None, max_trades_logged: int = 10_000)
    def run(self, signals: pd.DataFrame, bars: dict[str, pd.DataFrame]) -> BacktestResult
def reference_run(signals, bars, **kwargs) -> BacktestResult   # slow obvious-correct loop, for equivalence test
```

### 3.5 signal
```python
# ic.py
@dataclass
class ICStats: mean_ic: float; std_ic: float; ir: float; t_stat: float; pct_positive: float; n_obs: int
def compute_cs_ic(signals: pd.DataFrame, fwd: pd.DataFrame, min_xs: int = 20) -> pd.Series
def compute_ts_ic(signals: pd.DataFrame, fwd: pd.DataFrame) -> pd.Series
def compute_ic(signals: pd.DataFrame, fwd: pd.DataFrame, mode: str = "auto", min_xs: int = 20) -> tuple[pd.Series, str]
def compute_ic_stats(ic_series: pd.Series) -> ICStats
BARS_PER_YEAR = 252 * 390

# ic_decay.py
def compute_ic_decay(signals, fwd_store, symbols, start, end, mode="auto", horizons=[1,5,10,20,60]) -> pd.Series  # index=horizon

# quantile.py
@dataclass
class QuantileResult: mean_returns: pd.Series; cumulative_returns: pd.DataFrame; spread: pd.Series
def compute_quantile_returns(signals, fwd, n_quantiles=5) -> QuantileResult

# correlation.py
def compute_signal_correlation(signal_map: dict[str, pd.DataFrame]) -> pd.DataFrame
```

### 3.6 eval
```python
# split.py
@dataclass
class Split: is_mask: pd.Series; oos_mask: pd.Series
def split_is_oos(index: pd.DatetimeIndex, oos_split_date: date | None) -> Split

# walkforward.py
def walk_forward(strategy_factory: Callable[[], MLStrategy], bars: dict[str, pd.DataFrame],
                 train_bars: int, test_bars: int, step: int) -> pd.DataFrame   # stitched OOS signals (ts x symbol)

# significance.py
def deflated_sharpe(sharpe: float, n_trials: int, n_obs: int, skew: float = 0.0, kurt: float = 3.0) -> float
def bonferroni_t_threshold(n_trials: int, alpha: float = 0.05) -> float
```

---

## 4. Plan B interfaces

### 4.1 config (Pydantic v2)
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

### 4.2 store (reader/indexer over artifacts — NO shared writable DB)
```python
class ResultStore:
    def __init__(self, results_dir: Path)
    def get_all(self) -> pd.DataFrame        # duckdb read_json_auto('results/*/meta.json') ⋈ metrics.json (no locks)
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
    def init_experiment(self, config: ExperimentConfig, experiment_id: str | None = None,
                        sweep_id: str | None = None, search_id: str | None = None) -> str  # writes meta.json status=pending
```

### 4.3 runner (writes only its own artifact dir)
```python
class ExperimentRunner:
    def __init__(self, feed: DataFeed, results_dir: Path)
    def run(self, config: ExperimentConfig, experiment_id: str | None = None, n_trials: int = 1) -> str
    # full lifecycle: meta running -> signals -> signal eval (IS/OOS) -> backtest or walk_forward
    # -> metrics (with deflated_sharpe using n_trials) -> write artifacts -> meta completed/failed
```

### 4.4 executor + queue
```python
# executor.py
class Executor(ABC):
    def map(self, fn: Callable, items: list) -> list   # results or Exception per item, order-preserving
class LocalExecutor(Executor):
    def __init__(self, n_workers: int | None = None)   # default cpu_count()-1; uses PROCESSES (ProcessPoolExecutor)

# PICKLABILITY RULE: anything handed to executor.map MUST be picklable. Therefore:
#  - the worker entry is a MODULE-LEVEL function `_run_one(payload)` (not a closure/lambda)
#  - it receives a JSON-serializable payload: {"config_json": str, "experiment_id": str,
#    "n_trials": int, "results_dir": str, "data_db_path": str}
#  - the worker builds its own read-only feed via DataFeed.from_paths(...) inside the child process,
#    re-validates the config from JSON, runs ExperimentRunner, returns the experiment_id.
#  Do NOT pass a live DataFeed or a lambda closing over one.

# queue.py
class ExperimentQueue:
    def __init__(self, store: ResultStore, executor: Executor, data_db_path: Path)
    def submit(self, configs: list[ExperimentConfig], sweep_id: str | None = None) -> list[str]
    def submit_files(self, paths: list[Path]) -> list[str]
    def wait(self) -> None
```

### 4.5 sweep + search
```python
# sweep.py
class ParameterSweep:
    def __init__(self, base_config: ExperimentConfig, sweep_config: dict, seed: int = 42)
    def generate_configs(self) -> list[ExperimentConfig]   # grid | seeded random; n_trials = len(result)
# search.py
def generate(space: dict, seed: int = 42) -> list[ExperimentConfig]
def rank(results: pd.DataFrame, by: str = "ic_ir_oos", min_t: float = 2.0, n_trials: int | None = None,
         signal_corr: pd.DataFrame | None = None, max_corr: float = 0.5) -> pd.DataFrame
```

### 4.6 service (shared execution; agents' path)
```python
# jobqueue.py
class JobQueue:
    def __init__(self, results_dir: Path)
    def enqueue(self, experiment_id: str, config: ExperimentConfig) -> None      # write pending/<id>.json
    def claim(self) -> tuple[str, ExperimentConfig] | None                        # atomic os.rename pending->running
    def complete(self, experiment_id: str) -> None                               # remove running/<id>.json
    def requeue_stale(self, timeout_s: float = 1800) -> int
# worker.py — uses PROCESSES (multiprocessing) so CPU-bound vectorized backtests scale past the GIL.
#   Each child process builds its own read-only DataFeed via DataFeed.from_paths(...).
def run_worker(results_dir: Path, data_db_path: Path, n_workers: int | None = None,
               poll_interval: float = 1.0, drain: bool = False) -> None
    # drain=False (default): run forever as a daemon, polling for new jobs.
    # drain=True: process all currently-claimable jobs, then exit when the queue is empty
    #             (used by `alpha run --workers N` and by the integration smoke test).
```

### 4.7 analytics
```python
# metrics.py
def compute_metrics(equity_curve: pd.Series, trades: list[TradeRecord] | None = None) -> dict  # keys per §2.1 (no split suffix; caller adds _is/_oos/_full)
# tearsheet.py
def build_tearsheet(equity_curve: pd.Series, metrics: dict, trades_df: pd.DataFrame | None = None) -> list  # dash components
```

### 4.8 api.py (agent SDK — thin, JSON-friendly returns)
```python
def submit(config: dict | Path) -> dict                 # {"id","status":"queued"}  (id == experiment_id)
def status(experiment_id: str) -> dict                  # meta.json (its identifier field is "id")
def results(filter: dict | None = None) -> list[dict]   # rows from ResultStore.get_all(); each row has key "id"
def evaluate(experiment_id: str) -> dict                # see required keys below
def write_verdict(experiment_id: str, verdict: dict) -> None
def promote(experiment_id: str) -> None
def library() -> list[dict]                             # each row has key "id"

# evaluate(id) MUST return at least these keys (decision-ready for the Evaluator agent):
#   {"id": str, "ic_ir_oos": float, "ic_mean_oos": float, "ic_tstat_oos": float,
#    "deflated_sharpe": float, "max_corr_to_library": float,
#    "ic_decay": {horizon:int -> mean_ic:float}, "ic_decay_sane": bool, "n_trials": int}
# ic_decay_sane = IC magnitude is non-increasing across horizons (no implausible mid-horizon spike).
# IDENTIFIER RULE: the experiment identifier key is "id" everywhere — meta.json, get_all() rows,
#   api.results()/library() rows, and verdict.metrics_snapshot. Never "experiment_id" as a dict key.
```

### 4.9 CLI (every cmd supports --json)
`alpha data fetch|precompute-returns`, `alpha signal`, `alpha run`, `alpha sweep`, `alpha search`,
`alpha worker`, `alpha submit`, `alpha status`, `alpha evaluate`, `alpha promote`, `alpha library`,
`alpha serve`, `alpha results list|show`. Env: `MASSIVE_API_KEY`, `MASSIVE_API_URL`, `ALPHA_DATA_DB`, `ALPHA_RESULTS_DIR`.

---

## 5. Plan C interfaces

### 5.1 Agent role specs (`agents/researcher.md`, `agents/monitor.md`, `agents/evaluator.md`)
Markdown prompt/role definitions the user instantiates as subagents. Each lists: goal, the exact `alpha` CLI / `alpha.api` calls it may use, inputs, and required outputs. They share the contract here — no bespoke interfaces.

### 5.2 Campaign
An example end-to-end campaign script/notebook: start `alpha worker`, dispatch researcher(s) → submit batch → poll status → evaluator judges → promote → next round. Demonstrates the loop on `experiments/example_*.yaml`.

### 5.3 Verdict schema (`results/<id>/verdict.json`)
```json
{"decision": "promote|iterate|reject", "score": float,
 "metrics_snapshot": {"ic_ir_oos": float, "ic_mean_oos": float, "deflated_sharpe": float, "max_corr_to_library": float},
 "rationale": str, "suggested_next": [str], "evaluated_by": str, "evaluated_at": ISO8601}
```

---

## 6. Reproducibility fields
`seed` (from config), `code_version` (git short hash captured at runtime; "unknown" if no git), `data_hash`
(`md5` of sorted universe + start/end + per-symbol row counts). Stamped into `meta.json` by the runner.

---

## 7. Concurrency rules (must hold)
- Parallel workers are **processes** (`ProcessPoolExecutor` / `multiprocessing`), so CPU-bound vectorized backtests scale past the GIL. Each child builds its own read-only feed via `DataFeed.from_paths(...)`.
- Everything crossing a process boundary is **picklable**: module-level worker fn `_run_one(payload)` + a JSON payload (`config_json`, `id`, `n_trials`, `results_dir`, `data_db_path`). No lambdas, no live `DataFeed` objects.
- Workers open `data.duckdb` and forward returns **read-only**. Only the fetch phase (parent) writes data.
- Workers write **only** their own `results/<id>/` dir. No process writes another experiment's dir.
- Job claiming is via **atomic `os.rename`** pending→running. Exactly one worker wins.
- The dashboard and `ResultStore` read via DuckDB-over-glob (`read_json_auto`, `read_parquet`) — never holding a write lock.

---

## 8. Test fixtures (shared, in `tests/conftest.py`)
`make_bars(symbol, n_bars=390, start="2024-01-02 09:30", seed)`, `sample_bars`, `sample_universe`
(dict of ≥25 symbols for cross-sectional IC tests — large enough that `min_xs=20` is satisfied),
`small_universe` (3 symbols, for TS-IC tests), `tmp_db_path`, `tmp_results_dir`, `calendar`.

## 9. Correctness suite (`tests/correctness/`) — exact tests
Plan A delivers: `test_no_lookahead.py` (truncation invariance of signals; engine shift-by-one), `test_session_boundary.py` (fwd return NULL at session end; ts ops don't cross gap), `test_engine_equivalence.py` (`BacktestEngine.run` == `reference_run` to 1e-9), `test_ic_ground_truth.py` (signal=fwd ⇒ IC≈1; =−fwd ⇒ −1; random ⇒ 0), `test_walkforward_no_leakage.py` (altering test-window data doesn't change train-fitted params), `test_cost_monotonic.py` (Hypothesis), `test_accounting.py` (nav identity, turnover≥0; Hypothesis).
Plan B delivers: `test_reproducibility.py` (same config+seed ⇒ identical metrics.json), `test_queue_atomicity.py` (concurrent claim → no double-claim), `test_deflated_monotonic.py` (deflated ≤ raw, non-increasing in n_trials).
