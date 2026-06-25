# Alpha Research Platform — AS-BUILT Architecture

This document describes what is **actually in the code** as of the four merged milestones
(Plans A/B/C + Massive API). For design intent and rationale see
`docs/superpowers/specs/2026-06-24-alpha-platform-design.md`. For exhaustive function
signatures, artifact schema, metric key names, and concurrency rules see
`docs/superpowers/specs/2026-06-24-alpha-interfaces.md`. Open items and deviations are in
`docs/BACKLOG.md`.

---

## Module Map

### `alpha/data/`

Responsible for all raw data: fetching, caching, session-aware forward returns, liquidity
filtering, and calendar logic.

| File | Responsibility |
|---|---|
| `client.py` | `MassiveAPIClient` — async httpx wrapper around the Polygon.io-compatible Massive API |
| `cache.py` | `DataCache` — DuckDB write-once bar store; tables `bars(symbol,ts,…)` and `cached_dates(symbol,day)` |
| `forward_returns.py` | `ForwardReturnStore` — precomputes and retrieves session-aware forward return panels at multiple horizons |
| `feed.py` | `DataFeed` — unified read interface combining client + cache + forward-return store; `from_paths` classmethod for worker child-process construction |
| `calendar.py` | `TradingCalendar` — session boundary detection (ET wall-clock, 09:30–16:00); `session_id` per-bar labels |
| `universe.py` | `load_universe_file`, `LiquidityFilter` — parse universe text files, filter by min ADV |

### `alpha/factors/`

Composable factor operator library and expression-driven strategy.

| File | Responsibility |
|---|---|
| `ops.py` | All factor operators: cross-sectional (`rank`, `zscore`, `scale`, `demean`, `winsorize`, `neutralize`) and session-aware time-series (`delay`, `ts_delta`, `ts_mean`, `ts_std`, `ts_zscore`, `ts_rank`, `ts_min`, `ts_max`, `decay_linear`, `ts_corr`) plus price/volume helpers (`returns`, `vwap`, `dollar_volume`) |
| `strategy.py` | `FactorStrategy` — safe-AST expression evaluator; wraps `ops.py` into a `generate_signals(bars) -> pd.DataFrame` call driven by a `params.expr` string |

### `alpha/engine/`

Vectorized backtest engine with independent correctness oracle.

| File | Responsibility |
|---|---|
| `backtest.py` | `BacktestEngine.run` — fully vectorized matrix backtest (signals → weights → one-bar-lag returns → NAV); `reference_run` — independent bar-by-bar Python loop used as a golden oracle in `tests/correctness/test_engine_equivalence.py`; `BacktestResult`, `TradeRecord` dataclasses |
| `costs.py` | `turnover_cost` — transaction cost from turnover × (commission_bps + slippage_bps) / 1e4 |

### `alpha/strategy/`

BaseStrategy interface and built-in concrete strategies.

| File | Responsibility |
|---|---|
| `base.py` | `BaseStrategy` ABC: `generate_signals(bars) -> pd.DataFrame` |
| `momentum.py` | `MomentumStrategy` |
| `mean_reversion.py` | `MeanReversionStrategy` |
| `stat_arb.py` | `StatArbStrategy` |
| `ml_strategy.py` | `MLStrategy` — walk-forward ML harness |
| `__init__.py` | `REGISTRY` dict mapping class name strings to strategy classes |

### `alpha/signal/`

Signal quality evaluation: IC, IC decay, quantile returns, signal correlation.

| File | Responsibility |
|---|---|
| `ic.py` | `compute_cs_ic` (cross-sectional Spearman per bar), `compute_ts_ic` (per-symbol over time), `compute_ic` (auto-selects by universe size ≥ 20 symbols), `compute_ic_stats` → `ICStats` (mean, std, IR, t-stat, pct_positive) |
| `ic_decay.py` | `compute_ic_decay` — IC at multiple horizons to detect signal persistence |
| `quantile.py` | `compute_quantile_returns` — mean forward return by quantile bin |
| `correlation.py` | Signal correlation utilities for deduplication |

### `alpha/eval/`

OOS evaluation, walk-forward, and multiple-testing correction.

| File | Responsibility |
|---|---|
| `split.py` | `split_is_oos` — split bars/signals/equity on `oos_split_date` |
| `walkforward.py` | `walk_forward` — rolling train/test window orchestration (no leakage) |
| `significance.py` | `deflated_sharpe` (Bailey & LdP 2014, Euler–Mascheroni approximation), `bonferroni_t_threshold` (two-sided, standard normal quantile) |

### `alpha/experiment/`

Config validation, end-to-end experiment lifecycle, artifact storage, parallel execution.

| File | Responsibility |
|---|---|
| `config.py` | `ExperimentConfig` (Pydantic v2): blocks `ExperimentBlock`, `StrategyBlock`, `EvalBlock`, `PortfolioBlock`, `CostsBlock`, `UniverseFilterBlock`; `from_yaml`; `resolved_universe` |
| `runner.py` | `ExperimentRunner.run` — end-to-end lifecycle: load bars → generate signals → IC (IS+OOS) → backtest (IS+OOS+full) → metrics → deflated Sharpe → IC decay scalars → write all artifacts; stamps `meta.json` running/completed/failed |
| `store.py` | `ResultStore` — creates/reads per-experiment dirs; `get_all` via DuckDB-over-glob; `init_experiment`, `get_meta`, `get_metrics`, `get_equity`, `get_ic_series`, `get_trades`, `write_verdict`, `promote`, `library` |
| `executor.py` | `Executor` ABC + `LocalExecutor` (ProcessPoolExecutor); picklability contract enforced |
| `queue.py` | `ExperimentQueue` — fan-out over Executor; module-level `_run_one` (picklable); `submit(configs, sweep_id)` → ids; `wait` |
| `sweep.py` | `ParameterSweep` — Cartesian product config generation with a shared `sweep_id` |
| `search.py` | `generate` — sample from a search space spec; `rank` — sort by OOS metric with deflated Sharpe filter |

### `alpha/service/`

Shared execution service: filesystem job queue and worker daemon.

| File | Responsibility |
|---|---|
| `jobqueue.py` | `JobQueue` — atomic `os.rename` claim; `enqueue`, `claim`, `complete`, `heartbeat`, `requeue_stale`; layout: `_queue/pending/` and `_queue/running/` |
| `worker.py` | `run_worker` — spawns N worker processes (`mp.get_context("spawn")`); `_worker_loop` — per-process drain loop; `_drain_once` — claim one job + heartbeat thread; daemon mode calls `requeue_stale` on idle cycles |

### `alpha/analytics/`

Portfolio performance metrics and tearsheet.

| File | Responsibility |
|---|---|
| `metrics.py` | `compute_metrics(equity_curve, trades)` → dict with `cagr`, `sharpe`, `sortino`, `max_drawdown`, `calmar`, `win_rate`, `avg_trade_bps`, `turnover` (no split suffix; runner applies `_is`/`_oos`/`_full`) |
| `tearsheet.py` | Summary tearsheet utilities |

### `alpha/dashboard/`

4-page Plotly Dash application.

| File / URL | Responsibility |
|---|---|
| `app.py` | `create_app`, `main(port=8050)` — Bootstrap-themed multi-page Dash app |
| `pages/browser.py` — `/` | Experiment browser: live running panel (queued/running), full results table sorted by IC/IR |
| `pages/signal.py` — `/signal/<id>` | IC time series, IC decay chart, IS-vs-OOS split view |
| `pages/drilldown.py` — `/drilldown/<id>` | Equity curve, detailed metrics, verdict (if written) |
| `pages/sweep.py` — `/sweep/<sweep_id>` | IS-vs-OOS IC scatter (overfitting diagnostic), deflated-Sharpe / n_trials banner |

### `alpha/api.py`

Agent SDK — stable JSON-friendly surface. All functions return plain Python scalars (no numpy
types, no pandas objects). Canonical identifier key is `"id"` everywhere.

| Function | Returns |
|---|---|
| `submit(config: dict \| Path)` | `{"id": str, "status": "queued"}` |
| `status(experiment_id: str)` | meta.json dict |
| `results(filter: dict \| None)` | `list[dict]` — meta + metrics joined; supports `min_<col>`, `max_<col>`, exact-match filters |
| `evaluate(experiment_id: str)` | `{"id", "ic_ir_oos", "ic_mean_oos", "ic_tstat_oos", "deflated_sharpe", "max_corr_to_library", "ic_decay", "ic_decay_sane", "n_trials"}` |
| `write_verdict(experiment_id, verdict: dict)` | None — writes `verdict.json` |
| `promote(experiment_id: str)` | None — copies artifacts to `results/promoted/<id>/` |
| `library()` | `list[dict]` — all promoted experiment meta dicts |

See interface contract §4.8 for the complete specification.

### `alpha/cli.py`

Click CLI group `cli`. All commands support `--json`. Commands:

```
alpha data fetch          Prefetch bars into data.duckdb (writer mode)
alpha data precompute-returns   Recompute forward returns for already-cached bars
alpha signal <config>     Fast IS+OOS IC stats (no backtest)
alpha run <config>...     Run one or more experiments (inline or ExperimentQueue)
alpha sweep <config>      Parameter sweep (one batch, shared sweep_id)
alpha search <config>     Generate → run → rank by OOS metric → survivors
alpha worker              Start worker daemon(s) (drain or perpetual)
alpha submit <config>     Non-blocking enqueue via api.submit
alpha status <id>         Show experiment status
alpha evaluate <id>       Decision-ready evaluation dict
alpha promote <id>        Promote to alpha library
alpha library             List all promoted alphas
alpha serve               Start Dash dashboard (default :8050)
alpha results list        All experiments sorted by a metric
alpha results show <id>   Meta + metrics for one experiment
```

### `scripts/run_campaign.py`

Executable reference for one alpha campaign round. Uses only `alpha.api` (no platform
internals). Demonstrates researcher → monitor → evaluator flow: `library` check → `submit`
batch → poll `status` → `evaluate` each → `write_verdict` + `promote`. Entry point: `main()`;
importable function: `run_round(candidates, universe, start_date, end_date, oos_split_date, n_trials)`.

### `agents/`

Subagent role specification documents (Markdown):

- `researcher.md` — proposes factor expressions, calls `submit`; guardrails: dedup against
  library, respect trial budget, whitelisted operators only
- `monitor.md` — polls `status`/`results`; flags stale jobs; never submits or evaluates
- `evaluator.md` — calls `evaluate`, applies promotion bar, writes contract-exact `verdict.json`,
  calls `promote`, emits `suggested_next`

---

## End-to-End Data Flow

```
Massive API (Polygon-compatible /v2/aggs)
    |
    | asyncio httpx; apiKey query param; pagination; 429 retry; key redaction
    v
MassiveAPIClient.get_bars() -> DataFrame[ts, open, high, low, close, volume]
    |
    v
DataCache.put()  ──────────────────────────────────────> data/data.duckdb
    |                                                     table: bars(symbol, ts, ...)
    |                                                     table: cached_dates(symbol, day)
    |
    v
ForwardReturnStore.precompute()  ──────────────────────> data/data.duckdb
    |                                                     table: forward_returns(symbol, ts, horizon, fwd_ret)
    |
    | Workers open data.duckdb READ-ONLY via DataFeed.from_paths()
    v
DataFeed.get_universe(symbols, start, end, min_adv_usd)
    |  -> dict[symbol, DataFrame]  (liquidity-filtered)
    |
    v
Strategy.generate_signals(bars)  ──> signal panel (ts x symbol)
    |  (FactorStrategy: safe-AST eval of factor ops.py expression)
    |
    +──> alpha signal path ──> compute_ic (CS or TS Spearman) ──> ICStats
    |                          compute_ic_decay                ──> {horizon: mean_ic}
    |                          compute_quantile_returns        ──> quantile spread
    |
    +──> full backtest path ──> BacktestEngine.run()
    |         |                 (vectorized; one-bar execution lag; session-aware returns)
    |         v
    |    BacktestResult(equity_curve, weights, turnover)
    |         |
    |         v
    |    split_is_oos / walk_forward  ──> IS / OOS / full equity slices
    |         |
    |         v
    |    compute_metrics() per split  ──> {cagr_is, sharpe_oos, …}
    |         |
    |         v
    |    deflated_sharpe + bonferroni_t_threshold  ──> significance
    |
    v
ExperimentRunner writes to results/<id>/
    meta.json        status, timestamps, seed, code_version, n_trials
    config.json      full ExperimentConfig snapshot
    metrics.json     all metric keys with _is / _oos / _full suffixes
                     + deflated_sharpe, ic_decay_h<H> scalars, n_trials
    equity.parquet   NAV time series (ts, nav)
    ic_series.parquet  per-bar IC values (ts, ic)
    trades.parquet   trade records (currently empty — see BACKLOG.md #3)
    verdict.json     (written by evaluator agent via api.write_verdict)
    |
    v
ResultStore (DuckDB-over-glob, no write locks)
    get_all()   ->  meta + metrics joined across all results/*/
    get_ic_series(), get_equity(), get_trades()
    promote()   ->  results/promoted/<id>/  (copy; library() reads this)
    |
    +──> alpha.api ──> agents / CLI --json
    +──> Dash dashboard (browser.py, signal.py, drilldown.py, sweep.py)
```

---

## Storage Model

### `data/data.duckdb` — bar cache and forward returns

Single DuckDB file shared by all processes. The fetch phase (CLI parent process) opens it in
**writer mode**; experiment workers open it **read-only** (`DuckDB.connect(read_only=True)`
allows unlimited concurrent readers). Tables:

- `bars(symbol, ts TIMESTAMPTZ, open, high, low, close, volume)` — PK (symbol, ts)
- `cached_dates(symbol, day DATE)` — PK (symbol, day); tracks which UTC calendar days have
  been ingested (see BACKLOG.md #1 for the known limitation: weekends/holidays are flagged as
  missing because they have no bars in `cached_dates`)
- `forward_returns(symbol, ts, horizon INT, fwd_ret DOUBLE)` — session-aware precomputed

### Per-experiment artifact directories `results/<id>/`

No shared writable results database. Each worker writes only to its own `results/<id>/`
directory. Artifacts are plain JSON + Parquet:

```
results/
  <id>/
    meta.json           id, name, status, timestamps, seed, code_version, n_trials
    config.json         ExperimentConfig snapshot
    metrics.json        all metric scalars
    equity.parquet      NAV curve
    ic_series.parquet   per-bar IC
    trades.parquet      trade records (empty today)
    verdict.json        evaluator verdict (optional)
  _queue/
    pending/<id>.json   waiting to be claimed
    running/<id>.json   currently executing (presence = claimed; mtime = heartbeat)
  promoted/
    <id>/               full copy of results/<id>/ for promoted alphas
```

`ResultStore.get_all()` queries these files via DuckDB `read_json_auto` over glob patterns.
The `promoted/` subdirectory is excluded from this query to avoid double-counting.

**Why no shared writable results DB:** concurrent workers writing to a single DuckDB file
would require serialization or locking. The artifact-directory model gives each worker an
isolated write target; readers (dashboard, agents) query the filesystem view at any time
without blocking writers.

---

## Execution and Concurrency Model

The interface contract (§7) defines the following invariants:

```
Executor ABC (alpha/experiment/executor.py)
    map(fn, items) -> list  (one slot per input; Exception objects for failures)
    |
    v
LocalExecutor (ProcessPoolExecutor, n_workers=max(cpu_count-1, 1))
    |
    v
ExperimentQueue._run_one (MODULE-LEVEL picklable function)
    Receives JSON-serializable payload dict (no live objects cross process boundary)
    Rebuilds DataFeed via DataFeed.from_paths(data_db_path)  <- read-only connection
    Runs ExperimentRunner.run(config, experiment_id, n_trials)
    Returns experiment_id on success; Exception captured by Executor on failure
```

The `alpha worker` daemon path (for async / agent-driven campaigns):

```
alpha worker --workers N
    |
    v
run_worker(results_dir, data_db_path, n_workers=N, drain=False)
    |
    v
N spawned child processes (mp.get_context("spawn"))
    each running _worker_loop:
        loop:
            JobQueue.claim()  <- atomic os.rename(pending/<id> → running/<id>)
            if claimed:
                heartbeat thread (touch running/<id> mtime every 60s)
                ExperimentRunner.run(config, experiment_id)
                JobQueue.complete(eid)  <- unlink running/<id>
            else (idle):
                JobQueue.requeue_stale(timeout_s=1800)  <- recover crashed jobs
                sleep(poll_interval)
```

Key concurrency properties:
- Workers read `data.duckdb` read-only; they never write to it
- Each worker writes only to `results/<its_eid>/`; no cross-worker directory conflict
- Claim is atomic: exactly one worker claims each job (POSIX `rename` semantics)
- A stale job (running marker older than 1800s with no heartbeat) is requeued by the next
  idle worker; only genuinely crashed workers trigger this (live workers touch the mtime)
- A deterministic failure (runner raises) stamps `meta.json` `status="failed"` and removes
  the running marker without requeuing (to avoid infinite retry loops)

---

## Signal-Research Workflow

The platform is IC-first: IC statistics are computed before any backtest, and the fast
`alpha signal` command returns them in seconds without touching the backtest engine.

**IC mode selection** (`alpha/signal/ic.py`):
- `auto` (default): `cross_sectional` when universe has ≥ 20 symbols; `time_series` otherwise
- Cross-sectional: Spearman rank IC across all symbols per bar → per-bar IC series
- Time-series: Spearman IC per symbol over time → per-symbol IC vector

**IC decay** (`alpha/signal/ic_decay.py`): IC computed at each horizon in `eval.horizons`
(default `[1, 5, 10, 20]`); stamped as `ic_decay_h<H>` scalar keys in `metrics.json`.

**Quantile spread** (`alpha/signal/quantile.py`): mean forward return by quantile bin; the
runner persists the `qspread_<split>` scalar (the per-quantile breakdown as
`quantile.parquet` is not yet written — see BACKLOG.md #4).

**`alpha signal` fast path**: generates signals, fetches forward returns, computes IC + stats,
returns `ic_mean`, `ic_ir`, `ic_tstat`, `ic_mode_used` — no backtest, no artifact write.

---

## Honest Evaluation

**IS/OOS split** (`alpha/eval/split.py`): `oos_split_date` divides the date range. IS period
is used for signal development; OOS period is never seen during signal construction. The
runner computes metrics independently for each split and attaches `_is` / `_oos` / `_full`
suffixes to every metric key.

**Walk-forward** (`alpha/eval/walkforward.py`): rolling train/test windows with strictly
non-overlapping test periods; each window's test result is independent of others. The
invariant test `tests/correctness/test_walkforward_no_leakage.py` verifies that no IS bar
appears in any OOS window.

**Deflated Sharpe** (`alpha/eval/significance.py`): Bailey & López de Prado (2014). The
expected maximum Sharpe under `n_trials` independent draws is computed via the
Euler–Mascheroni extreme-value approximation. The result is the probability that the
observed Sharpe exceeds the selection-corrected benchmark, in [0, 1]. A value > 0.5 is the
minimum bar; the evaluator agent requires `deflated_sharpe > 0` (strictly positive
probability).

**Bonferroni t-threshold** (`bonferroni_t_threshold(n_trials)`): two-sided correction at
α=0.05; grows strictly with `n_trials`. Used by the evaluator to set the OOS IC t-stat bar.

**Correctness test suite** (`tests/correctness/`): 10 invariant/property tests:

| Test file | Invariant guarded |
|---|---|
| `test_no_lookahead.py` | Signal never uses future price data |
| `test_session_boundary.py` | Overnight gaps excluded from returns |
| `test_engine_equivalence.py` | Vectorized engine == reference_run to 1e-9 |
| `test_walkforward_no_leakage.py` | Walk-forward OOS windows contain no IS bars |
| `test_reproducibility.py` | Same seed, same config → identical results |
| `test_queue_atomicity.py` | Concurrent claims: exactly one worker wins each job |
| `test_accounting.py` | NAV accounting identity (NAV[t] = NAV[t-1] × (1 + port_ret[t])) |
| `test_cost_monotonic.py` | Higher costs → lower or equal Sharpe |
| `test_deflated_monotonic.py` | More trials → lower or equal deflated Sharpe |
| `test_ic_ground_truth.py` | IC on a synthetic perfect-signal recovers known value |

---

## Massive API Integration

`alpha/data/client.py` — `MassiveAPIClient`:

- **Auth:** `apiKey` as a URL query parameter (Bearer header is rejected by the endpoint)
- **Bars endpoint:** `GET /v2/aggs/ticker/<symbol>/range/<mult>/<timespan>/<start>/<end>`
  under the host extracted from `MASSIVE_API_URL` (not the path; the path suffix is ignored)
- **Wire format:** Polygon.io JSON; `t` field is epoch milliseconds UTC → converted via
  `pd.to_datetime(df["t"], unit="ms", utc=True)`; `o/h/l/c/v` → standard OHLCV columns
- **Adjusted bars:** `adjusted=true` query parameter
- **Pagination:** follow `next_url` until absent; `apiKey` appended to each next-page URL
- **Retry:** up to 3 attempts for status codes `{429, 500, 502, 503, 504}` and transport
  errors; exponential backoff starting at 50ms; non-retryable 4xx raises immediately
- **Key redaction:** all exceptions and error strings have the `apiKey` value replaced with
  `***` via `_redact()` before being raised or stored (including in `meta.json`'s `error` field)
- **`.env` auto-load:** `alpha/cli.py` calls `_load_dotenv()` at module import time; does not
  override already-set environment variables; never logs loaded values

Supported frequency strings: `"1m"`, `"5m"`, `"15m"`, `"30m"`, `"1h"`, `"1d"`.

---

## Agent Layer

The agent layer sits entirely above `alpha.api` — agents never import platform internals.

```
Researcher(s)
    library()  <- check for near-duplicates (|corr| > 0.5)
    submit(config)  ->  {"id", "status": "queued"}
    |
    v
JobQueue._queue/pending/<id>.json
    |
    v  (claimed by worker daemon)
Worker daemon (alpha worker --workers N)
    writes results/<id>/  (all artifacts)
    |
    v
Monitor
    status(id)   per-id poll
    results()    bulk view
    flags stale; daemon reaper requeues
    |
    v
Evaluator
    evaluate(id)  ->  decision-ready dict (guaranteed keys — contract §4.8)
    apply PROMOTION BAR:
        deflated_sharpe > 0
        ic_mean_oos > 0
        ic_tstat_oos >= bonferroni_t_threshold(n_trials)
        ic_decay_sane == True
        max_corr_to_library < 0.5
    write_verdict(id, verdict)  ->  results/<id>/verdict.json
    promote(id)  ->  results/promoted/<id>/
    emit suggested_next  ->  feeds next Researcher round
```

`scripts/run_campaign.py` is the executable reference; it is pure `alpha.api` + stdlib. The
verdict schema is defined exactly in contract §5.3 and in `agents/evaluator.md`.

---

## Design vs As-Built

The AS-BUILT code matches the v2 design spec closely. Notable points:

- The design spec shows a `strategies/` top-level directory for user-defined strategies; the
  as-built code places them in `alpha/strategy/` as package submodules (the top-level
  `strategies/` directory does not exist in the repo).
- Walk-forward ML (`MLStrategy`) is implemented but lightly exercised in tests; it is not the
  primary research path.
- `trades.parquet` is written (empty) but trade derivation from position deltas is not yet
  implemented (`win_rate` / `avg_trade_bps` are always 0.0) — see BACKLOG.md #3.
- The dashboard quantile chart (contract §10) is not yet rendered — the runner persists only
  the `qspread_<split>` scalar, not a per-quantile breakdown artifact — see BACKLOG.md #4.
- The `DataCache.missing_ranges` method walks every calendar day in the requested range; this
  causes non-trading days (weekends, holidays) to be flagged as missing, blocking multi-week
  read paths — see BACKLOG.md #1 (CRITICAL).
- A distributed executor (Ray/Dask) is deferred; only `LocalExecutor` exists today.
- `MASSIVE_WS_URL` is documented in `.env` but no code consumes it (REST-only backtester).

See `docs/BACKLOG.md` for the full open-items list.
