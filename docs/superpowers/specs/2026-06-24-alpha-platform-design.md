# Alpha Research Platform — Design Spec (v2)

**Date:** 2026-06-24 (v2 revision)
**Stack:** Python 3.11+, Plotly Dash, DuckDB (query-over-Parquet), Massive API
**Scope:** Signal research platform — IC-first alpha discovery on 1-minute US-equity bars, with a fast vectorized backtest for confirmation. Built for **massive parallelism** (one machine now, distributed-ready) and **honest out-of-sample evaluation** so the alphas it surfaces survive contact with reality. Execution quality is deferred; finding *real, non-overfit* signal is the goal.

> **v2 changes vs v1:** results moved from a single shared DuckDB file to per-experiment artifact directories (fixes parallel-write contention); forward returns are now session-aware; the engine is genuinely vectorized (positions × returns matrix); out-of-sample / walk-forward evaluation and multiple-testing correction are first-class; added a composable **factor library**, an **Executor** abstraction, cross-sectional **and** time-series IC, programmatic **search hooks**, and reproducibility metadata.
>
> **Agent-driven by design:** strategy research is started, monitored, and evaluated by **LLM agents the user spins up** (Claude Code subagents). The platform exposes a machine-readable contract — a non-blocking job queue, JSON status, and structured verdict artifacts — and a shared execution service so many agents can submit work in parallel without oversubscribing the machine. See §2.3 and §11.

---

## 1. Goals

Discover and validate trading signals on US equities at 1-minute resolution, fast and in parallel, without fooling ourselves. The platform must:

- Fetch and cache 1-min OHLCV bars for **large universes** (tens–hundreds of names) from Massive API, with a liquidity filter and session-aware handling
- Pre-compute **session-aware** forward returns at multiple horizons so IC is instant
- Evaluate a signal via **cross-sectional OR time-series IC** (auto-selected by universe size), IC decay, and quantile spread — *before* any backtest
- Run a **fully vectorized** backtest (positions × forward-returns matrix) for confirmed signals
- **Always report out-of-sample** metrics (IS/OOS split and walk-forward), and apply **multiple-testing correction** so sweeps don't manufacture false alphas
- Run many experiments **in parallel** behind a swappable `Executor` (multiprocessing now, Ray/Dask later) with **zero write contention**
- Let signals be written as short **factor expressions** from a composable operator library
- Expose **programmatic search hooks** (generate configs → run in parallel → rank by OOS metrics) as the substrate for the agent-driven alpha factory
- Be **agent-operable**: agents the user spins up can *start* (non-blocking submit to a shared queue), *monitor* (JSON status), and *evaluate* (read metrics, write structured verdicts, promote survivors) research — all through a stable machine-readable contract
- **Record every result once, present it two ways:** the per-experiment artifacts are the single source of truth, surfaced to **agents** (JSON/Parquet via `alpha.api` and `--json`) and to **the user** (the Dash UI) from the exact same data — no divergence between what an agent sees and what the human sees
- Provide a Dash dashboard: experiment browser (+ live-running panel), signal analytics, drill-down, and sweep/OOS analysis
- Be **reproducible**: every experiment records seed, code version, and a data hash
- Be **correctness-tested**: ship a first-class invariant/property test suite that guards the silent killers — look-ahead bias, session-boundary leakage, OOS leakage, accounting identities, and vectorized-vs-reference engine equivalence (§13)

---

## 2. Architecture Overview

```
alpha/
├── alpha/
│   ├── data/          # Massive client, DuckDB bar cache, session-aware fwd returns, liquidity filter, calendar
│   ├── factors/       # Composable operator library + FactorStrategy (expression-driven signals)
│   ├── engine/        # Vectorized portfolio simulator (positions × returns), cost model
│   ├── strategy/      # BaseStrategy + built-ins + walk-forward ML harness
│   ├── signal/        # CS & TS IC, IC decay, quantile returns, signal correlation
│   ├── eval/          # OOS split, walk-forward orchestration, multiple-testing (deflated Sharpe)
│   ├── experiment/    # Config, runner, artifact result store, Executor, sweep + search hooks
│   ├── service/       # Job queue + worker daemon (shared execution service for agents)
│   ├── api.py         # Thin agent SDK: submit / status / results / evaluate / promote (JSON in/out)
│   ├── analytics/     # Portfolio metrics + tear sheet
│   ├── dashboard/     # Plotly Dash multi-page app
│   └── cli.py         # CLI entry points (JSON-capable, non-blocking submit)
├── agents/            # Agent role specs / prompt templates: researcher, monitor, evaluator
├── strategies/        # User-defined Python strategy classes
├── experiments/       # YAML experiment / sweep / search configs
├── universes/         # Named universe files (e.g. sp500_2024.txt) for large-universe fetch
├── data/              # data.duckdb — cached bars + forward returns (write-once, read-many)
├── results/           # <experiment_id>/ artifact dirs; _queue/ job queue; promoted/ alpha registry
└── pyproject.toml
```

### 2.1 Storage model — why two very different stores

**Market data (`data/data.duckdb`)** is **write-once / read-many**. It is populated by an explicit `alpha data fetch` phase (single writer, in the parent process). During experiments, every worker opens it **read-only** — DuckDB allows unlimited concurrent readers, so this is safe and fast. Workers never trigger a fetch (no lazy writes); `run`/`sweep`/`search` pre-flight in the parent and fetch anything missing *before* fanning out.

**Experiment results** are **per-experiment artifact directories**, NOT a shared database:

```
results/<experiment_id>/
├── meta.json        # id, name, status, timestamps, sweep_id, seed, code_version, data_hash, n_trials
├── config.json      # the fully-resolved ExperimentConfig
├── metrics.json     # all scalar metrics — IS and OOS variants (ic_mean_is, ic_mean_oos, sharpe_oos, ...)
├── equity.parquet   # equity curve (ts, nav)
├── positions.parquet# optional: position weights panel (for attribution)
├── trades.parquet   # derived trade log (capped/sampled for high-turnover strategies)
└── ic_series.parquet# IC time series (for fast dashboard render)
```

This is the key to "parallelize as much as possible": **each experiment writes only its own directory, so there is zero cross-process write contention** — N workers scale linearly with no lock. It is also crash-safe (a dead worker leaves a partial dir, easily detected by missing `meta.json: status=completed`) and trivially inspectable.

Reads happen through DuckDB **querying over the artifact glob** — `read_json_auto('results/*/meta.json')` and `read_parquet('results/*/...')` hold **no locks**, so the dashboard can read live while workers write. The `ResultStore` is a thin reader/indexer over this layout; DuckDB is the query engine, the filesystem is the system of record.

### 2.2 Execution model — the `Executor` seam

All fan-out goes through an `Executor` interface so we can scale without touching experiment code:

```python
class Executor(ABC):
    def map(self, fn: Callable[[T], R], items: list[T]) -> list[R | Exception]: ...

class LocalExecutor(Executor):   # ProcessPoolExecutor, n_workers = cpu_count - 1 by default
    ...
# Future (Plan C+): RayExecutor / DaskExecutor — same interface, multi-machine.
```

Because workers write self-contained artifacts and read data read-only, the same `fn` (run one config) works identically on a local pool or a remote cluster.

### 2.3 Execution service & job queue (`alpha/service/`) — the shared parallel substrate for agents

Multiple agents will submit work concurrently. If each agent spun up its own process pool they would oversubscribe the cores and thrash. Instead there is **one shared execution service** with a **global concurrency budget**, fed by a filesystem job queue:

```
results/_queue/pending/<experiment_id>.json     # agents drop jobs here (alpha submit)
results/_queue/running/<experiment_id>.json     # a worker has claimed it
```

- **Submit (non-blocking):** `alpha submit cfg.yaml` (or `api.submit(config)`) writes the job to `pending/` and returns `{experiment_id, status:"queued"}` immediately. Agents never block on execution.
- **Worker daemon:** `alpha worker --workers N` runs a pool of N workers. Each worker **atomically claims** a job via `os.rename(pending/<id>.json, running/<id>.json)` — POSIX rename is atomic, so exactly one worker wins each job with no lock. It then runs the experiment (writing the artifact dir), and deletes the running marker on completion.
- **Global cap:** total parallelism = the daemon's `N`, independent of how many agents are submitting. This is the "parallelize as much as possible" knob — set `N` to the core budget once.
- **Crash recovery:** a reaper re-queues jobs whose `running/` marker is older than a timeout with no `meta.json: completed`.
- `alpha run` (direct, blocking, own LocalExecutor) remains for manual/one-off use; the queue+daemon is the path agents use.

---

## 3. Data Layer

### 3.1 MassiveAPIClient (`alpha/data/client.py`)
Async HTTP wrapper. Auth, rate limiting, pagination, retries (exponential backoff, max 3).
```python
class MassiveAPIClient:
    async def get_bars(self, symbol, start, end, freq="1m") -> pd.DataFrame
    async def get_bars_batch(self, symbols, start, end, freq="1m") -> dict[str, pd.DataFrame]
```
Returns a UTC `DatetimeIndex`, columns `[open, high, low, close, volume]`. **Endpoint paths, auth header, and response schema are placeholders pending Massive API docs** — isolated in `_parse_response` / endpoint constants for a one-line update.

**Data-quality requirements (verify against Massive docs during Task for the client):**
- **Split/dividend adjustment** — bars must be adjusted, or momentum/reversion signals will see fake jumps. If Massive returns raw bars, add an adjustment step. Flagged as a validation check, not assumed.
- **Point-in-time universe / survivorship** — for cross-sectional research, the universe should reflect what was tradeable *then*, not today's survivors. Named universe files in `universes/` should be dated; if Massive offers historical constituents, use them.

### 3.2 TradingCalendar (`alpha/data/calendar.py`)
US equity sessions (regular hours 09:30–16:00 ET; holidays). Provides `session_id(ts)` (the trading date) and `session_bounds`. Used everywhere a computation must not cross the overnight gap.

### 3.3 DataCache (`alpha/data/cache.py`)
DuckDB-backed bar store, written once during fetch. `bars(symbol, ts, open, high, low, close, volume)`, PK `(symbol, ts)`. `missing_ranges()` drives incremental fetch. Workers open it **read-only**.

### 3.4 ForwardReturnStore (`alpha/data/forward_returns.py`) — **session-aware**
Pre-computed forward returns, keyed `(symbol, ts, horizon_bars)`, horizons `[1,5,10,20,60]`.

**Critical fix:** forward returns are computed **within trading sessions** — a forward return is `NULL` when `t+h` falls in a later session than `t`. This prevents the overnight gap from poisoning IC at bars near the close (the v1 bug). Implementation groups by `session_id` and shifts within group:
```python
fwd[h] = bars.groupby(session_id)["close"].shift(-h) / bars["close"] - 1.0
```
`get_panel(symbols, start, end, horizon) -> DataFrame[ts × symbol]`.

### 3.5 LiquidityFilter (`alpha/data/universe.py`)
Restricts the universe to symbols with trailing dollar-ADV ≥ threshold (default $10M / 20d). Also loads **named universe files** from `universes/` for large-universe fetch.

### 3.6 DataFeed (`alpha/data/feed.py`)
Read interface over cache + forward returns + liquidity filter. In the **fetch phase** (parent) it may write; in **experiment workers** it is read-only and raises a clear error if data is missing (telling the user to run `alpha data fetch`).

---

## 4. Factor Library (`alpha/factors/`) — *new in v2*

Composable operators over a panel DataFrame (`index=ts`, `columns=symbol`). This is what makes new alphas one line, and is the building block a future automated search composes.

### 4.1 Operators (`alpha/factors/ops.py`)
All operators are pure functions, panel-in / panel-out, and **respect session boundaries** for time-series ops (rolling windows don't cross the overnight gap):

- **Cross-sectional** (across symbols, per bar): `rank`, `zscore`, `scale` (to unit gross), `demean`, `winsorize(x, p)`, `neutralize(x, groups)` (e.g. sector-neutral)
- **Time-series** (per symbol, within session): `delay(x, w)`, `ts_delta(x, w)`, `ts_mean`, `ts_std`, `ts_zscore`, `ts_rank`, `ts_min`, `ts_max`, `decay_linear(x, w)`, `ts_corr(x, y, w)`
- **Price/volume helpers**: `returns(close, w)`, `vwap`, `dollar_volume`

### 4.2 FactorStrategy (`alpha/factors/strategy.py`)
A `BaseStrategy` whose signal is a **factor expression** evaluated in a restricted namespace of the operators above plus the bar fields (`open/high/low/close/volume`). Example config:
```yaml
strategy:
  class: FactorStrategy
  params:
    expr: "ts_zscore(-returns(close, 5), 60)"   # 5-bar reversal, z-scored over 60 bars
```
Expressions are parsed with a safe AST walker (only whitelisted names/calls — no arbitrary eval). The result is clipped to `[-1, 1]`. This expression form is also the genome for the deferred genetic-search factory (Plan C).

---

## 5. Strategy Framework (`alpha/strategy/`)

### 5.1 BaseStrategy
```python
class BaseStrategy(ABC):
    def __init__(self, params: dict): ...
    @abstractmethod
    def generate_signals(self, bars: dict[str, pd.DataFrame]) -> pd.DataFrame:
        # DataFrame[ts × symbol], values in [-1, 1]; 0 = flat
```

### 5.2 Built-ins
| Class | Description |
|---|---|
| `FactorStrategy` | Expression-driven (the workhorse — see §4.2) |
| `MomentumStrategy` | Cross-sectional momentum; long top, short bottom |
| `MeanReversionStrategy` | Z-score vs rolling mean; fade extremes (session-aware) |
| `StatArbStrategy` | Cointegrated pairs; trade spread z-score. **Pairs selected only on the training window; never re-uses test data** (avoids selection look-ahead) |
| `MLStrategy` (ABC) | `fit(train_bars)` + `predict(bars)`; evaluated via the walk-forward harness (§6.2), never in-sample |

### 5.3 Signal contract
Values in `[-1, 1]`; sign = direction, magnitude = conviction. Magnitude **is** used for sizing (see §6 engine). Signals are formed at bar close; positions take effect at the next bar (§6).

---

## 6. Backtest Engine (`alpha/engine/`) — *fully vectorized in v2*

### 6.1 Vectorized simulator (`alpha/engine/backtest.py`)
No Python per-bar loop. The whole simulation is matrix algebra over aligned panels:

1. **Signals → target weights** `W[t, symbol]` per `position_sizing`:
   - `equal_weight`: `W = sign(signal) / n_active` (gross ≈ 1)
   - `signal_proportional`: `W = signal / Σ|signal|` (conviction-weighted, gross ≈ 1)
   - `max_positions` applied by keeping the top-|signal| names per bar.
2. **Rebalance cadence** (`rebalance_freq`): weights held constant between rebalance points via forward-fill (`daily` = once per session at the close bar; `on_signal` = every bar).
3. **Lag for execution** (no look-ahead): realized portfolio return uses `W.shift(1)` against the next-bar asset return — a position decided at `t` earns from `t→t+1`.
4. **PnL & costs**: `port_ret[t] = (W.shift(1) * asset_ret[t]).sum(axis=1) − turnover[t] * (commission_bps + slippage_bps)/1e4`, where `turnover[t] = |W[t] − W[t−1]|.sum()`. Asset returns are session-aware (no overnight jump injected into intraday strategies).
5. **Equity** `= initial_capital * (1 + port_ret).cumprod()`.

This is ~100–1000× faster than v1's loop, which matters directly for running many parallel experiments.

### 6.2 Walk-forward & OOS harness (`alpha/eval/`)
The runner evaluates honestly, two modes:
- **IS/OOS split** (`oos_split_date`): compute every metric separately on in-sample `[start, split)` and out-of-sample `[split, end]`. Both are stored (`*_is`, `*_oos`). The overfitting diagnostic compares them.
- **Walk-forward** (required for `MLStrategy`, optional for others via a `walk_forward` config): rolling `train_bars`/`test_bars`/`step` windows; for each window fit on train, predict on test; **metrics are computed only on the stitched-together OOS predictions.** This is the only honest way to evaluate a fitted model.

### 6.3 Cost model (`alpha/engine/costs.py`)
Default zero (signal-research mode). `commission_bps` + `slippage_bps` applied to turnover. A one-flag **cost-sensitivity sweep** checks whether an alpha survives realistic costs.

### 6.4 Trade log
Derived from position deltas. For high-turnover 1-min strategies a full per-fill log is enormous, so `trades.parquet` is **capped/sampled** (configurable `max_trades_logged`, default 10k) while aggregate turnover and trade stats are always exact.

---

## 7. Signal Analytics (`alpha/signal/`) — CS **and** TS IC

The primary research tool; reads pre-computed forward returns, runs in milliseconds.

### 7.1 IC (`alpha/signal/ic.py`)
- `compute_cs_ic(signals, fwd)` — **cross-sectional** Spearman rank IC across symbols per bar (needs ≥ `min_xs` symbols, default 20).
- `compute_ts_ic(signals, fwd)` — **time-series** rank IC per symbol over time, pooled/averaged across the (small) universe.
- `compute_ic(...)` auto-selects by universe size, overridable via `ic_mode: auto | cross_sectional | time_series`.
- `ICStats`: `mean_ic, std_ic, ir (= mean/std·√bars_per_yr), t_stat, pct_positive, n_obs`, reported for **both IS and OOS**.

### 7.2 IC decay (`alpha/signal/ic_decay.py`)
Mean IC at horizons `[1,5,10,20,60]` → signal half-life and holding-period guidance.

### 7.3 Quantile returns (`alpha/signal/quantile.py`)
Rank into N quantiles per bar; mean forward return per quantile; cumulative top-minus-bottom spread (the long-short alpha). IS and OOS.

### 7.4 Signal correlation (`alpha/signal/correlation.py`)
Pairwise rank-correlation matrix across experiments' signals — detect redundancy, build a diverse library (target pairwise |ρ| < 0.5), feed the search's dedup step.

### 7.5 Significance / multiple testing (`alpha/eval/significance.py`)
- `deflated_sharpe(sharpe, n_trials, skew, kurt, n_obs)` — Bailey & López de Prado Deflated Sharpe Ratio.
- `bonferroni_t_threshold(n_trials)` and a "haircut" IR.
- `n_trials` is tracked per sweep/search and stamped into `meta.json`. The dashboard surfaces **deflated** alongside raw, and flags `oos << is` divergence. This is the guardrail against sweeps manufacturing false positives.

### 7.6 Signal-only fast path
`alpha signal cfg.yaml` runs IC/decay/quantile (IS+OOS) with **no backtest** — seconds. The core research loop: write expression → `alpha signal` → if OOS IC passes, `alpha run` to confirm.

---

## 8. Experiment System (`alpha/experiment/`)

### 8.1 ExperimentConfig (`config.py`) — Pydantic v2
```yaml
experiment:
  name: str
  universe: [str] | universe_file: str   # inline list OR named file in universes/
  start_date: YYYY-MM-DD
  end_date: YYYY-MM-DD
  benchmark: SPY
  oos_split_date: YYYY-MM-DD              # optional; enables IS/OOS reporting
  seed: 42                                 # reproducibility

strategy:
  class: FactorStrategy
  params: { expr: "ts_zscore(-returns(close,5),60)" }

eval:
  ic_mode: auto                            # auto | cross_sectional | time_series
  horizons: [1, 5, 10, 20]
  walk_forward:                            # optional; required for MLStrategy
    train_bars: 7800
    test_bars: 1950
    step: 1950

universe_filter: { min_adv_usd: 10_000_000 }
portfolio: { initial_capital: 1_000_000, position_sizing: signal_proportional, max_positions: 50, rebalance_freq: on_signal }
costs: { commission_bps: 0.0, slippage_bps: 0.0 }
```

### 8.2 ExperimentRunner (`runner.py`)
One experiment, end to end, **writing only its own artifact dir**: resolve config → load data (read-only) → build signals → signal eval (IS+OOS) → vectorized backtest (or walk-forward) → metrics → write `meta/config/metrics/equity/trades/ic_series`. Stamps `seed`, `code_version` (git short hash), `data_hash` (hash of universe+range+row counts).

### 8.3 ResultStore (`store.py`) — reader/indexer over artifacts
No shared writable DB. `get_all()` = `duckdb.read_json_auto('results/*/meta.json')` joined with `metrics.json` (no locks). Helpers: `get_metrics/equity/trades/ic_series(id)` read that experiment's Parquet. `list_running()` = meta with `status=running` (powers the live panel).

### 8.4 Executor + Queue (`executor.py`, `queue.py`)
`LocalExecutor` (ProcessPoolExecutor) behind the `Executor` interface (§2.2). `ExperimentQueue.submit(configs)` creates each artifact dir (parent writes initial `meta.json: pending`), pre-flights data, then `executor.map(run_one, configs)`. Workers update their own `meta.json` `running → completed/failed`. **No shared write path.**

### 8.5 Sweep + Search hooks (`sweep.py`, `search.py`)
- `ParameterSweep.generate_configs()` — grid or **seeded** random over param paths; stamps a shared `sweep_id` and `n_trials`.
- `search.py` (the substrate, not the full factory):
  - `generate(space) -> list[Config]` (grid / random / hook for Bayesian later)
  - `rank(results, by="ir_oos", min_t=2.0, n_trials=N)` — ranks by **OOS** metric, applies deflated-Sharpe / Bonferroni haircut, drops `oos<<is` overfits, and de-duplicates by signal correlation.
  - **Deferred to Plan C:** the closed-loop factory (propose factor expressions → evaluate → mutate survivors via GP over the §4 operators). The hooks here are designed so that loop is "generate → executor.map → rank → mutate" with no rework.

---

## 9. Analytics (`alpha/analytics/`)
`metrics.py`: CAGR, Sharpe, Sortino, MaxDD, Calmar, win rate, avg trade bps, turnover — each computed for IS and OOS. `tearsheet.py`: Dash fragment (metrics table, equity, underwater, rolling Sharpe, monthly heatmap).

---

## 10. Dashboard (`alpha/dashboard/`)
Dash multi-page; `alpha serve` → `localhost:8050`. Reads artifacts via DuckDB-over-glob (contention-free while experiments run).

- **Page 1 — Browser (`/`)**: sortable/filterable table (IC/IR columns first, then OOS metrics, then PnL); multi-select → overlay equity curves; **Running panel** at top (live `status=running` list with elapsed time, auto-refresh `dcc.Interval`); row → drill-down.
- **Page 2 — Signal Analytics (`/signal/<id>`)**: IC time series (mean±σ), IC decay, quantile bars, cumulative top−bottom spread, IC stats table (**IS vs OOS side by side**), correlation-vs-others panel.
- **Page 3 — Drill-Down (`/experiment/<id>`)**: equity vs benchmark, underwater, rolling Sharpe, trade log, signal overlay, full tear sheet (IS/OOS).
- **Page 4 — Sweep/OOS (`/sweep/<sweep_id>`)**: param heatmap (metric selectable), 1-D sensitivity, best-N ranked by **OOS IR**, and the key **overfitting diagnostic — IS vs OOS IC scatter** with the deflated-Sharpe / `n_trials` warning banner.
- **Agent activity** is visible too: the Running panel shows queued/running jobs (from `_queue/`), and promoted alphas (from `results/promoted/`) get a badge; verdicts (§11.4) render on the drill-down page.

---

## 11. Agentic Research Layer (`alpha/agents/`, `alpha/api.py`)

Strategy research is **started, monitored, and evaluated by LLM agents the user spins up** (Claude Code subagents). The platform is the agents' tool-belt; the agents supply the intelligence (hypotheses, judgement, what to try next). Everything an agent needs is machine-readable: agents drive the `alpha` CLI (every command supports `--json`) or import the thin SDK `alpha.api`, and they read/write the JSON artifacts directly.

### 11.1 Agent SDK (`alpha/api.py`)
A stable, typed surface so agents never touch internals:
```python
def submit(config: dict | Path) -> dict            # enqueue → {experiment_id, status:"queued"}
def status(experiment_id: str) -> dict             # {status, progress, started_at, ...} from meta.json
def results(filter: dict | None = None) -> list[dict]   # query metrics across experiments (DuckDB-over-glob)
def evaluate(experiment_id: str) -> dict           # decision-ready summary: OOS IC/IR, deflated Sharpe, corr-to-library
def write_verdict(experiment_id: str, verdict: dict) -> None   # persist an evaluator's structured decision
def promote(experiment_id: str) -> None            # copy into results/promoted/ — the alpha registry
def library() -> list[dict]                        # current promoted alphas + their signal-correlation matrix
```
The CLI commands (§12) are thin wrappers over this, so shell-driven and Python-driven agents share one contract.

### 11.2 Agent roles (`agents/*.md` — prompt/role specs the user instantiates)
The user spins these up as subagents; each is scoped to the SDK/CLI + reading artifacts. They run in parallel and many at once (the shared queue caps execution, §2.3).

- **Researcher** — given a research goal (e.g. "intraday reversal alphas in liquid tech names"), proposes candidate **factor expressions** (§4) / configs, and `submit`s a batch. Uses `library()` to avoid re-proposing signals already found (correlation dedup).
- **Monitor** — polls `status` / the queue, reports progress, surfaces failures and stragglers, requeues on crash. Lightweight; can also just be the dashboard for a human.
- **Evaluator (judge)** — when experiments complete, calls `evaluate`, applies the promotion bar (e.g. OOS IR significant after deflating for `n_trials`, IC decay sane, |corr| < 0.5 vs library), writes a structured **verdict** (§11.4), `promote`s survivors, and proposes the **next round** of hypotheses — closing the loop back to the Researcher.

These three form the agent-driven alpha factory: **Researcher → (shared queue, parallel execution) → Evaluator → next round.** It is the §8.5 search substrate with agents as the "generate" and "rank/mutate" intelligence instead of a hardcoded genetic loop.

### 11.3 Orchestration
The user starts a long-running **worker daemon** (`alpha worker --workers N`) once, then spins up agents. A research campaign is typically: one Evaluator/orchestrator agent that dispatches several Researcher subagents in parallel, waits on completions (polling `status` or the queue), judges, and iterates. This matches Claude Code's subagent model and can be driven on a schedule (cron / scheduled agents) for unattended runs. Agents must respect the campaign's **trial budget** (`n_trials`) so deflated-Sharpe correction stays honest.

### 11.4 Verdict schema (`results/<id>/verdict.json`)
The evaluator's structured, auditable decision:
```json
{
  "decision": "promote | iterate | reject",
  "score": 0.0,
  "metrics_snapshot": { "ir_oos": 0.0, "ic_mean_oos": 0.0, "deflated_sharpe": 0.0, "max_corr_to_library": 0.0 },
  "rationale": "one-paragraph why",
  "suggested_next": ["factor expression or param tweak to try next", "..."],
  "evaluated_by": "agent-id", "evaluated_at": "ISO-8601"
}
```
Verdicts are first-class artifacts: queryable, shown on the dashboard, and the audit trail for why an alpha entered the library.

---

## 12. CLI (`alpha/cli.py`)
Every command supports `--json` for agent consumption.
```
alpha data fetch --universe-file universes/sp500_2024.txt --start 2023-01-01 --end 2024-12-31
alpha data precompute-returns --universe-file universes/sp500_2024.txt --start ... --end ...

alpha signal experiments/x.yaml            # IS+OOS IC/quantile, no backtest (seconds)
alpha run experiments/x.yaml               # single full experiment (blocking, own pool)
alpha run experiments/*.yaml --workers N   # concurrent (LocalExecutor)
alpha sweep experiments/x_sweep.yaml       # parallel sweep, OOS-ranked, deflated
alpha search experiments/x_search.yaml     # programmatic search hooks (generate→run→rank)

# --- shared execution service (the path agents use) ---
alpha worker --workers N                   # start the worker daemon (global concurrency cap)
alpha submit experiments/x.yaml --json     # non-blocking enqueue → {experiment_id, status}
alpha status <experiment_id> --json        # job/experiment status
alpha evaluate <experiment_id> --json      # decision-ready summary for an evaluator agent
alpha promote <experiment_id>              # copy into results/promoted/ (alpha registry)
alpha library --json                       # promoted alphas + signal-correlation matrix

alpha serve [--port 8050]
alpha results list [--sort ir_oos] [--limit 20] [--json]
alpha results show <experiment_id> [--json]
```
Env: `MASSIVE_API_KEY`, `MASSIVE_API_URL`, `ALPHA_DATA_DB`, `ALPHA_RESULTS_DIR`.

---

## 13. Testing & Correctness

TDD throughout (test-first per task), **plus** a dedicated invariant/property suite (`tests/correctness/`) that guards the bugs which silently fabricate alphas. These are first-class deliverables, not optional extras. A backtester that's merely "running" but subtly leaks the future is worse than useless — it's confidently wrong.

**The invariant suite (`tests/correctness/`):**

| Invariant | Test |
|---|---|
| **No look-ahead in signals** | Truncation invariance: signal at `t` computed on `bars[:t+1]` equals signal at `t` computed on `bars[:t+k]` for any `k>0`. A strategy that "sees" the future fails this. |
| **Execution lag enforced** | The engine's realized return at `t` depends only on weights decided at `t-1` (shift-by-one). Injecting a spike into `close[t]` must not change PnL attributed at `t`. |
| **Session-boundary safety** | Forward return at the last bar of a session is `NULL` (never reaches into the next day); rolling/`ts_*` operators don't span the overnight gap. |
| **No OOS leakage** | In walk-forward, altering test-window data must not change the model fitted on the train window; metrics use only stitched OOS predictions. |
| **Vectorized == reference** | The fast matrix engine matches a slow, obviously-correct reference loop on small inputs (golden equivalence), to ~1e-9. |
| **IC ground truth** | `signal == fwd_return` ⇒ IC≈+1; `signal == −fwd_return` ⇒ IC≈−1; random ⇒ IC≈0. |
| **Accounting identities** | `nav == cash + Σ(position·price)` every bar; Σ trade PnL ties to equity change; turnover ≥ 0. |
| **Cost monotonicity** | Raising `commission_bps`/`slippage_bps` never increases net return. |
| **Multiple-testing monotonicity** | Deflated Sharpe ≤ raw Sharpe and is non-increasing in `n_trials`. |
| **Reproducibility** | Same config + data + seed ⇒ byte-identical `metrics.json`. |
| **Queue atomicity** | Concurrent workers never both claim the same job (rename-claim race test). |

Property-based tests (Hypothesis) are used where a law should hold over many inputs (cost monotonicity, accounting identities, truncation invariance). `pytest tests/ -x` must be green before every commit; `tests/correctness/` runs in CI as a separate, must-pass gate.

---

## 14. Reproducibility
Every experiment's `meta.json` records `seed`, `code_version` (git short hash captured at run time), and `data_hash` (hash of universe + date range + row counts of bars used). Sweeps/searches are seeded. Re-running a config reproduces results bit-for-bit given the same data snapshot.

---

## 15. Dependencies
`pandas`, `numpy`, `polars` (fast large loads), `pyarrow` (Parquet artifacts), `duckdb` (query-over-Parquet/JSON), `plotly`+`dash`+`dash-bootstrap-components`, `pydantic` v2, `httpx`, `click`, `scikit-learn` (ML/walk-forward), `statsmodels` (cointegration), `scipy` (Spearman, deflated-Sharpe moments), `rich`, `pyyaml`; dev: `pytest`, `pytest-asyncio`, `respx`, `hypothesis` (property-based correctness tests).

---

## 16. Out of scope (v1/v2) / future
- **Closed-loop autonomy:** the agent factory (§11) runs human-supervised first. Fully unattended, scheduled, multi-day campaigns are a follow-on once the promotion bar is trusted.
- **Distributed executor** (Ray/Dask) behind the existing `Executor` seam — the agent contract and artifact model already support it.
- Live/paper trading, realistic execution microstructure, L2/tick simulation, portfolio optimization, complex risk controls, alt-data. All deferred.
```
