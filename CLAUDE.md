# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

An **IC-first alpha research platform** for discovering and validating trading signals on 1-minute US-equity bars. The priority is finding *real, non-overfit* signal via honest out-of-sample evaluation and massive parallelism — execution-quality realism is deliberately deferred.

It is **agent-operated by design**: LLM agents the user spins up (Claude Code subagents) start, monitor, and evaluate research through a stable machine-readable contract (`alpha.api` SDK + `--json` on every CLI command + JSON/Parquet artifacts).

The authoritative design is `docs/superpowers/specs/2026-06-24-alpha-platform-design.md` (and the interface contract `…-alpha-interfaces.md`). Read it when a change touches architecture — the sections below cover only what isn't obvious from the code.

## Commands

The package is installed editable in `.venv`. Activate it first: `source .venv/bin/activate`.

```bash
pip install -e ".[dev]"          # install with dev extras (pytest, hypothesis, respx)

pytest                            # run the full suite (testpaths=tests, asyncio auto-mode)
pytest tests/correctness/ -x      # the must-pass invariant gate — run before every commit
pytest tests/signal/test_ic.py::test_name   # a single test
```

End-to-end research workflow (data must be fetched before any experiment — workers never fetch lazily):

```bash
alpha data fetch --universe-file universes/sp500_2024.txt --start 2023-01-01 --end 2024-12-31
alpha data precompute-returns --universe-file universes/... --start ... --end ...  # forward returns from cached bars

alpha signal experiments/x.yaml       # IS+OOS IC/quantile, NO backtest — seconds; the fast research loop
alpha run experiments/x.yaml          # one full experiment (blocking, own pool)
alpha run experiments/*.yaml          # multiple configs = ONE batch (correct n_trials)
alpha sweep experiments/x_sweep.yaml  # parallel grid/random sweep, OOS-ranked, deflated
alpha search experiments/x_search.yaml

# shared execution service (the path agents use)
alpha worker --workers N              # long-running daemon; the global concurrency cap
alpha submit experiments/x.yaml --json   # non-blocking enqueue
alpha status|evaluate|promote <id> --json
alpha library --json

alpha serve [--port 8050]             # Dash dashboard
alpha results list [--sort ir_oos] [--json]
```

Env vars: `ALPHA_DATA_DB` (default `data/data.duckdb`), `ALPHA_RESULTS_DIR` (default `results`), `MASSIVE_API_KEY`, `MASSIVE_API_URL`.

## Architecture: the load-bearing decisions

**Two storage stores, by design (`alpha/data/` vs `results/`).** Market data (`data/data.duckdb`) is *write-once / read-many*: populated only by an explicit `alpha data fetch` phase in the parent process; every experiment worker opens it **read-only** (DuckDB allows unlimited concurrent readers). Experiment results are **per-experiment artifact directories** (`results/<experiment_id>/{meta,config,metrics}.json + *.parquet`), NOT a shared DB — so N workers write with **zero cross-process contention**. Reads happen via DuckDB querying over the glob (`read_json_auto('results/*/meta.json')`, `read_parquet`), which holds no locks, so the dashboard reads live while workers write. The filesystem is the system of record; DuckDB is just the query engine. `ResultStore` (`alpha/experiment/store.py`) is a thin reader/indexer over this layout.

**The `Executor` seam (`alpha/experiment/executor.py`).** All fan-out goes through `Executor.map`. `LocalExecutor` wraps `ProcessPoolExecutor` today; the same `fn` runs unchanged on a future Ray/Dask executor because workers are self-contained (read data read-only, write only their own dir).

**Pickle discipline across process boundaries.** The worker entry `_run_one(payload)` is module-level and takes a JSON payload; the `DataFeed` is rebuilt *inside* the worker via `DataFeed.from_paths(...)`. Do not pass non-picklable objects (open DB handles, feeds, clients) into anything that crosses the executor.

**`n_trials` must equal the whole batch, or deflated-Sharpe lies.** `sweep`, `search`, and multi-config `run` submit *all* configs as ONE batch so `n_trials` = batch size. Multiple-testing correction (deflated Sharpe / Bonferroni in `alpha/eval/significance.py`) is the guardrail against sweeps manufacturing false alphas — splitting a sweep into per-config submits silently breaks it. `search` also ranks **only its own batch's ids** so pre-existing results don't pollute ranking.

**The job queue is lock-free via atomic rename (`alpha/service/`).** Agents `submit` jobs to `results/_queue/pending/`. Each worker claims a job with `os.rename(pending/<id> → running/<id>)` — POSIX rename is atomic, so exactly one worker wins, no lock. A reaper requeues stale `running/` markers. `alpha run` (direct, blocking) stays for one-offs; the queue+daemon is the agent path.

**Honest evaluation is the whole point (`alpha/eval/`, `alpha/signal/`).** Every metric is reported IS **and** OOS (`*_is`/`*_oos`). IC is cross-sectional Spearman across symbols (large universes) OR time-series per symbol (small universes), auto-selected by size. The signal-only fast path (`alpha signal`) computes IC/decay/quantile with no backtest — the core loop is *write factor expression → `alpha signal` → if OOS IC passes, `alpha run` to confirm*.

**Session-awareness is non-negotiable.** Forward returns are computed *within* trading sessions (`alpha/data/forward_returns.py`) — a forward return is NULL when `t+h` crosses into a later session, so the overnight gap can't poison IC. Likewise every time-series operator in `alpha/factors/ops.py` respects session boundaries (rolling windows never span the overnight gap). Anything you add that looks across bars must go through `TradingCalendar` session ids.

**Factor expressions are sandboxed.** `FactorStrategy` (`alpha/factors/strategy.py`) evaluates an expression like `ts_zscore(-returns(close,5),60)` through a safe AST walker — only whitelisted operator names/calls, never `eval`. This expression form is the workhorse strategy and the genome for the deferred genetic search.

**Massive API client is a placeholder.** In `alpha/data/client.py`, endpoint paths, auth header, and response schema are stubbed pending real Massive docs, isolated in `_parse_response`/endpoint constants for a one-line update. Don't assume the wire format is final.

**Reproducibility is enforced at the byte level.** `metrics.json` is written with `sort_keys=True`; `meta.json` stamps `seed`, `code_version` (git short hash), and `data_hash`. Same config + seed + data ⇒ byte-identical `metrics.json` — and there's a correctness test asserting it.

## The correctness suite is a first-class deliverable

`tests/correctness/` guards the bugs that *silently fabricate alphas* — a backtester that "runs" but leaks the future is worse than useless. These are property/invariant tests (several use Hypothesis): no-look-ahead (truncation invariance), execution-lag (shift-by-one), session-boundary safety, no-OOS-leakage in walk-forward, vectorized-engine == reference-loop equivalence, IC ground truth, accounting identities, cost monotonicity, deflated-Sharpe monotonicity, reproducibility, queue atomicity. When changing the engine, signal math, eval, or queue, the relevant invariant test must stay green — and a new invariant often belongs here rather than (or in addition to) a unit test.

## Known gaps (see `.superpowers/sdd/progress.md`)

- **Trade log is empty / `win_rate` & `avg_trade_bps` are always 0.0** — `BacktestEngine` hardcodes `trades=[]`; trades aren't derived from position deltas yet. IC/IR/Sharpe/CAGR/turnover are unaffected.
- **Quantile bar chart can't render on the dashboard** — the runner persists only the scalar `qspread_<split>`, not the per-quantile breakdown (no `quantile.parquet` artifact yet).
- A strategy test (`tests/strategy/test_strategies.py`) can be order-dependent; it passes in isolation.
