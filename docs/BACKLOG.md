# Alpha Platform — Status & Backlog

_Last updated: 2026-06-25_

## ✅ Done (merged to `main`, 358 tests green, live-verified)

| Milestone | Merge |
|---|---|
| Plan A — Foundation (data, factors, vectorized engine, strategies, signal CS/TS IC, eval/OOS) | `a2d0b82` |
| Plan B — Platform & Execution (config, artifact store, Executor + worker/queue service, runner, sweep/search, dashboard, CLI, agent SDK) | `d852601` |
| Plan C — Agent Campaign (researcher/monitor/evaluator role specs, example configs, `run_campaign.py`, end-to-end smoke test) | `a48db3f` |
| Live Massive API wiring (Polygon-compatible `/v2` aggs, `apiKey` query auth, pagination, 429 retry, key redaction, `.env` loader) | `44452ce` |

Built via subagent-driven development (fresh implementer + reviewer per task). Live-verified: fetched real bars and computed real IC through the full pipeline. Design spec + interface contract live in `docs/superpowers/specs/`; the three plans in `docs/superpowers/plans/`.

---

## 🔴 Open — actionable, by priority

### 1. CRITICAL — DataCache treats non-trading days as "missing" (blocks live multi-week reads)
**Symptom:** after `alpha data fetch` over any multi-week range, `alpha signal`/`run` fail with `RuntimeError: Data missing for <SYM> [range] and feed is read_only`, even though bars are cached.
**Root cause:** `DataCache.missing_ranges` (`alpha/data/cache.py`, the day-level `cached_dates` tracking from Plan A Task 4) requires **every calendar day** in `[start, end]` to have bars. Weekends and market holidays (New Year's, MLK, Presidents' Day, …) have **no bars**, so they're flagged "missing" forever → `get()` returns `None` → the read-only feed (workers/runner) refuses. Confirmed: a Jan 1–Mar 1 2024 range reports 9 "missing" ranges, all weekends/holidays.
**Fix design (calendar-independent, robust):** track **fetched ranges (coverage)**, not data-days.
- Add a `fetched_ranges(symbol, start_day, end_day)` table + `DataCache.mark_fetched(symbol, start, end)`.
- `DataFeed` (writer mode), after fetching a requested `[start,end]` for a symbol, calls `mark_fetched(symbol, start, end)` — the **requested** range, so weekends/holidays inside are "covered."
- `missing_ranges(symbol, start, end)` returns sub-ranges of `[start,end]` NOT covered by the union of `fetched_ranges`; `get()` returns `None` only for genuinely un-fetched sub-ranges.
- Keep returning the actual bars for the trading days that have them.
- Migration: existing cache has no `fetched_ranges` rows → first re-fetch is idempotent (~39s for 30 syms × 2mo) and marks coverage. Alternatively backfill a coverage row from min/max cached day.
**Tests to add:** a range containing weekends + a holiday → after fetch+mark, `missing_ranges` is empty and `get()` returns bars (read-only). A genuinely un-fetched sub-range → still reported missing.
**Status:** diagnosed; branch `fix/cache-range-coverage` was opened but NOT yet implemented.

### 2. First research campaign — PAUSED (blocked on #1)
- Universe `universes/example.txt` (30 liquid large-caps) fetched for 2024-01-01..2024-03-01 → 668,530 real 1-min bars cached + forward returns precomputed.
- 8 candidate factor signals written to `experiments/campaign1/` (reversal_5/20, momentum_30, vwap_reversion, xs_reversal_rank, decay_reversal, vol_scaled_reversal, range_meanrev).
- **Resume after #1:** run `alpha signal experiments/campaign1/<each>.yaml --json` (IS+OOS IC, seconds each), rank by OOS IC / IR, then full-backtest the survivors and promote into the library. Or drive it via `scripts/run_campaign.py` / the researcher+evaluator agent specs.

### 3. Engine trade-derivation (win_rate / avg_trade_bps are dead 0.0)
`BacktestEngine.run` and `reference_run` hardcode `trades=[]` → `win_rate_*` / `avg_trade_bps_*` always 0.0, `trades.parquet` empty. The IC/IR/Sharpe/CAGR/turnover path (the IC-first thesis) is unaffected. Fix: derive trades from position-weight deltas (entry/exit per symbol), capped at `max_trades_logged`. The runner already plumbs per-split trades for when they exist.

### 4. Dashboard quantile chart (contract §10) not rendered
The runner persists only the `qspread_<split>` scalar, not a per-quantile breakdown. Add a `quantile.parquet` artifact (per-quantile mean forward returns) in the runner, then plot it on the signal page (IC-decay chart + best-N table are already there).

---

## 🟡 Open — minor / quality (carried from SDD review ledgers)

- **Perf at scale:** `ts_rank` / `decay_linear` (factor ops) and `compute_cs_ic` use per-window Python `.apply()` / per-bar loops — fine for research today, will dominate runtime at 1-min × years × hundreds of symbols. Vectorize (e.g. `bottleneck.move_rank`, strided decay weights, rank-then-corr).
- **UTC normalization:** `DataCache.get` round-trips the bars index in the machine's local tz **display** (e.g. America/Los_Angeles). The absolute instants are correct and all session logic uses `tz_convert("US/Eastern")` (tz-agnostic), so it's functionally correct — but strict UTC-contract conformance would normalize the cache-read index to UTC.
- **Test flake:** intermittent order-dependent flake in `tests/strategy/test_strategies.py` (PYTHONHASHSEED / ordering); passes in isolation and with `-p no:randomly`. Make order-independent.
- **TradingCalendar holidays:** only weekend + regular-hours (09:30–16:00 ET) logic; named market holidays deferred (related to #1 — coverage-tracking sidesteps the need for a holiday table).
- **Distributed executor:** `Executor` seam supports a future Ray/Dask backend (only `LocalExecutor` today).
- Assorted tiny doc/test-tightening notes are recorded per-task in `.superpowers/sdd/progress-plan{A,B}.md` (gitignored — local only).

---

## Deferred by design (out of scope)
Live/paper trading & execution microstructure; the Massive **WebSocket** (`MASSIVE_WS_URL` is in `.env` but no code consumes it — backtester is REST-only); L2/tick simulation; portfolio optimization; alt-data; fully-unattended autonomous campaigns (agent layer is human-supervised first).

## Notes for operators
- Credentials live in `.env` (gitignored, never committed); the CLI auto-loads it. Massive is Polygon.io-compatible (`apiKey` query param; bars under `/v2/aggs`, reference under `/v3`).
- Run the platform: `alpha data fetch` → `alpha signal`/`run`/`sweep`/`search` → `alpha worker --workers N` → `alpha serve`.
