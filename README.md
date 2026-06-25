# Alpha Research Platform

A local-first, IC-first alpha-research platform for US equities on 1-minute bars. The platform
runs parallel experiments across a shared worker pool, evaluates signals with an OOS-honest
pipeline (IS/OOS split, walk-forward, deflated-Sharpe multiple-testing correction), persists
every result as an isolated artifact directory, surfaces findings through a 4-page Plotly Dash
dashboard, and exposes a machine-readable agent SDK so LLM subagents can drive a full
researcher → monitor → evaluator research campaign. Market data is fetched from the Massive API
(Polygon.io-compatible).

---

## Key Capabilities

- **Signal-first IC research** — cross-sectional Spearman rank IC (auto-selected for large
  universes) or time-series IC (small universes), IC decay, and quantile spread
- **Session-aware data and forward returns** — overnight gaps excluded; 1-min bars stored in
  DuckDB (`data/data.duckdb`), forward returns precomputed at configurable horizons
- **Vectorized backtest engine** — positions × returns matrix with one-bar execution lag,
  validated against an independent bar-by-bar reference implementation
- **IS/OOS + walk-forward + multiple-testing correction** — deflated Sharpe ratio (Bailey &
  López de Prado 2014) + Bonferroni t-threshold applied across all experiments in a batch
- **Parameter sweeps + OOS-ranked search** — generate configs, run as one batch (correct
  n_trials), rank survivors by OOS IC/IR
- **Per-experiment artifact store** — each experiment writes to its own isolated
  `results/<id>/` directory; `ResultStore` indexes via DuckDB-over-glob (no write-lock
  contention across concurrent workers)
- **Shared worker/queue execution service** — `alpha worker` daemon with a global concurrency
  cap; atomic `os.rename` job claim; heartbeat + stale-job reaper; multiple agents can submit
  without oversubscribing the machine
- **Agent SDK (`alpha.api`)** — stable JSON-in/JSON-out surface: `submit`, `status`, `results`,
  `evaluate`, `write_verdict`, `promote`, `library`
- **4-page Plotly Dash dashboard** — experiment browser with live-running panel, signal
  analytics (`/signal/<id>`), experiment drill-down, and sweep/OOS overfitting diagnostic
  (`/sweep/<sweep_id>`)
- **Agent-driven research layer** — researcher / monitor / evaluator subagent role specs in
  `agents/`; `scripts/run_campaign.py` as the executable reference for one campaign round

---

## Install & Setup

**Requirements:** Python 3.11+

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

**Credentials** — create a `.env` file at the repo root (this file is gitignored and must
never be committed):

```
MASSIVE_API_KEY=<your-key>
MASSIVE_API_URL=<base-url>
```

The CLI auto-loads `.env` at import time. Workers inherit the environment from the parent
process; you do not need to re-export.

**Verify the install:**

```bash
pytest tests/
```

All 358 tests should pass.

---

## Quickstart

The standard workflow, from data fetch through dashboard:

```bash
# 1. Fetch 1-min OHLCV bars (single-writer phase; run once per universe/range)
alpha data fetch \
  --universe-file universes/example.txt \
  --start 2024-01-02 \
  --end 2024-06-28

# 2. Precompute session-aware forward returns at multiple horizons
alpha data precompute-returns \
  --universe-file universes/example.txt \
  --start 2024-01-02 \
  --end 2024-06-28

# 3. Fast IC check — IS+OOS signal stats, no backtest
alpha signal experiments/example_factor.yaml --json

# 4. Run a single experiment (blocking)
alpha run experiments/example_factor.yaml --json

# 5. Run a parameter sweep (one batch for correct deflated Sharpe)
alpha sweep experiments/example_sweep.yaml --workers 4

# 6. Alpha search — generate, run, rank by OOS IC/IR
alpha search experiments/example_search.yaml --workers 4

# 7. Start the shared worker daemon for async / agent-driven campaigns
alpha worker --workers 8       # runs until Ctrl-C

# 8. Launch the dashboard
alpha serve                    # opens at http://localhost:8050
```

Additional CLI commands:

```bash
alpha submit <config.yaml>     # non-blocking enqueue (used by agents)
alpha status <id>              # status of one experiment
alpha evaluate <id>            # decision-ready metrics dict
alpha promote <id>             # copy into results/promoted/ library
alpha library                  # list all promoted alphas
alpha results list             # all experiments, sorted by ic_ir_oos
alpha results show <id>        # meta + metrics for one experiment
```

Every command supports `--json` for machine-readable output.

---

## Agent-Driven Research

The platform is designed to be driven by LLM subagents:

- **`agents/researcher.md`** — proposes candidate `FactorStrategy` factor expressions and
  calls `alpha.api.submit` to enqueue them
- **`agents/monitor.md`** — polls `status` / `results`, reports progress, flags stale jobs
- **`agents/evaluator.md`** — calls `evaluate`, applies the promotion bar (deflated Sharpe,
  Bonferroni t-threshold, IC decay sanity, corr-to-library < 0.5), writes `verdict.json`,
  calls `promote` for survivors, emits `suggested_next`

`scripts/run_campaign.py` is the executable reference for one round of the loop. Agents emulate
it with judgement rather than a fixed candidate list.

See **`AGENTS.md`** for the operator guide: one-time setup, starting the worker daemon,
watching progress in the dashboard, and the researcher → monitor → evaluator loop.

---

## Repo Layout

```
alpha/                  Top-level Python package
  data/                 Massive API client, DuckDB bar cache, forward returns, calendar, universe
  factors/              Composable factor operators (ops.py) + expression-driven FactorStrategy
  engine/               Vectorized BacktestEngine + independent reference_run + cost model
  strategy/             BaseStrategy + built-ins (momentum, mean_reversion, stat_arb, ML)
  signal/               CS & TS IC, IC decay, quantile returns, signal correlation
  eval/                 IS/OOS split, walk-forward orchestration, deflated Sharpe + Bonferroni
  experiment/           ExperimentConfig, ExperimentRunner, ResultStore, Executor, sweep, search
  service/              JobQueue (atomic rename) + run_worker daemon
  analytics/            Portfolio metrics (compute_metrics) + tear sheet
  dashboard/            Plotly Dash multi-page app (browser, signal, drilldown, sweep pages)
  api.py                Agent SDK: submit/status/results/evaluate/write_verdict/promote/library
  cli.py                Click CLI entry points (alpha data/signal/run/sweep/search/worker/serve…)
agents/                 Researcher / monitor / evaluator subagent role specs
scripts/
  run_campaign.py       Executable reference for one alpha campaign round (uses only alpha.api)
experiments/            Example YAML experiment / sweep / search configs
universes/              Named universe files (example.txt = 30 liquid large-caps)
data/                   data.duckdb — cached bars + forward returns (write-once, read-many)
results/                <id>/ artifact dirs; _queue/ job queue; promoted/ alpha registry
tests/                  358 tests across unit, integration, and correctness suites
  correctness/          Invariant tests: no-lookahead, session-boundary, engine==reference,
                        walk-forward no leakage, reproducibility, queue atomicity, etc.
docs/                   Architecture doc, design spec, interface contract, plans, backlog
AGENTS.md               Operator guide for agent-driven campaigns
pyproject.toml          Package metadata and dependencies
```

---

## Documentation

| Document | Description |
|---|---|
| `docs/ARCHITECTURE.md` | AS-BUILT module map, data flow, storage model, concurrency, Massive API |
| `docs/superpowers/specs/2026-06-24-alpha-platform-design.md` | v2 design spec (intent + rationale) |
| `docs/superpowers/specs/2026-06-24-alpha-interfaces.md` | Interface contract — exact signatures, artifact schema, metric keys, concurrency rules, verdict schema |
| `docs/superpowers/plans/2026-06-24-alpha-foundation.md` | Plan A implementation plan (foundation) |
| `docs/superpowers/plans/2026-06-24-alpha-platform.md` | Plan B implementation plan (platform & execution) |
| `docs/superpowers/plans/2026-06-24-alpha-agents.md` | Plan C implementation plan (agent campaign) |
| `AGENTS.md` | Operator guide: one-time setup, worker daemon, dashboard, subagent loop |
| `agents/researcher.md` | Researcher subagent role spec |
| `agents/monitor.md` | Monitor subagent role spec |
| `agents/evaluator.md` | Evaluator subagent role spec |
| `docs/BACKLOG.md` | Build status and open items |
| `docs/README.md` | Documentation index |

---

## Status

Built and live-verified (four merged milestones, 358 tests green). See `docs/BACKLOG.md` for
open items. One CRITICAL known issue: `DataCache` treats non-trading days (weekends, holidays)
as missing data, blocking multi-week read paths — the fix design (coverage-range tracking) is
documented in `docs/BACKLOG.md`; a fix branch was opened but not yet implemented.
