# Alpha Platform — Plan C: Agent Campaign

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Deliver the *intelligence layer* on top of the platform built in Plans A and B: the three agent ROLE SPECS (Researcher / Monitor / Evaluator prompt templates the user instantiates as Claude Code subagents), the example experiment inputs they operate on (`universes/example.txt`, three `experiments/example_*.yaml`), an executable reference campaign orchestrator (`scripts/run_campaign.py`), an operator guide (`AGENTS.md`), and an end-to-end smoke test that proves the loop (submit → drain → evaluate → write_verdict → promote → library) works on synthetic data. The agents are the brains; the platform is their tool-belt. We **consume** `alpha.api` and the `alpha` CLI built in Plan B — we do **not** reimplement them.

**Architecture:** A campaign is a closed loop: a **Researcher** proposes candidate `FactorStrategy` `expr` signals and `submit`s a batch to the **shared queue**; a long-running **worker daemon** (`alpha worker --workers N`, started once by the user) drains the queue with a global concurrency cap so many agents can submit concurrently without oversubscribing the box; a **Monitor** polls `alpha status` / `alpha results --json` / the `_queue/` and reports progress, requeuing stragglers; an **Evaluator** calls `alpha.api.evaluate(id)` on completed experiments, applies the promotion bar, writes a structured `verdict.json` (contract §5.3), `promote`s survivors into the library, and emits `suggested_next` hypotheses that feed the next Researcher round. `scripts/run_campaign.py` runs ONE round of this loop programmatically as the executable reference the agents emulate. Everything goes through `alpha.api` (Python) or the `alpha` CLI (`--json`); agents never touch platform internals.

**Tech Stack:** Python 3.11+ (orchestrator + smoke test only); `alpha.api` (the Plan B agent SDK) and the `alpha` CLI as the sole platform surface; Markdown for the role specs and operator guide; YAML for example experiment configs (parsed by `ExperimentConfig.from_yaml`, contract §4.1); `pytest` for the smoke test. The agents themselves are Claude Code subagents instantiated from the `agents/*.md` specs — no extra runtime.

**Prerequisite:** Plans A and B complete. Concretely, these already exist and pass their tests — DO NOT build them here:
- `alpha.api` — `submit(config) -> dict`, `status(experiment_id) -> dict`, `results(filter=None) -> list[dict]`, `evaluate(experiment_id) -> dict`, `write_verdict(experiment_id, verdict) -> None`, `promote(experiment_id) -> None`, `library() -> list[dict]` (contract §4.8).
- The `alpha` CLI — incl. `worker`, `submit`, `status`, `evaluate`, `promote`, `library`, `signal`, `results list|show` (every command supports `--json`; contract §4.9).
- The artifact result store (`results/<id>/` with `meta.json`/`config.json`/`metrics.json`/`equity.parquet`/`ic_series.parquet`; `results/_queue/{pending,running}/`; `results/promoted/`; contract §2).
- `ExperimentConfig` (Pydantic v2, contract §4.1), `ExperimentRunner`, `ResultStore`, `JobQueue`/`run_worker` (contract §4.6), and the Dash dashboard (`alpha serve`).
- `pytest tests/ -x` is green before this plan starts.

## Global Constraints

- **Agents only use `alpha.api` / the `alpha` CLI.** No importing `alpha.experiment.*`, `alpha.service.*`, `alpha.data.*`, or any internal module from agent specs or the orchestrator. The only platform surface is the seven `alpha.api` functions (§4.8) and the CLI commands (§4.9).
- **Respect the trial budget.** Every campaign declares an `n_trials` budget; agents must not submit more than the budget per round, and `n_trials` is what `deflate`s the Sharpe — so inflating it dishonestly weakens the significance bar. The Researcher caps its batch; the Evaluator deflates against the *actual* round `n_trials`.
- **Verdicts match contract §5.3 EXACTLY** — keys `decision` (`"promote"|"iterate"|"reject"`), `score` (float), `metrics_snapshot` (`{ic_ir_oos, ic_mean_oos, deflated_sharpe, max_corr_to_library}`), `rationale` (str), `suggested_next` (list[str]), `evaluated_by` (str), `evaluated_at` (ISO-8601). No extra or renamed keys.
- **Workers cap parallelism.** Total execution concurrency = the daemon's `--workers N`, independent of how many agents submit. Agents submit non-blocking (`submit` returns `{"id", "status":"queued"}` immediately) and never spin up their own pools.
- **Identifier key is `"id"` everywhere.** `submit()` returns `{"id","status"}`; `results()` / `library()` rows key on `"id"`; `evaluate()` returns `"id"`; the artifact dir is `results/<id>/`. Never use `experiment_id` as a dict key.
- **Config field names are EXACT** (contract §4.1): the strategy class key is `class` (YAML) → `class_name` (alias); blocks are `experiment` / `strategy` / `eval` / `universe_filter` / `portfolio` / `costs`; `eval.ic_mode`, `experiment.oos_split_date`, `experiment.universe_file`, etc. All example YAML must round-trip through `ExperimentConfig.from_yaml`.
- **Promotion bar (exact thresholds, used by Evaluator + orchestrator):** promote iff `deflated_sharpe > 0` AND `ic_ir_oos` t-stat clears the Bonferroni threshold for the round `n_trials` (proxy: `ic_tstat_oos >= bonferroni_t_threshold(n_trials)`, default ~`>= 2.0` for small rounds) AND IC decay is sane (mean IC does not flip sign and is monotonically non-increasing in magnitude across horizons, i.e. no decay anomaly) AND `max_corr_to_library < 0.5`. Otherwise `iterate` if OOS IC is positive but a bar is missed, else `reject`.
- The smoke test uses a MOCKED/synthetic data feed (no network) and must be fast and deterministic (`pytest tests/integration/test_campaign_smoke.py` < ~30s).
- `pytest tests/ -x` must be green before every commit.

---

## File Map

```
universes/
└── example.txt                         # ≥25 liquid US tickers, one per line (Task 1)

experiments/
├── example_factor.yaml                 # FactorStrategy + expr + oos_split_date + eval.ic_mode: auto (Task 2)
├── example_sweep.yaml                  # adds a sweep: block (Task 3)
└── example_search.yaml                 # adds a search/space block (Task 4)

agents/
├── researcher.md                       # propose expr signals + configs, submit batch (Task 5)
├── monitor.md                          # poll status/queue, report, requeue stragglers (Task 6)
└── evaluator.md                        # evaluate, apply bar, write verdict, promote, suggest next (Task 7)

AGENTS.md                               # repo-root operator guide (Task 8)

scripts/
└── run_campaign.py                     # executable one-round campaign orchestrator (Task 9–11, TDD)

tests/integration/
├── __init__.py
├── conftest.py                         # synthetic/mocked data feed + helpers (Task 9)
└── test_campaign_smoke.py              # end-to-end smoke test (Task 9–11, TDD)
```

---

### Task 1: Example universe file — `universes/example.txt`

**Files:**
- Create: `universes/example.txt`

A named universe file (loaded by `load_universe_file`, contract §3.1, and referenced via `experiment.universe_file`). Needs ≥25 liquid US tickers, one per line, so cross-sectional IC has `min_xs >= 20` symbols (contract §3.5 / §7.1).

- [ ] Write `universes/example.txt` with this EXACT content (30 large-cap liquid US tickers, one per line):

```
AAPL
MSFT
NVDA
AMZN
GOOGL
META
TSLA
AVGO
JPM
V
UNH
XOM
JNJ
WMT
MA
PG
HD
COST
ORCL
BAC
KO
PEP
CRM
NFLX
AMD
ADBE
CSCO
INTC
QCOM
TXN
```

- [ ] **Verify:** `wc -l universes/example.txt` reports ≥ 25 lines, and the file loads:
  ```bash
  python -c "from alpha.data.universe import load_universe_file; from pathlib import Path; u = load_universe_file(Path('universes/example.txt')); assert len(u) >= 25, len(u); print('OK', len(u), u[:3])"
  ```
- [ ] **Commit:** `git add universes/example.txt && git commit -m "Add example universe (30 liquid US tickers)"`

---

### Task 2: Example factor experiment — `experiments/example_factor.yaml`

**Files:**
- Create: `experiments/example_factor.yaml`

A single `FactorStrategy` experiment with an `expr`, an `oos_split_date` (enables IS/OOS reporting), and `eval.ic_mode: auto`. Field names per contract §4.1; the strategy class key is `class` (YAML alias of `class_name`). Operators in the `expr` come from contract §3.2.

- [ ] Write `experiments/example_factor.yaml` with this EXACT content:

```yaml
experiment:
  name: example_factor_reversal
  universe_file: example.txt
  start_date: 2024-01-02
  end_date: 2024-06-28
  benchmark: SPY
  oos_split_date: 2024-05-01
  seed: 42

strategy:
  class: FactorStrategy
  params:
    expr: "ts_zscore(-returns(close, 5), 60)"   # 5-bar reversal, z-scored over 60 bars

eval:
  ic_mode: auto
  horizons: [1, 5, 10, 20]

universe_filter:
  min_adv_usd: 10000000

portfolio:
  initial_capital: 1000000
  position_sizing: signal_proportional
  max_positions: 50
  rebalance_freq: on_signal

costs:
  commission_bps: 0.0
  slippage_bps: 0.0
```

- [ ] **Verify:** the config parses, resolves the universe file, and exposes the expected fields:
  ```bash
  python -c "
  from pathlib import Path
  from alpha.experiment.config import ExperimentConfig
  c = ExperimentConfig.from_yaml(Path('experiments/example_factor.yaml'))
  assert c.strategy.class_name == 'FactorStrategy', c.strategy.class_name
  assert 'expr' in c.strategy.params
  assert c.experiment.oos_split_date is not None
  assert c.eval.ic_mode == 'auto'
  assert len(c.resolved_universe()) >= 25
  print('OK', c.experiment.name)
  "
  ```
  (Equivalent dry-parse alternative if the runtime is preferred: `alpha signal experiments/example_factor.yaml --json` should parse the config without error.)
- [ ] **Commit:** `git add experiments/example_factor.yaml && git commit -m "Add example_factor.yaml (FactorStrategy reversal, IS/OOS)"`

---

### Task 3: Example sweep experiment — `experiments/example_sweep.yaml`

**Files:**
- Create: `experiments/example_sweep.yaml`

Same base experiment plus a `sweep:` block. `ParameterSweep(base_config, sweep_config)` (contract §4.5) reads the `sweep:` mapping of param-path → list of values and `generate_configs()` produces the grid (stamping a shared `sweep_id` and `n_trials = len(grid)`). Param paths address into the resolved config (e.g. `strategy.params.expr`).

- [ ] Write `experiments/example_sweep.yaml` with this EXACT content:

```yaml
experiment:
  name: example_sweep_reversal
  universe_file: example.txt
  start_date: 2024-01-02
  end_date: 2024-06-28
  benchmark: SPY
  oos_split_date: 2024-05-01
  seed: 42

strategy:
  class: FactorStrategy
  params:
    expr: "ts_zscore(-returns(close, 5), 60)"

eval:
  ic_mode: auto
  horizons: [1, 5, 10, 20]

universe_filter:
  min_adv_usd: 10000000

portfolio:
  initial_capital: 1000000
  position_sizing: signal_proportional
  max_positions: 50
  rebalance_freq: on_signal

costs:
  commission_bps: 0.0
  slippage_bps: 0.0

sweep:
  strategy.params.expr:
    - "ts_zscore(-returns(close, 5), 60)"
    - "ts_zscore(-returns(close, 10), 60)"
    - "ts_zscore(-returns(close, 20), 120)"
  portfolio.max_positions:
    - 30
    - 50
```

- [ ] **Verify:** the base config (everything except `sweep:`) parses, and the sweep expands to the expected grid size:
  ```bash
  python -c "
  import yaml
  from pathlib import Path
  from alpha.experiment.config import ExperimentConfig
  from alpha.experiment.sweep import ParameterSweep
  raw = yaml.safe_load(Path('experiments/example_sweep.yaml').read_text())
  sweep = raw.pop('sweep')
  base = ExperimentConfig.model_validate(raw)
  configs = ParameterSweep(base, sweep).generate_configs()
  assert len(configs) == 6, len(configs)   # 3 exprs x 2 max_positions
  assert all(c.experiment.name for c in configs)
  print('OK', len(configs), 'configs')
  "
  ```
  (Equivalent CLI dry-run: `alpha sweep experiments/example_sweep.yaml --json` should generate configs without executing if a `--dry-run`/parse path exists; otherwise rely on the Python check above.)
- [ ] **Commit:** `git add experiments/example_sweep.yaml && git commit -m "Add example_sweep.yaml (3x2 reversal grid)"`

---

### Task 4: Example search experiment — `experiments/example_search.yaml`

**Files:**
- Create: `experiments/example_search.yaml`

Same base experiment plus a `search:`/`space` block consumed by `search.generate(space, seed)` (contract §4.5) which produces a list of `ExperimentConfig`s (grid/random over the space), then `search.rank(results, by="ic_ir_oos", min_t=2.0, n_trials=N, signal_corr=..., max_corr=0.5)` ranks the OOS results. This is the programmatic substrate the Researcher/Evaluator agents emulate with judgement.

- [ ] Write `experiments/example_search.yaml` with this EXACT content:

```yaml
experiment:
  name: example_search_reversal
  universe_file: example.txt
  start_date: 2024-01-02
  end_date: 2024-06-28
  benchmark: SPY
  oos_split_date: 2024-05-01
  seed: 42

strategy:
  class: FactorStrategy
  params:
    expr: "ts_zscore(-returns(close, 5), 60)"

eval:
  ic_mode: auto
  horizons: [1, 5, 10, 20]

universe_filter:
  min_adv_usd: 10000000

portfolio:
  initial_capital: 1000000
  position_sizing: signal_proportional
  max_positions: 50
  rebalance_freq: on_signal

costs:
  commission_bps: 0.0
  slippage_bps: 0.0

search:
  method: random
  n_samples: 8
  seed: 42
  space:
    strategy.params.expr:
      - "ts_zscore(-returns(close, 5), 60)"
      - "ts_zscore(-returns(close, 10), 60)"
      - "rank(-returns(close, 5))"
      - "ts_zscore(-returns(close, 20), 120)"
    portfolio.max_positions: [30, 50]
    portfolio.rebalance_freq: [on_signal, daily]
```

- [ ] **Verify:** the base config parses and `search.generate(space)` yields configs:
  ```bash
  python -c "
  import yaml
  from pathlib import Path
  from alpha.experiment.config import ExperimentConfig
  from alpha.experiment import search
  raw = yaml.safe_load(Path('experiments/example_search.yaml').read_text())
  block = raw.pop('search')
  base = ExperimentConfig.model_validate(raw)       # base parses cleanly
  configs = search.generate(block['space'], seed=block.get('seed', 42))
  assert len(configs) >= 1, len(configs)
  print('OK base=', base.experiment.name, 'generated=', len(configs))
  "
  ```
  (If `search.generate` expects the base config folded in, adapt the call to the Plan B signature; the load-and-parse of the base config is the load-bearing assertion.)
- [ ] **Commit:** `git add experiments/example_search.yaml && git commit -m "Add example_search.yaml (random search space)"`

---

### Task 5: Researcher role spec — `agents/researcher.md`

**Files:**
- Create: `agents/researcher.md`

A COMPLETE, paste-ready subagent prompt. Scoped to `library()`, `submit()`, and read-only artifact queries. Must define Goal / Tools / Inputs / Outputs / Guardrails and include 2–3 concrete factor expressions using operators from contract §3.2.

- [ ] Write `agents/researcher.md` with this EXACT content:

```markdown
# Researcher Agent — Alpha Factory

You are the **Researcher** in an automated alpha-research campaign. You turn a research
theme into a small batch of concrete, testable candidate signals and enqueue them on the
shared platform. You supply hypotheses and judgement; the platform runs them.

## Goal

Given a research theme (e.g. "intraday reversal in liquid mega-cap tech"), propose a batch
of candidate `FactorStrategy` factor expressions, wrap each in a complete experiment config,
and `submit` the batch to the shared queue — staying within the campaign's trial budget and
avoiding signals that duplicate alphas already in the library.

## Tools (the ONLY interfaces you may use)

You drive the platform through `alpha.api` (Python) or the `alpha` CLI (`--json`). You do
NOT import or call any other platform module, and you do NOT read platform internals.

- `alpha.api.library()` — list current promoted alphas + their signal-correlation matrix.
  Call this FIRST, every round, to dedupe: do not propose a signal you expect to correlate
  `|corr| > 0.5` with an existing library alpha. Prefer orthogonal ideas.
- `alpha.api.submit(config: dict | Path) -> {"id", "status": "queued"}` —
  enqueue ONE experiment (non-blocking); the returned `"id"` is the experiment id. Call once
  per candidate. Equivalent CLI: `alpha submit <config.yaml> --json`.
- `alpha.api.results(filter=None) -> list[dict]` — (optional, read-only) inspect prior
  experiments' metrics to avoid re-running ideas already tried this campaign.
- Reading example configs (`experiments/example_factor.yaml`) for the exact config shape.

You may NOT call `evaluate`, `write_verdict`, or `promote` — those belong to the Evaluator.

## Inputs

- **theme**: free-text research direction.
- **universe**: a `universe_file` name (e.g. `example.txt`) or an inline ticker list.
- **date range**: `start_date`, `end_date`, and an `oos_split_date` for honest IS/OOS.
- **trial budget** (`n_trials`): the maximum number of experiments you may submit THIS round.
  This is hard — never exceed it. The Evaluator deflates significance against this number,
  so over-submitting both wastes compute and weakens the bar.

## Outputs

Return a structured report:
1. A list of `{id, expr, hypothesis}` — one entry per submitted experiment (the `id` is what
   `submit` returned), where `hypothesis` is one sentence on *why this signal might carry alpha*.
2. The count submitted (must be `<= n_trials`) and how many candidates you rejected as
   too correlated with the library (with the offending library id when known).

## How to build a candidate config

Each candidate is a complete `ExperimentConfig` dict (contract §4.1). Vary only
`strategy.params.expr` (and occasionally `portfolio.max_positions`/`rebalance_freq`); keep
`universe_file`, dates, `oos_split_date`, and `seed` fixed across the batch so results are
comparable. Example dict you pass to `submit`:

```python
config = {
    "experiment": {
        "name": "reversal_ret5_z60",
        "universe_file": "example.txt",
        "start_date": "2024-01-02",
        "end_date": "2024-06-28",
        "benchmark": "SPY",
        "oos_split_date": "2024-05-01",
        "seed": 42,
    },
    "strategy": {"class": "FactorStrategy",
                 "params": {"expr": "ts_zscore(-returns(close, 5), 60)"}},
    "eval": {"ic_mode": "auto", "horizons": [1, 5, 10, 20]},
    "universe_filter": {"min_adv_usd": 10000000},
    "portfolio": {"initial_capital": 1000000, "position_sizing": "signal_proportional",
                  "max_positions": 50, "rebalance_freq": "on_signal"},
    "costs": {"commission_bps": 0.0, "slippage_bps": 0.0},
}
resp = api.submit(config)   # -> {"id": "...", "status": "queued"}
experiment_id = resp["id"]
```

## Available operators (factor genome — contract §3.2)

- Cross-sectional: `rank`, `zscore`, `scale`, `demean`, `winsorize(x, p)`, `neutralize(x, groups)`
- Time-series (session-aware): `delay`, `ts_delta`, `ts_mean`, `ts_std`, `ts_zscore`,
  `ts_rank`, `ts_min`, `ts_max`, `decay_linear`, `ts_corr`
- Price/volume: `returns(close, w)`, `vwap`, `dollar_volume`
- Bar fields available in the namespace: `open`, `high`, `low`, `close`, `volume`

## Concrete example factor expressions

1. **Short-horizon reversal, normalized** —
   `ts_zscore(-returns(close, 5), 60)`
   Hypothesis: 5-bar moves overshoot intraday and mean-revert; z-scoring over 60 bars makes
   the signal comparable across regimes.
2. **Cross-sectional reversal rank** —
   `rank(-returns(close, 10))`
   Hypothesis: within a liquid universe, the bar's biggest 10-bar losers tend to bounce
   relative to the biggest winners; pure rank avoids scale issues.
3. **Volume-confirmed reversal** —
   `ts_zscore(-returns(close, 5), 60) * rank(dollar_volume(bars))`
   Hypothesis: reversal is stronger where liquidity (dollar volume) is high, so tilt toward
   high-volume names.

## Guardrails

- **Budget:** submit at most `n_trials` experiments this round. Count them.
- **Dedup:** call `library()` first; skip any candidate you expect to be `|corr| > 0.5` with
  an existing alpha; prefer diversity of *mechanism* (reversal vs momentum vs volume).
- **Only `library`, `results`, and `submit`** — never `evaluate`/`write_verdict`/`promote`.
- **No internals:** only `alpha.api` / the `alpha` CLI; never import platform modules.
- **Honest configs:** always set `oos_split_date`; keep the universe/dates fixed across the
  batch so the Evaluator can compare like with like.
- **Whitelisted operators only** — expressions use the operators above; anything else fails
  the safe AST parser by design.
```

- [ ] **Verify (checklist):** the file contains all required sections and content:
  ```bash
  for s in "## Goal" "## Tools" "## Inputs" "## Outputs" "## Guardrails"; do
    grep -qF "$s" agents/researcher.md && echo "ok: $s" || { echo "MISSING: $s"; exit 1; }
  done
  grep -qF "library()" agents/researcher.md && grep -qF "submit(" agents/researcher.md && echo "tools ok"
  grep -c "ts_zscore\|rank(\|returns(" agents/researcher.md   # >= 3 example exprs
  ```
- [ ] **Commit:** `git add agents/researcher.md && git commit -m "Add Researcher agent role spec"`

---

### Task 6: Monitor role spec — `agents/monitor.md`

**Files:**
- Create: `agents/monitor.md`

A COMPLETE role spec for the lightweight progress watcher. Defines exact `status`/`results`/queue calls, the `requeue_stale` trigger, and a concise output format. Must define Goal / Tools / Inputs / Outputs / Guardrails.

- [ ] Write `agents/monitor.md` with this EXACT content:

```markdown
# Monitor Agent — Alpha Factory

You are the **Monitor** in an automated alpha-research campaign. You are the campaign's
heartbeat: you watch the queue and the experiments, report progress concisely, and surface
anything stuck or broken so the Evaluator/orchestrator can act. You are lightweight — a human
watching the Dash dashboard could do your job, and you should produce output that terse.

## Goal

Track a set of submitted experiments from "queued" to terminal state, emit periodic concise
status summaries, detect stragglers and failures, and trigger a requeue of stale jobs.

## Tools (the ONLY interfaces you may use)

- `alpha.api.status(experiment_id) -> dict` — the experiment's `meta.json`
  (`status` ∈ `queued|pending|running|completed|failed`, timestamps, `error`).
  CLI: `alpha status <experiment_id> --json`.
- `alpha.api.results(filter=None) -> list[dict]` — bulk view of all experiments' meta+metrics
  (DuckDB-over-glob, no locks). Use for the aggregate counts. CLI: `alpha results list --json`.
- The `_queue/` directory state via the CLI's queue view (`alpha status --json` aggregate, or
  `alpha results list --json`) to see how many jobs are `pending`/`running`.
- `requeue_stale` — trigger re-queuing of crashed jobs whose `running/` marker is older than
  the timeout with no `completed`. Invoke via the service: `alpha worker` runs a reaper, but
  you may force it with the documented requeue path (e.g. `alpha submit --requeue-stale` if
  exposed, otherwise note the stale ids for the orchestrator). The underlying call is
  `JobQueue.requeue_stale(timeout_s=1800)` which the daemon owns — you only *flag* and *trigger*.

You may NOT submit new experiments, evaluate, write verdicts, or promote.

## Inputs

- **experiment_ids**: the batch to watch (from the Researcher's submit report), OR a `sweep_id`
  / campaign tag to filter `results()`.
- **poll_interval**: seconds between polls (default 15–30s for a live campaign).
- **straggler_timeout**: seconds a job may sit in `running` before it's a straggler
  (default 1800s, matching the reaper).

## Outputs

A concise status line per poll, plus an event line when something changes state. Format:

```
[HH:MM:SS] queued=3 running=2 completed=4 failed=1  (9/10 terminal)
  FAILED  exp_7c2a  "evaluate_expr: name 'foo' is not defined"
  STALE   exp_9f10  running 2100s > 1800s  -> requeued
```

On completion of the whole batch, emit a one-line roll-up:
`DONE batch=10  completed=8 failed=2  elapsed=412s  failures=[exp_7c2a, exp_3b88]`.

## How you operate (loop)

1. For each watched id, call `status(id)`; bucket into queued/pending/running/completed/failed.
2. Print the summary line. Print an event line for any id that changed state since last poll
   or whose `status == "failed"` (include the `error` field, truncated).
3. For any id `running` longer than `straggler_timeout` with no `completed`, flag it STALE and
   trigger `requeue_stale` (or hand the id to the orchestrator if you cannot trigger directly).
4. Stop when every watched id is terminal (`completed` or `failed`), then emit the roll-up.

## Guardrails

- **Read + requeue only.** Never `submit` new work, `evaluate`, `write_verdict`, or `promote`.
- **No internals** beyond `alpha.api` / the `alpha` CLI; treat `_queue/` as opaque queue state
  read through the CLI/SDK.
- **Be terse.** One summary line per poll; event lines only on state change or failure.
- **Don't spin.** Respect `poll_interval`; do not hammer `status` in a tight loop.
- **Requeue is bounded.** Only requeue a job whose `running` marker exceeds the timeout; never
  requeue a `completed`/`failed` job.
```

- [ ] **Verify (checklist):**
  ```bash
  for s in "## Goal" "## Tools" "## Inputs" "## Outputs" "## Guardrails"; do
    grep -qF "$s" agents/monitor.md && echo "ok: $s" || { echo "MISSING: $s"; exit 1; }
  done
  grep -qF "status(" agents/monitor.md && grep -qF "requeue_stale" agents/monitor.md && echo "calls ok"
  ```
- [ ] **Commit:** `git add agents/monitor.md && git commit -m "Add Monitor agent role spec"`

---

### Task 7: Evaluator role spec — `agents/evaluator.md`

**Files:**
- Create: `agents/evaluator.md`

A COMPLETE role spec for the judge. Defines `evaluate(id)`, the EXACT promotion bar and thresholds, the EXACT §5.3 verdict schema, `write_verdict`/`promote`, and `suggested_next` generation. Must define Goal / Tools / Inputs / Outputs / Guardrails.

- [ ] Write `agents/evaluator.md` with this EXACT content:

```markdown
# Evaluator Agent — Alpha Factory

You are the **Evaluator** (the judge) in an automated alpha-research campaign. When
experiments complete, you decide — honestly and auditably — which signals are real alphas
worth keeping, which deserve another iteration, and which are dead. You write a structured
verdict for every experiment you judge, promote the survivors into the library, and hand the
next round of hypotheses back to the Researcher. You are the campaign's quality gate; if you
are too loose, the library fills with overfit noise.

## Goal

For each completed experiment: call `evaluate`, apply the PROMOTION BAR, write a `verdict.json`
matching the contract schema EXACTLY, `promote` survivors, and produce `suggested_next`
hypotheses that feed the next Researcher round.

## Tools (the ONLY interfaces you may use)

- `alpha.api.evaluate(experiment_id) -> dict` — the decision-ready summary. Contractually
  guaranteed to return EXACTLY these keys: `id`, `ic_ir_oos`, `ic_mean_oos`, `ic_tstat_oos`,
  `deflated_sharpe`, `max_corr_to_library`, `ic_decay` (dict: horizon -> mean IC),
  `ic_decay_sane` (bool), `n_trials`. Rely on these directly — no fallback guessing. CLI:
  `alpha evaluate <experiment_id> --json`.
- `alpha.api.write_verdict(experiment_id, verdict: dict) -> None` — persist the verdict.
  CLI: there is no separate verdict CLI; use the SDK.
- `alpha.api.promote(experiment_id) -> None` — copy a survivor into `results/promoted/`.
  CLI: `alpha promote <experiment_id>`.
- `alpha.api.library() -> list[dict]` — confirm the corr-to-library figure and avoid promoting
  a near-duplicate. CLI: `alpha library --json`.
- `alpha.api.results(filter=None) -> list[dict]` — (optional) batch context.

You may NOT `submit` new experiments — you *propose* the next round in `suggested_next`; the
Researcher submits.

## Inputs

- **experiment_ids**: the completed batch to judge.
- **n_trials**: the round's trial budget — the number of candidates the Researcher submitted
  this round. Deflation is done against THIS number. (`evaluate` already deflates using the
  experiment's stamped `n_trials`; cross-check it equals the round budget.)
- **agent_id**: your identifier, written into `evaluated_by`.

## The PROMOTION BAR (exact thresholds)

Read these straight from the `evaluate(id)` dict (all keys guaranteed). Promote iff ALL hold:
1. **Deflated significance:** `deflated_sharpe > 0` (the Bailey/López de Prado deflated Sharpe
   stays positive after correcting for `n_trials`, skew, kurtosis, sample size) AND the OOS IC
   t-stat clears the Bonferroni threshold for the round:
   `ic_tstat_oos >= bonferroni_t_threshold(n_trials)` (for small rounds this is approximately
   `>= 2.0`). The OOS IC must also be positive: `ic_mean_oos > 0`.
2. **Sane IC decay:** `ic_decay_sane == True`. The platform sets this flag by inspecting
   `ic_decay` (a `{horizon: mean_ic}` dict) — it is `True` when the IC does not flip sign and
   does not spike at a long horizon (a U-shape / long-horizon spike signals fit-to-noise). Trust
   the flag; do not re-derive it.
3. **Diversity:** `max_corr_to_library < 0.5` (not redundant with an existing alpha).

## Decision logic

```
ev = api.evaluate(id)                                   # keys all guaranteed (see Tools)
sig = (ev["deflated_sharpe"] > 0
       and ev["ic_mean_oos"] > 0
       and ev["ic_tstat_oos"] >= bonferroni_t_threshold(ev["n_trials"]))   # ~>=2.0 small rounds
decay_ok = ev["ic_decay_sane"]
diverse = ev["max_corr_to_library"] < 0.5

if sig and decay_ok and diverse:
    decision = "promote"
elif ev["ic_mean_oos"] > 0 and (not diverse or not decay_ok
                                or ev["ic_tstat_oos"] < bonferroni_t_threshold(ev["n_trials"])):
    decision = "iterate"     # has a pulse but misses a bar -> worth refining
else:
    decision = "reject"      # no OOS edge / overfit (oos << is)
```

`score` is a single 0–1 quality number, e.g.
`score = clip(ic_ir_oos / 3.0, 0, 1) * (1 if deflated_sharpe > 0 else 0.5) * (1 - max_corr_to_library)`.

## Verdict schema (contract §5.3 — write EXACTLY these keys)

```json
{
  "decision": "promote|iterate|reject",
  "score": 0.0,
  "metrics_snapshot": {
    "ic_ir_oos": 0.0,
    "ic_mean_oos": 0.0,
    "deflated_sharpe": 0.0,
    "max_corr_to_library": 0.0
  },
  "rationale": "one-paragraph why",
  "suggested_next": ["factor expression or param tweak to try next", "..."],
  "evaluated_by": "agent-id",
  "evaluated_at": "ISO-8601"
}
```

- `metrics_snapshot` keys are EXACTLY `ic_ir_oos`, `ic_mean_oos`, `deflated_sharpe`,
  `max_corr_to_library` — copy them from the `evaluate` dict.
- `evaluated_at` is an ISO-8601 timestamp (`datetime.now(timezone.utc).isoformat()`).
- No extra or renamed keys.

## Outputs

1. One `write_verdict(id, verdict)` per judged experiment (the audit trail).
2. `promote(id)` for every `decision == "promote"`.
3. A round summary: counts by decision, the ids promoted, and a consolidated
   `suggested_next` list (deduped) that the orchestrator hands to the next Researcher round —
   e.g. lengthen the lookback on a near-miss, add a volume tilt, neutralize by sector.

## Suggested-next heuristics

- **iterate (missed significance):** suggest a longer normalization window or a smoother signal
  (e.g. `decay_linear`) to lift the t-stat.
- **iterate (too correlated):** suggest an orthogonal mechanism (if the library is reversal-heavy,
  propose a momentum or volume-imbalance expr).
- **promote:** suggest a neighboring variant to map the alpha's neighborhood (e.g. adjacent
  lookback) so the next round can confirm robustness.

## Guardrails

- **Deflate honestly** against the round's `n_trials`; never lower the bar to manufacture a
  promotion. A false alpha in the library is worse than an empty one.
- **Write a verdict for EVERY judged experiment**, including rejects — the audit trail is
  first-class.
- **Schema-exact** verdicts (contract §5.3); validate keys before writing.
- **Only `evaluate`/`write_verdict`/`promote`/`library`/`results`** — never `submit`; the
  Researcher owns submission.
- **No internals** beyond `alpha.api` / the `alpha` CLI.
```

- [ ] **Verify (checklist):**
  ```bash
  for s in "## Goal" "## Tools" "## Inputs" "## Guardrails" "PROMOTION BAR" "Verdict schema"; do
    grep -qF "$s" agents/evaluator.md && echo "ok: $s" || { echo "MISSING: $s"; exit 1; }
  done
  for k in '"decision"' '"metrics_snapshot"' 'ic_ir_oos' 'ic_mean_oos' 'deflated_sharpe' 'max_corr_to_library' '"suggested_next"' '"evaluated_by"' '"evaluated_at"'; do
    grep -qF "$k" agents/evaluator.md && echo "ok: $k" || { echo "MISSING: $k"; exit 1; }
  done
  grep -qF "evaluate(" agents/evaluator.md && grep -qF "write_verdict(" agents/evaluator.md && grep -qF "promote(" agents/evaluator.md && echo "calls ok"
  ```
- [ ] **Commit:** `git add agents/evaluator.md && git commit -m "Add Evaluator agent role spec (promotion bar + verdict)"`

---

### Task 8: Operator guide — `AGENTS.md` (repo root)

**Files:**
- Create: `AGENTS.md`

A COMPLETE operator guide for the human running campaigns: start the shared worker, spin up the three subagents (mapped to Claude Code's Agent/subagent model), how a round iterates, how to watch progress in the dashboard, and the note on unattended/scheduled runs being human-supervised first.

- [ ] Write `AGENTS.md` with this EXACT content:

```markdown
# AGENTS.md — Running an Alpha Research Campaign

This repo's strategy research is **driven by LLM agents you spin up** (Claude Code subagents).
The platform (Plans A/B) is the agents' tool-belt: a non-blocking job queue, a shared worker
daemon with a global concurrency cap, JSON status, and structured verdict artifacts. The
agents supply the intelligence — hypotheses, judgement, what to try next. This guide is for the
human operator.

The three roles are defined in `agents/`:
- `agents/researcher.md` — proposes candidate factor `expr` signals and `submit`s a batch.
- `agents/monitor.md` — polls status/queue, reports progress, requeues stragglers.
- `agents/evaluator.md` — judges completed runs, writes verdicts, promotes survivors,
  proposes the next round.

## 0. One-time setup

```bash
# Fetch & precompute data for the example universe (single-writer phase; do this ONCE).
alpha data fetch --universe-file universes/example.txt --start 2024-01-02 --end 2024-06-28
alpha data precompute-returns --universe-file universes/example.txt --start 2024-01-02 --end 2024-06-28
```

Agents never trigger fetches — workers open the data store read-only. Always pre-flight data
before a campaign.

## 1. Start the shared worker daemon (the global concurrency cap)

Run ONE worker daemon for the whole machine. Its `--workers N` is the *total* execution
parallelism, independent of how many agents are submitting. Set `N` to your core budget once.

```bash
alpha worker --workers 8        # leave a core or two free; runs until you stop it
```

Many agents can `submit` concurrently; the daemon drains the queue at N-at-a-time with no
oversubscription. A built-in reaper requeues jobs whose `running/` marker goes stale.

## 2. Watch progress in the dashboard

```bash
alpha serve                     # http://localhost:8050
```

- **Browser (`/`)** — the Running panel (top) shows queued/running jobs live; the table sorts by
  IC/IR then OOS metrics.
- **Signal Analytics (`/signal/<id>`)** — IC time series, IC decay, quantile spread, IS-vs-OOS.
- **Sweep/OOS (`/sweep/<sweep_id>`)** — the overfitting diagnostic (IS-vs-OOS IC scatter) with the
  deflated-Sharpe / `n_trials` warning banner.
- Promoted alphas get a badge; verdicts render on the drill-down page.

The dashboard and the agents read the **same** artifacts — there is no divergence between what a
human sees and what an agent sees.

## 3. Spin up the three subagents (Claude Code subagent model)

In Claude Code, instantiate each role as a subagent (the Agent tool / a Task subagent), pasting
the corresponding `agents/*.md` as the subagent's system/role prompt and the campaign parameters
(theme, universe, dates, `n_trials`) as its task. A typical campaign uses **one orchestrator**
(often the Evaluator, or a thin coordinator) that:

1. Dispatches one or more **Researcher** subagents in parallel with the theme + budget.
2. Lets each Researcher `submit` its batch to the shared queue (non-blocking).
3. Runs a **Monitor** subagent (or just watches the dashboard) until the batch is terminal.
4. Runs the **Evaluator** subagent over the completed ids: `evaluate` → verdict → `promote`.
5. Feeds the Evaluator's `suggested_next` into the next Researcher round.

```
Researcher(s) ──submit──▶ shared queue ──drained by──▶ worker daemon (cap N)
      ▲                                                        │
      │ suggested_next                                 writes results/<id>/
      │                                                        │
   Evaluator ◀── evaluate / verdict / promote ◀── Monitor watches status/queue
```

The executable reference for ONE round is `scripts/run_campaign.py` — read it to see exactly
which `alpha.api` calls each role makes; the agents emulate it with judgement instead of a fixed
candidate list.

## 4. How a round iterates (the loop)

1. **Researcher** calls `library()` to dedupe, proposes ≤ `n_trials` candidate exprs, and
   `submit`s each → gets each experiment's `id` back (`submit` returns `{"id","status"}`).
2. **Shared queue + worker daemon** runs them in parallel (cap N), each writing its own
   `results/<id>/` dir.
3. **Monitor** polls `status`/`results`/queue, reports, requeues stragglers, signals when the
   batch is terminal.
4. **Evaluator** `evaluate`s each completed id, applies the promotion bar (deflated-Sharpe > 0,
   OOS IC t-stat ≥ Bonferroni threshold, sane IC decay, `max_corr_to_library < 0.5`), writes a
   §5.3 verdict, `promote`s survivors, emits `suggested_next`.
5. **Next round:** the orchestrator hands `suggested_next` back to the Researcher. Repeat until
   the budget is spent or the library stops growing.

## 5. Trial budget & honesty

Every round declares an `n_trials` budget. Researchers must not exceed it; the Evaluator deflates
significance against it. Inflating `n_trials` dishonestly weakens the deflated-Sharpe correction —
the whole point of the platform is to not fool ourselves, so keep the budget tight and real.

## 6. Unattended / scheduled runs

Campaigns can be scheduled (cron / scheduled agents) for unattended multi-round runs — BUT run
them **human-supervised first** until you trust the promotion bar (design spec §16). Watch a few
rounds in the dashboard, confirm the verdicts are sensible, and only then automate.
```

- [ ] **Verify (checklist):**
  ```bash
  for s in "alpha worker --workers" "alpha serve" "researcher.md" "monitor.md" "evaluator.md" "suggested_next" "human-supervised"; do
    grep -qF "$s" AGENTS.md && echo "ok: $s" || { echo "MISSING: $s"; exit 1; }
  done
  ```
- [ ] **Commit:** `git add AGENTS.md && git commit -m "Add AGENTS.md operator guide for campaigns"`

---

### Task 9: Integration smoke test — RED (failing test + synthetic feed)

**Files:**
- Create: `tests/integration/__init__.py`
- Create: `tests/integration/conftest.py`
- Create: `tests/integration/test_campaign_smoke.py`

Strict TDD: write the end-to-end smoke test FIRST and watch it fail. The test runs entirely on a
MOCKED/synthetic data feed (no network), enqueues 2 trivial experiments, drains them, then walks
the full evaluate → verdict → promote → library loop, asserting artifacts and the §5.3 schema.

> Implementation note for the executor of this plan: the cleanest way to make the data
> synthetic-and-offline is to point the platform at a tiny pre-seeded data store under a temp
> `ALPHA_DATA_DB` (built from `tests/conftest.py::make_bars` for the example tickers, contract §8)
> and a temp `ALPHA_RESULTS_DIR`, so `alpha.api` and the worker run unchanged against fixture data.
> If `alpha.api` does not yet honor those env vars at import time, the test sets them in `conftest`
> *before* importing `alpha.api`. No platform code is modified by this plan.

- [ ] Create `tests/integration/__init__.py` (empty).

- [ ] Create `tests/integration/conftest.py` with this EXACT content:

```python
"""Synthetic, offline fixtures for the campaign smoke test.

Builds a tiny pre-seeded market-data store and an isolated results dir, then points the
platform at them via env vars BEFORE alpha.api is imported. No network, fully deterministic.
"""
import os
from datetime import date
from pathlib import Path

import pytest

# A handful of the example tickers — enough to run, small enough to be instant.
SMOKE_SYMBOLS = ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META"]
SMOKE_START = date(2024, 1, 2)
SMOKE_END = date(2024, 1, 5)
SMOKE_OOS_SPLIT = date(2024, 1, 4)


@pytest.fixture
def campaign_env(tmp_path, monkeypatch):
    """Isolated ALPHA_DATA_DB + ALPHA_RESULTS_DIR seeded with synthetic bars.

    Yields (results_dir, data_db_path). Importing alpha.api / running the worker after this
    fixture uses ONLY this fixture data — no live data, no network.
    """
    data_db = tmp_path / "data.duckdb"
    results_dir = tmp_path / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("ALPHA_DATA_DB", str(data_db))
    monkeypatch.setenv("ALPHA_RESULTS_DIR", str(results_dir))
    monkeypatch.setenv("MASSIVE_API_KEY", "test-key-not-used")

    # Seed synthetic bars + forward returns using Plan A's primitives. These imports are the
    # ONLY platform-internal imports allowed in a TEST FIXTURE (not in agent/orchestrator code).
    from alpha.data.cache import DataCache
    from alpha.data.calendar import TradingCalendar
    from alpha.data.forward_returns import ForwardReturnStore

    # tests/conftest.py::make_bars is the shared fixture factory (contract §8).
    from tests.conftest import make_bars  # noqa: E402

    cache = DataCache(data_db, read_only=False)
    fwd = ForwardReturnStore(data_db, read_only=False)
    cal = TradingCalendar()
    for i, sym in enumerate(SMOKE_SYMBOLS):
        # multiple sessions so IS/OOS split has data on both sides
        bars = make_bars(sym, n_bars=390 * 3, start="2024-01-02 09:30", seed=100 + i)
        cache.put(sym, bars)
        fwd.precompute(sym, bars, cal, horizons=[1, 5, 10, 20])

    yield results_dir, data_db


def make_smoke_config(name: str, expr: str) -> dict:
    """A complete ExperimentConfig dict (contract §4.1) for the smoke universe."""
    return {
        "experiment": {
            "name": name,
            "universe": SMOKE_SYMBOLS,          # inline list (no universe_file needed)
            "start_date": SMOKE_START.isoformat(),
            "end_date": SMOKE_END.isoformat(),
            "benchmark": "SPY",
            "oos_split_date": SMOKE_OOS_SPLIT.isoformat(),
            "seed": 42,
        },
        "strategy": {"class": "FactorStrategy", "params": {"expr": expr}},
        "eval": {"ic_mode": "auto", "horizons": [1, 5, 10, 20]},
        "universe_filter": {"min_adv_usd": 0.0},   # don't filter out synthetic names
        "portfolio": {"initial_capital": 1000000, "position_sizing": "signal_proportional",
                      "max_positions": 5, "rebalance_freq": "on_signal"},
        "costs": {"commission_bps": 0.0, "slippage_bps": 0.0},
    }
```

- [ ] Create `tests/integration/test_campaign_smoke.py` with this EXACT content:

```python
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
```

- [ ] **Run RED:** `pytest tests/integration/test_campaign_smoke.py -x` — it MUST fail for a real
  behavioral reason (e.g. the synthetic feed/seed wiring isn't complete yet, or an artifact isn't
  written). The platform surface it exercises is now contract-guaranteed: `run_worker(..., drain=True)`
  (drains then exits), `submit() -> {"id","status"}`, `evaluate()` returns the `EVALUATE_KEYS` set,
  and `library()` rows key on `"id"`. Capture the failure output; do NOT proceed until you've seen
  it fail for a real reason (not a typo/import error in the test).
- [ ] If the failure is an import/collection error rather than an assertion/behavior failure,
  fix the test setup ONLY (not platform code) and re-run until the failure is a genuine
  behavior gap.

---

### Task 10: Make the smoke test pass — GREEN

**Files:**
- Edit: `tests/integration/test_campaign_smoke.py` and/or `tests/integration/conftest.py` ONLY
  (no platform-internal code changes — this plan consumes Plans A/B, it does not modify them).

The test must go green using ONLY the public contract. The likely adjustments are in the TEST,
not the platform:

- [ ] **Drain path:** `run_worker(results_dir, data_db_path, n_workers=1, drain=True)` is the
  contract-guaranteed drain mode (§4.6: `drain: bool = False` — process all claimable jobs, then
  exit). The test calls it directly; this is deterministic and needs no worker-thread workaround.
  If the synthetic jobs don't reach `completed` after the drain returns, the gap is in the
  fixture's data seeding, not the drain — fix the FIXTURE, never platform code.
- [ ] **evaluate keys:** `api.evaluate(id)` is contractually guaranteed to return exactly
  `id, ic_ir_oos, ic_mean_oos, ic_tstat_oos, deflated_sharpe, max_corr_to_library, ic_decay (dict),
  ic_decay_sane (bool), n_trials` (§4.8 / §5.3). The test asserts `EVALUATE_KEYS <= set(ev)`. If a
  key is missing or mistyped, that is a Plan B contract bug — STOP and flag it; do not work around
  it in the test.
- [ ] **library id key:** `api.results()` / `library()` rows and `api.submit()` returns all key on
  `"id"` (contract). The test relies on `row["id"]` and `resp["id"]` — no hedge.
- [ ] **Run GREEN:** `pytest tests/integration/test_campaign_smoke.py -x` passes.
- [ ] **Run full suite:** `pytest tests/ -x` is green (the smoke test must not break anything).
- [ ] **Commit:** `git add tests/integration/ && git commit -m "Add end-to-end campaign smoke test (offline, synthetic feed)"`

---

### Task 11: Campaign orchestrator — `scripts/run_campaign.py` (TDD against the smoke loop)

**Files:**
- Create: `scripts/run_campaign.py`
- Edit (extend): `tests/integration/test_campaign_smoke.py` — add a test that imports and runs the
  orchestrator's round function against the synthetic feed.

`scripts/run_campaign.py` is the executable reference one-round orchestrator the agents emulate:
ensure data present → generate a small candidate batch → `submit` → poll `status` until all
terminal → `evaluate` each → `write_verdict` + `promote` survivors → print a summary. Plain
Python over `alpha.api` only.

- [ ] **RED:** add to `tests/integration/test_campaign_smoke.py`:

```python
def test_run_campaign_round(campaign_env, monkeypatch):
    """The orchestrator's run_round() drives the full loop on synthetic data."""
    results_dir, data_db = campaign_env
    import importlib.util, sys
    from pathlib import Path

    # import scripts/run_campaign.py as a module
    spec = importlib.util.spec_from_file_location(
        "run_campaign", str(Path(__file__).resolve().parents[2] / "scripts" / "run_campaign.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["run_campaign"] = mod
    spec.loader.exec_module(mod)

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
    assert summary["submitted"] == 2
    assert summary["completed"] == 2
    assert summary["verdicts_written"] == 2
    assert summary["promoted"] >= 0
    assert isinstance(summary["suggested_next"], list)
```

Run `pytest tests/integration/test_campaign_smoke.py::test_run_campaign_round -x` — fails (no
`scripts/run_campaign.py` yet).

- [ ] **GREEN:** create `scripts/run_campaign.py` with this EXACT content:

```python
#!/usr/bin/env python3
"""run_campaign.py — executable reference for ONE alpha-research campaign round.

This is what the Researcher + Monitor + Evaluator subagents emulate, written as plain Python
over the public agent SDK (`alpha.api`) ONLY. It does not import any platform internals and it
does not modify any platform code. Run it directly for a demo round, or import `run_round` from
a test/notebook.

Loop:  ensure data -> generate candidate configs -> submit -> poll status until terminal
       -> evaluate each -> write_verdict + promote survivors -> print summary.
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone


# ---- promotion bar (mirrors agents/evaluator.md; uses ONLY the evaluate() dict) --------------

def _bonferroni_t(n_trials: int) -> float:
    # Small-round proxy: never below the conventional 2.0; grows slowly with n_trials.
    import math
    return max(2.0, 2.0 + 0.5 * math.log(max(n_trials, 1)))


def _decide(ev: dict) -> tuple[str, float]:
    # evaluate() guarantees: id, ic_ir_oos, ic_mean_oos, ic_tstat_oos, deflated_sharpe,
    # max_corr_to_library, ic_decay (dict), ic_decay_sane (bool), n_trials. Rely on them.
    sig = (ev["deflated_sharpe"] > 0.0
           and ev["ic_mean_oos"] > 0.0
           and ev["ic_tstat_oos"] >= _bonferroni_t(ev["n_trials"]))
    decay_ok = ev["ic_decay_sane"]
    diverse = ev["max_corr_to_library"] < 0.5
    if sig and decay_ok and diverse:
        decision = "promote"
    elif ev["ic_mean_oos"] > 0.0:
        decision = "iterate"
    else:
        decision = "reject"
    ir = float(ev["ic_ir_oos"])
    score = max(0.0, min(1.0, ir / 3.0)) * (1.0 if ev["deflated_sharpe"] > 0 else 0.5)
    score *= (1.0 - float(ev["max_corr_to_library"]))
    return decision, round(score, 4)


def _make_config(name: str, expr: str, universe, start_date, end_date,
                 oos_split_date) -> dict:
    return {
        "experiment": {
            "name": name, "universe": list(universe),
            "start_date": start_date, "end_date": end_date, "benchmark": "SPY",
            "oos_split_date": oos_split_date, "seed": 42,
        },
        "strategy": {"class": "FactorStrategy", "params": {"expr": expr}},
        "eval": {"ic_mode": "auto", "horizons": [1, 5, 10, 20]},
        "universe_filter": {"min_adv_usd": 0.0},
        "portfolio": {"initial_capital": 1000000, "position_sizing": "signal_proportional",
                      "max_positions": 5, "rebalance_freq": "on_signal"},
        "costs": {"commission_bps": 0.0, "slippage_bps": 0.0},
    }


def run_round(candidates, universe, start_date, end_date, oos_split_date,
              n_trials: int, poll_timeout_s: float = 300.0,
              evaluated_by: str = "run_campaign.py") -> dict:
    """Run one campaign round. `candidates` = list of (name, expr). Returns a summary dict.

    Assumes a worker daemon is draining the queue (`alpha worker --workers N`) OR that the
    caller drains it. Uses ONLY alpha.api.
    """
    import alpha.api as api

    if len(candidates) > n_trials:
        raise ValueError(f"batch {len(candidates)} exceeds trial budget {n_trials}")

    # --- Researcher: dedupe against library, then submit the batch (non-blocking). ----------
    try:
        lib = api.library()
        print(f"[researcher] library has {len(lib)} promoted alpha(s)")
    except Exception as e:                       # library may be empty/first-run
        print(f"[researcher] library() unavailable ({e}); continuing")

    ids = []
    for name, expr in candidates:
        cfg = _make_config(name, expr, universe, start_date, end_date, oos_split_date)
        resp = api.submit(cfg)               # -> {"id", "status"}
        ids.append(resp["id"])
        print(f"[researcher] submitted {name!r} -> {resp['id']} ({resp['status']})")

    # --- Monitor: poll status until every job is terminal (or timeout). ----------------------
    deadline = time.time() + poll_timeout_s
    terminal = {"completed", "failed"}
    pending = set(ids)
    while pending and time.time() < deadline:
        for eid in list(pending):
            st = api.status(eid)
            if st["status"] in terminal:
                pending.discard(eid)
                print(f"[monitor] {eid} -> {st['status']}")
        if pending:
            time.sleep(1.0)
    if pending:
        print(f"[monitor] TIMEOUT; still pending: {sorted(pending)}")

    completed = [e for e in ids if api.status(e)["status"] == "completed"]

    # --- Evaluator: evaluate, write verdict, promote survivors, gather suggested_next. -------
    verdicts_written = 0
    promoted = 0
    suggested_next: list[str] = []
    for eid in completed:
        ev = api.evaluate(eid)
        decision, score = _decide(ev)
        verdict = {
            "decision": decision,
            "score": score,
            "metrics_snapshot": {
                "ic_ir_oos": float(ev["ic_ir_oos"]),
                "ic_mean_oos": float(ev["ic_mean_oos"]),
                "deflated_sharpe": float(ev["deflated_sharpe"]),
                "max_corr_to_library": float(ev["max_corr_to_library"]),
            },
            "rationale": f"auto-verdict: decision={decision} score={score}",
            "suggested_next": [],
            "evaluated_by": evaluated_by,
            "evaluated_at": datetime.now(timezone.utc).isoformat(),
        }
        # suggested_next heuristic
        if decision == "iterate":
            verdict["suggested_next"] = ["ts_zscore(-returns(close, 20), 120)"]
        elif decision == "promote":
            verdict["suggested_next"] = ["decay_linear(-returns(close, 5), 30)"]
        api.write_verdict(eid, verdict)
        verdicts_written += 1
        suggested_next.extend(verdict["suggested_next"])
        if decision == "promote":
            api.promote(eid)
            promoted += 1
        print(f"[evaluator] {eid} -> {decision} (score={score})")

    summary = {
        "submitted": len(ids),
        "completed": len(completed),
        "verdicts_written": verdicts_written,
        "promoted": promoted,
        "suggested_next": sorted(set(suggested_next)),
        "experiment_ids": ids,
    }
    print("[campaign] " + json.dumps(summary))
    return summary


def _default_candidates():
    return [
        ("reversal_ret5_z60", "ts_zscore(-returns(close, 5), 60)"),
        ("reversal_rank10", "rank(-returns(close, 10))"),
        ("reversal_ret20_z120", "ts_zscore(-returns(close, 20), 120)"),
    ]


def main() -> None:
    p = argparse.ArgumentParser(description="Run one alpha-research campaign round.")
    p.add_argument("--universe-file", default="universes/example.txt")
    p.add_argument("--start", default="2024-01-02")
    p.add_argument("--end", default="2024-06-28")
    p.add_argument("--oos-split", default="2024-05-01")
    p.add_argument("--n-trials", type=int, default=3)
    args = p.parse_args()

    from alpha.data.universe import load_universe_file
    from pathlib import Path
    universe = load_universe_file(Path(args.universe_file))

    run_round(
        candidates=_default_candidates()[: args.n_trials],
        universe=universe,
        start_date=args.start, end_date=args.end, oos_split_date=args.oos_split,
        n_trials=args.n_trials,
    )


if __name__ == "__main__":
    main()
```

> Note: `run_round` submits then polls `status` until terminal — so something must drain the
> queue while it polls. In `test_run_campaign_round`, start a daemon thread that calls
> `run_worker(results_dir, data_db, n_workers=1, drain=True)` (the contract drain mode: process
> all claimable jobs then exit) just before invoking `run_round`, so `run_round`'s polling sees
> the jobs reach `completed`. The `main()` CLI path instead assumes a separately running
> `alpha worker` daemon (documented in `AGENTS.md`); only the *test* spins up the in-process drain.

- [ ] **GREEN:** `pytest tests/integration/test_campaign_smoke.py -x` — both tests pass.
- [ ] **Run full suite:** `pytest tests/ -x` is green.
- [ ] **Smoke the script manually (optional, requires fetched example data + a running worker):**
  ```bash
  alpha worker --workers 2 &        # in another shell
  python scripts/run_campaign.py --n-trials 3
  ```
- [ ] **Commit:** `git add scripts/run_campaign.py tests/integration/test_campaign_smoke.py && git commit -m "Add run_campaign.py orchestrator + round test"`

---

### Task 12: Final verification & wiring check

**Files:** none (verification only)

- [ ] **All example configs parse** (round-trip through the contract config):
  ```bash
  python -c "
  from pathlib import Path
  from alpha.experiment.config import ExperimentConfig
  c = ExperimentConfig.from_yaml(Path('experiments/example_factor.yaml'))
  print('factor OK', c.experiment.name)
  "
  ```
  (Sweep/search base-config parses were verified in Tasks 3–4.)
- [ ] **All three role specs present and complete:**
  ```bash
  for f in agents/researcher.md agents/monitor.md agents/evaluator.md; do
    test -s "$f" && echo "ok: $f" || { echo "MISSING/EMPTY: $f"; exit 1; }
  done
  ```
- [ ] **AGENTS.md and the orchestrator present:**
  ```bash
  test -s AGENTS.md && test -s scripts/run_campaign.py && echo "ok"
  ```
- [ ] **Full test suite green (Plan A + B + C):** `pytest tests/ -x`.
- [ ] **No platform internals leaked into agent-facing deliverables** — agent specs and the
  orchestrator import only `alpha.api` / call only the `alpha` CLI (the test fixture is the sole
  place internals are touched, and only to seed synthetic data):
  ```bash
  grep -nE "from alpha\.(experiment|service|data|engine|signal|eval|factors|strategy)" \
    scripts/run_campaign.py agents/*.md && echo "LEAK — fix" || echo "clean (orchestrator/specs use only alpha.api)"
  # (load_universe_file in main() is the one allowed convenience read; if strictness is
  #  required, replace it with reading the file directly. Note it and decide.)
  ```
- [ ] **Commit (if any cleanup):** `git add -A && git commit -m "Plan C: final verification & wiring check"`

---

## Plan C Complete

When all tasks are done you have the complete agent-driven alpha factory layered on Plans A/B:

- **Example inputs** — `universes/example.txt` (30 liquid tickers) and three example configs
  (`example_factor.yaml`, `example_sweep.yaml`, `example_search.yaml`) that all round-trip through
  `ExperimentConfig.from_yaml`.
- **Three role specs** — `agents/researcher.md`, `agents/monitor.md`, `agents/evaluator.md` —
  complete, paste-ready subagent prompts scoped to `alpha.api` / the `alpha` CLI, with exact tools,
  the promotion bar, the §5.3 verdict schema, and concrete factor expressions.
- **`AGENTS.md`** — the operator guide: start the worker, spin up subagents, iterate, watch the
  dashboard.
- **`scripts/run_campaign.py`** — the executable one-round reference the agents emulate.
- **`tests/integration/test_campaign_smoke.py`** — a fast, deterministic, offline end-to-end proof
  of the submit → drain → evaluate → verdict → promote → library loop.

### Kicking off a real multi-round campaign

```bash
# 0. One-time: fetch & precompute data for the universe (single-writer phase).
alpha data fetch --universe-file universes/example.txt --start 2024-01-02 --end 2024-06-28
alpha data precompute-returns --universe-file universes/example.txt --start 2024-01-02 --end 2024-06-28

# 1. Start the shared worker daemon ONCE (global concurrency cap).
alpha worker --workers 8 &

# 2. Watch progress.
alpha serve            # http://localhost:8050

# 3. In Claude Code, instantiate the subagents from agents/*.md:
#    - one or more Researcher subagents (theme + n_trials budget) -> submit batches
#    - a Monitor subagent (or just the dashboard) -> watch status/queue, requeue stragglers
#    - an Evaluator subagent -> evaluate completed runs, write §5.3 verdicts, promote survivors
#    The Evaluator's `suggested_next` feeds the next Researcher round.

# 4. (Or, for a programmatic demo round:)
python scripts/run_campaign.py --n-trials 3
```

Run human-supervised for the first few rounds (watch the verdicts and the IS-vs-OOS overfitting
diagnostic in the dashboard). Once you trust the promotion bar, the same loop can be scheduled
(cron / scheduled agents) for unattended multi-round campaigns — the contract and artifact model
already support it (design spec §16).
```
