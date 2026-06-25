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
