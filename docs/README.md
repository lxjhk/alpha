# Documentation Index

| Document | Description |
|---|---|
| [`../README.md`](../README.md) | Repo front door: what it is, install, quickstart CLI workflow, agent-driven research overview, repo layout |
| [`ARCHITECTURE.md`](ARCHITECTURE.md) | AS-BUILT architecture: module map, end-to-end data flow diagram, storage model, concurrency model, signal-research workflow, honest evaluation, Massive API integration, agent layer |
| [`BACKLOG.md`](BACKLOG.md) | Build status (four merged milestones, 358 tests), open items by priority including the CRITICAL DataCache non-trading-day bug |
| [`superpowers/specs/2026-06-24-alpha-platform-design.md`](superpowers/specs/2026-06-24-alpha-platform-design.md) | v2 design spec — goals, architecture intent, storage model rationale, agent-driven design philosophy |
| [`superpowers/specs/2026-06-24-alpha-interfaces.md`](superpowers/specs/2026-06-24-alpha-interfaces.md) | Interface contract — exhaustive function signatures (§4.8), artifact schema (§2), metric keys (§2.1), concurrency rules (§7), verdict schema (§5.3) |
| [`superpowers/plans/2026-06-24-alpha-foundation.md`](superpowers/plans/2026-06-24-alpha-foundation.md) | Plan A implementation plan — data layer, factor library, vectorized engine, strategies, signal IC, eval/OOS |
| [`superpowers/plans/2026-06-24-alpha-platform.md`](superpowers/plans/2026-06-24-alpha-platform.md) | Plan B implementation plan — config, artifact store, Executor + worker/queue service, runner, sweep/search, dashboard, CLI, agent SDK |
| [`superpowers/plans/2026-06-24-alpha-agents.md`](superpowers/plans/2026-06-24-alpha-agents.md) | Plan C implementation plan — researcher/monitor/evaluator role specs, example configs, run_campaign.py, end-to-end smoke test |
| [`../AGENTS.md`](../AGENTS.md) | Operator guide for agent-driven campaigns: one-time data setup, starting the worker daemon, watching the dashboard, the researcher → monitor → evaluator loop |
| [`../agents/researcher.md`](../agents/researcher.md) | Researcher subagent role spec: proposes factor expressions, calls submit, dedup against library, trial-budget guardrails |
| [`../agents/monitor.md`](../agents/monitor.md) | Monitor subagent role spec: polls status/results, flags stale jobs, read-only |
| [`../agents/evaluator.md`](../agents/evaluator.md) | Evaluator subagent role spec: promotion bar thresholds, verdict schema, suggested_next heuristics |
