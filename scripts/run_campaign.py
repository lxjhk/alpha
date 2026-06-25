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

    from pathlib import Path
    # stdlib read keeps run_campaign.py importing ONLY alpha.api + stdlib (orchestrator purity).
    universe = [
        s.strip()
        for s in Path(args.universe_file).read_text().splitlines()
        if s.strip() and not s.strip().startswith("#")
    ]

    run_round(
        candidates=_default_candidates()[: args.n_trials],
        universe=universe,
        start_date=args.start, end_date=args.end, oos_split_date=args.oos_split,
        n_trials=args.n_trials,
    )


if __name__ == "__main__":
    main()
