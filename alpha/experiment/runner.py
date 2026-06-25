"""ExperimentRunner — end-to-end experiment lifecycle.

Writes ONLY its own results/<id>/ dir. Uses the feed READ-ONLY.
Produces every metric an experiment reports (IS/OOS/full suffixed keys,
deflated_sharpe, ic_decay_h<H> scalars) and writes all artifacts.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from alpha.analytics.metrics import compute_metrics
from alpha.engine.backtest import BacktestEngine
from alpha.eval.significance import deflated_sharpe
from alpha.eval.split import split_is_oos
from alpha.eval.walkforward import walk_forward
from alpha.experiment.config import ExperimentConfig
from alpha.experiment.store import ResultStore
from alpha.factors.strategy import FactorStrategy
from alpha.signal.ic import compute_ic, compute_ic_stats
from alpha.signal.quantile import compute_quantile_returns
from alpha.strategy import REGISTRY
from alpha.strategy.ml_strategy import MLStrategy


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _code_version() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=5,
        )
        v = out.stdout.strip()
        return v if v else "unknown"
    except Exception:
        return "unknown"


def _data_hash(symbols: list[str], start, end, bars: dict[str, pd.DataFrame]) -> str:
    parts = ["|".join(sorted(symbols)), str(start), str(end)]
    for s in sorted(bars):
        parts.append(f"{s}:{len(bars[s])}")
    return hashlib.md5("||".join(parts).encode()).hexdigest()


class ExperimentRunner:
    """One experiment, end to end. Writes ONLY its own results/<id>/ dir."""

    def __init__(self, feed, results_dir: Path):
        self.feed = feed
        self.results_dir = Path(results_dir)
        self.store = ResultStore(self.results_dir)

    def run(
        self,
        config: ExperimentConfig,
        experiment_id: str | None = None,
        n_trials: int = 1,
    ) -> str:
        """Execute the full experiment lifecycle.

        Returns the experiment id (the subdirectory name under results_dir) on
        success. On ANY exception: stamps meta status="failed" + error, then
        RE-RAISES (contract §4.3) so the queue/sweep can detect crashed
        experiments. The meta.json on disk records the failure either way.
        """
        # ── 1. Ensure experiment dir + pending meta.json exist ───────────────
        if experiment_id is None:
            eid = self.store.init_experiment(config)
        else:
            eid = experiment_id
            if not (self.results_dir / eid / "meta.json").exists():
                self.store.init_experiment(config, experiment_id=eid)

        d = self.results_dir / eid

        meta = self.store.get_meta(eid)
        meta["n_trials"] = n_trials
        meta["seed"] = config.experiment.seed
        meta["code_version"] = _code_version()

        try:
            # ── 2. Set status = running ───────────────────────────────────────
            meta["status"] = "running"
            meta["started_at"] = _now()
            (d / "meta.json").write_text(json.dumps(meta, indent=2))

            # ── 3. Load bars (read-only) ──────────────────────────────────────
            symbols = config.resolved_universe()
            start, end = config.experiment.start_date, config.experiment.end_date
            bars = self.feed.get_universe(
                symbols, start, end, config.universe_filter.min_adv_usd
            )
            if not bars:
                raise RuntimeError(
                    "No bars available for the configured universe. "
                    "Run `alpha data fetch` to populate the data store."
                )
            meta["data_hash"] = _data_hash(symbols, start, end, bars)
            present = list(bars.keys())

            # ── 4. Build signals ──────────────────────────────────────────────
            cls_name = config.strategy.class_name
            if cls_name == "FactorStrategy":
                strat = FactorStrategy(params=config.strategy.params)
            else:
                strat = REGISTRY[cls_name](params=config.strategy.params)

            # Walk-forward if eval.walk_forward is set OR the strategy is an
            # MLStrategy (which must NEVER be evaluated in-sample).
            use_wf = (config.eval.walk_forward is not None) or isinstance(strat, MLStrategy)
            if use_wf:
                wf = config.eval.walk_forward
                if wf is None:
                    # MLStrategy with no walk_forward config — cannot evaluate.
                    raise ValueError(
                        f"Strategy {cls_name!r} is an MLStrategy and must be "
                        "evaluated via walk-forward, but no `eval.walk_forward` "
                        "config (train_bars/test_bars/step) was provided. Add an "
                        "`eval.walk_forward` block to the experiment config."
                    )
                signals = walk_forward(
                    lambda: REGISTRY[cls_name](params=config.strategy.params),
                    bars,
                    wf.train_bars,
                    wf.test_bars,
                    wf.step,
                )
            else:
                signals = strat.generate_signals(bars)

            # ── 5. IS / OOS split ─────────────────────────────────────────────
            split = split_is_oos(signals.index, config.experiment.oos_split_date)
            is_split = config.experiment.oos_split_date is not None

            # ── 6. Forward returns for primary horizon ────────────────────────
            horizon = config.eval.horizons[0]
            fwd = self.feed.fwd_store.get_panel(present, start, end, horizon)
            fwd = fwd.reindex(index=signals.index, columns=signals.columns)

            # mode_used is determined once on the full panel so artifact schema and
            # all per-split keys agree on the IC convention (CS vs TS).
            _, mode_used = compute_ic(signals, fwd, mode=config.eval.ic_mode)

            # ── 7. Quantile returns (full period) ─────────────────────────────
            quant = compute_quantile_returns(signals, fwd)

            metrics: dict = {"ic_mode_used": mode_used, "n_trials": float(n_trials)}

            # ── 8. Backtest ───────────────────────────────────────────────────
            engine = BacktestEngine(
                position_sizing=config.portfolio.position_sizing,
                max_positions=config.portfolio.max_positions,
                rebalance_freq=config.portfolio.rebalance_freq,
                initial_capital=config.portfolio.initial_capital,
                commission_bps=config.costs.commission_bps,
                slippage_bps=config.costs.slippage_bps,
            )
            bt = engine.run(signals, bars)
            equity = bt.equity_curve

            # ── 9. Per-split metrics (IC + portfolio) ─────────────────────────
            splits = (
                [("is", split.is_mask), ("oos", split.oos_mask)]
                if is_split
                else [("full", pd.Series(True, index=equity.index))]
            )
            ref_sharpe = 0.0
            ref_nobs = 0
            for split_name, mask in splits:
                # Time-mask over the bar timestamps, used to slice signals/fwd
                # INPUTS for this split. We recompute IC per split from sliced
                # inputs (correct for BOTH cross_sectional and time_series modes)
                # rather than masking a precomputed full-period IC series.
                ts_mask = mask.reindex(signals.index).fillna(False)
                sig_slice = signals[ts_mask.values]
                fwd_slice = fwd.reindex(index=sig_slice.index)

                # Portfolio metrics (no suffix yet). Pass per-split trades whose
                # exit falls in this split window (empty until the engine logs).
                eq_mask = mask.reindex(equity.index).fillna(False)
                eq_seg = equity[eq_mask]
                seg_trades = [
                    t for t in bt.trades
                    if bool(eq_mask.get(t.exit_ts, False))
                ]
                pm = compute_metrics(eq_seg, trades=seg_trades)
                pm["turnover"] = float(bt.turnover.reindex(eq_seg.index).fillna(0.0).sum())
                for k, v in pm.items():
                    metrics[f"{k}_{split_name}"] = float(v)

                # IC stats from the sliced inputs (mode-correct for CS and TS).
                ic_split, _ = compute_ic(sig_slice, fwd_slice, mode=config.eval.ic_mode)
                stats = compute_ic_stats(ic_split)
                metrics[f"ic_mean_{split_name}"] = float(stats.mean_ic) if not _isnan(stats.mean_ic) else 0.0
                metrics[f"ic_std_{split_name}"] = float(stats.std_ic) if not _isnan(stats.std_ic) else 0.0
                metrics[f"ic_ir_{split_name}"] = float(stats.ir) if not _isnan(stats.ir) else 0.0
                metrics[f"ic_tstat_{split_name}"] = float(stats.t_stat) if not _isnan(stats.t_stat) else 0.0
                metrics[f"ic_pct_pos_{split_name}"] = float(stats.pct_positive) if not _isnan(stats.pct_positive) else 0.0
                metrics[f"ic_nobs_{split_name}"] = float(stats.n_obs)

                # Quantile spread for this split (spread is per-bar, time-indexed)
                q_mask = mask.reindex(quant.spread.index).fillna(False)
                q_seg = quant.spread[q_mask]
                metrics[f"qspread_{split_name}"] = float(q_seg.mean()) if len(q_seg) else 0.0

                # Track reference sharpe/nobs for deflated_sharpe
                if split_name in ("oos", "full"):
                    ref_sharpe = float(metrics[f"sharpe_{split_name}"])
                    ref_nobs = len(eq_seg)

            # ── 10. Deflated Sharpe ───────────────────────────────────────────
            metrics["deflated_sharpe"] = float(
                deflated_sharpe(ref_sharpe, n_trials=n_trials, n_obs=max(ref_nobs, 2))
            )

            # ── 11. IC decay scalars (one per configured horizon) ─────────────
            for h in config.eval.horizons:
                fwd_h = self.feed.fwd_store.get_panel(present, start, end, h)
                fwd_h = fwd_h.reindex(index=signals.index, columns=signals.columns)
                ic_h, _ = compute_ic(signals, fwd_h, mode=mode_used)
                ic_h_stats = compute_ic_stats(ic_h)
                metrics[f"ic_decay_h{h}"] = (
                    float(ic_h_stats.mean_ic) if not _isnan(ic_h_stats.mean_ic) else 0.0
                )

            # ── 12. Write artifacts ───────────────────────────────────────────
            (d / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True))

            # equity.parquet
            pd.DataFrame({"ts": equity.index, "nav": equity.values}).to_parquet(
                d / "equity.parquet", index=False
            )

            # positions.parquet (weights stacked)
            weights_df = bt.weights.stack().rename("weight").reset_index()
            weights_df.columns = ["ts", "symbol", "weight"]
            weights_df.to_parquet(d / "positions.parquet", index=False)

            # trades.parquet (empty list → empty DataFrame with correct columns)
            trades_df = pd.DataFrame(
                [
                    {
                        "symbol": t.symbol,
                        "entry_ts": t.entry_ts,
                        "exit_ts": t.exit_ts,
                        "side": t.side,
                        "qty": t.qty,
                        "entry_px": t.entry_px,
                        "exit_px": t.exit_px,
                        "pnl": t.pnl,
                        "return_pct": t.return_pct,
                    }
                    for t in bt.trades
                ]
            ) if bt.trades else pd.DataFrame(
                columns=["symbol", "entry_ts", "exit_ts", "side",
                         "qty", "entry_px", "exit_px", "pnl", "return_pct"]
            )
            trades_df.to_parquet(d / "trades.parquet", index=False)

            # ic_series.parquet — the dashboard's IC-time-series chart is a
            # CROSS-SECTIONAL concept (one IC per bar). For cross_sectional mode
            # store the FULL-period per-bar series as {ts, ic}; for time_series
            # mode (per-symbol IC, no time axis) write an EMPTY {ts, ic} frame so
            # the chart degrades gracefully rather than plotting symbol labels.
            if mode_used == "cross_sectional":
                ic_full, _ = compute_ic(signals, fwd, mode="cross_sectional")
                ic_df = pd.DataFrame({"ts": ic_full.index, "ic": ic_full.values})
            else:
                ic_df = pd.DataFrame(columns=["ts", "ic"])
            ic_df.to_parquet(d / "ic_series.parquet", index=False)

            # ── 13. Mark completed ────────────────────────────────────────────
            meta["status"] = "completed"
            meta["completed_at"] = _now()
            meta["error"] = None
            (d / "meta.json").write_text(json.dumps(meta, indent=2))

        except Exception as exc:
            # Crash-safe: always stamp failed + error message, then RE-RAISE
            # (contract §4.3) so the queue/sweep can see which experiments
            # crashed. Never leave status="running" on failure.
            meta["status"] = "failed"
            meta["completed_at"] = _now()
            meta["error"] = f"{type(exc).__name__}: {exc}"
            (d / "meta.json").write_text(json.dumps(meta, indent=2))
            raise

        return eid

    @staticmethod
    def _index(bars: dict[str, pd.DataFrame]) -> pd.DatetimeIndex:
        any_df = next(iter(bars.values()))
        return any_df.index


def _isnan(v) -> bool:
    """Return True if v is a float NaN (handles int, float, None gracefully)."""
    import math
    try:
        return math.isnan(v)
    except (TypeError, ValueError):
        return False
