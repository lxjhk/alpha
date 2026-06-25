"""Correctness invariant §9: reproducibility.

Same ExperimentConfig (same seed) + same data ⇒ byte-identical metrics.json.

How it catches nondeterminism
-------------------------------
* If the runner serialises metrics with an unstable key order (e.g. plain
  ``json.dumps(metrics)`` whose insertion order varies by Python version or dict
  merge), the two files will differ byte-for-byte and the assertion fails.
* If any metric is computed from an unseeded global RNG (e.g. ``np.random``
  instead of ``np.random.default_rng(seed)``), the float values will differ
  between runs and the assertion fails.
* The FactorStrategy used here (ts_zscore of momentum) is deterministic from
  the data alone — no hidden randomness.  A non-deterministic variant (e.g. an
  MLStrategy that ignores the seed) would produce different metrics and fail.

Note: metrics.json intentionally does NOT contain the experiment id or
timestamps (those live in meta.json), so byte comparison is fair.
"""
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from alpha.experiment.config import ExperimentConfig
from alpha.experiment.runner import ExperimentRunner


# ---------------------------------------------------------------------------
# Fake feed helpers (same pattern as tests/experiment/test_runner.py)
# ---------------------------------------------------------------------------

class _FakeFeed:
    def __init__(self, bars, fwd):
        self._bars, self._fwd = bars, fwd

    def get_universe(self, symbols, start, end, min_adv_usd=10_000_000):
        return {s: self._bars[s] for s in symbols if s in self._bars}

    @property
    def fwd_store(self):
        outer = self

        class _S:
            def get_panel(self, symbols, start, end, horizon):
                return outer._fwd[horizon][symbols]

        return _S()


def _fixed_universe():
    """Build a deterministic bars + forward-returns universe.

    Uses a fixed seed so both test runs get byte-for-byte identical data,
    isolating the reproducibility check to the runner itself.
    """
    symbols = [f"S{i}" for i in range(25)]
    idx = pd.date_range("2024-01-02 09:30", periods=120, freq="1min", tz="UTC")
    rng = np.random.default_rng(123)  # fixed -> same data both runs
    bars, fwd = {}, {h: pd.DataFrame(index=idx, columns=symbols, dtype=float) for h in [1, 5]}
    for s in symbols:
        close = 100 + np.cumsum(rng.normal(0, 0.1, 120))
        bars[s] = pd.DataFrame(
            {
                "open": close,
                "high": close + 0.1,
                "low": close - 0.1,
                "close": close,
                "volume": rng.integers(1_000_00, 1_000_000, 120).astype(float),
            },
            index=idx,
        )
        for h in [1, 5]:
            fwd[h][s] = bars[s]["close"].pct_change(h).shift(-h)
    return symbols, bars, fwd


def _cfg(symbols) -> ExperimentConfig:
    return ExperimentConfig.model_validate(
        {
            "experiment": {
                "name": "repro",
                "universe": symbols,
                "start_date": date(2024, 1, 2),
                "end_date": date(2024, 1, 3),
                "seed": 42,
            },
            "strategy": {
                "class": "FactorStrategy",
                "params": {"expr": "ts_zscore(-returns(close,5),20)"},
            },
            "eval": {"ic_mode": "cross_sectional", "horizons": [1, 5]},
        }
    )


# ---------------------------------------------------------------------------
# Test
# ---------------------------------------------------------------------------

def test_same_config_seed_data_gives_byte_identical_metrics(tmp_path: Path):
    """Running the same ExperimentConfig twice on the same data must produce
    byte-identical metrics.json files.

    Regression guard: a nondeterministic runner (e.g. unsorted JSON keys or
    an unseeded RNG in a strategy) would cause the two byte strings to differ
    and this assertion would fail — surfacing the bug rather than hiding it.
    """
    symbols, bars, fwd = _fixed_universe()
    cfg = _cfg(symbols)

    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"

    # Run A
    eid_a = ExperimentRunner(_FakeFeed(bars, fwd), dir_a).run(cfg, n_trials=4)

    # Run B — fresh _fixed_universe() call so we verify same-seed -> same data,
    # but uses a separate FakeFeed instance (no shared mutable state).
    symbols2, bars2, fwd2 = _fixed_universe()
    eid_b = ExperimentRunner(_FakeFeed(bars2, fwd2), dir_b).run(cfg, n_trials=4)

    # ── byte-identical metrics ────────────────────────────────────────────────
    bytes_a = (dir_a / eid_a / "metrics.json").read_bytes()
    bytes_b = (dir_b / eid_b / "metrics.json").read_bytes()
    assert bytes_a == bytes_b, (
        "metrics.json differs between two runs of the same config+seed+data — "
        "nondeterminism detected.  Diff (first 500 chars):\n"
        f"  run A: {bytes_a[:500]}\n"
        f"  run B: {bytes_b[:500]}"
    )

    # ── same data must produce the same data_hash ─────────────────────────────
    import json as _json
    meta_a = _json.loads((dir_a / eid_a / "meta.json").read_bytes())
    meta_b = _json.loads((dir_b / eid_b / "meta.json").read_bytes())
    assert meta_a["data_hash"] == meta_b["data_hash"], (
        f"data_hash differs: {meta_a['data_hash']!r} vs {meta_b['data_hash']!r}"
    )
