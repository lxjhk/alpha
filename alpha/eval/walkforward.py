"""Walk-forward harness: rolling train/test windows with strict no-leakage.

For each window:
  1. Take a TRAIN slice of `train_bars` bars.
  2. Call strategy_factory() to get a FRESH MLStrategy instance.
  3. fit(train_slice) — model sees only this window's training bars.
  4. predict(test_slice) — predict the NEXT `test_bars` bars.
  5. Advance by `step`.

Stitch the per-window test predictions into one ts×symbol panel covering ONLY
the OOS (test) regions. Training bars are NEVER included in the output.

No-leakage invariant: the model fitted in window k is trained ONLY on bars
[start, start+train_bars) and predicts ONLY on bars [start+train_bars,
start+train_bars+test_bars). These ranges never overlap.
"""
from __future__ import annotations

from typing import Callable

import pandas as pd

from alpha.strategy.ml_strategy import MLStrategy


def _slice_bars(bars: dict[str, pd.DataFrame], lo: int, hi: int) -> dict[str, pd.DataFrame]:
    """Return iloc[lo:hi] slice of each symbol's DataFrame."""
    return {s: df.iloc[lo:hi] for s, df in bars.items()}


def walk_forward(
    strategy_factory: Callable[[], MLStrategy],
    bars: dict[str, pd.DataFrame],
    train_bars: int,
    test_bars: int,
    step: int,
) -> pd.DataFrame:
    """Execute walk-forward evaluation over rolling train/test windows.

    Args:
        strategy_factory: Callable that returns a fresh MLStrategy each call.
        bars: Mapping of symbol -> OHLCV DataFrame, all sharing the same index.
        train_bars: Number of bars in each training window.
        test_bars: Number of bars in each test (prediction) window.
        step: Number of bars to advance the window start each iteration.

    Returns:
        DataFrame (timestamps × symbols) of stitched OOS predictions.
        Contains ONLY test-window predictions — no training bars ever appear.
        If the same timestamp appears in multiple windows (when step < test_bars),
        the first window's prediction is kept.
    """
    if not bars:
        return pd.DataFrame()

    first = next(iter(bars.values()))
    n = len(first)
    pieces: list[pd.DataFrame] = []

    start = 0
    while start + train_bars + test_bars <= n:
        train_lo = start
        train_hi = start + train_bars
        test_lo = train_hi
        test_hi = train_hi + test_bars

        # Fresh strategy per window — no state bleeds between windows
        strat = strategy_factory()
        strat.fit(_slice_bars(bars, train_lo, train_hi))

        # Predict on test slice ONLY — model was never shown these bars
        pred = strat.predict(_slice_bars(bars, test_lo, test_hi))
        pieces.append(pred)

        start += step

    if not pieces:
        idx = pd.DatetimeIndex([], tz="UTC", name="timestamp")
        return pd.DataFrame(index=idx, columns=list(bars.keys()), dtype=float)

    stitched = pd.concat(pieces)
    # When step < test_bars, windows overlap: keep first prediction for each ts
    stitched = stitched[~stitched.index.duplicated(keep="first")].sort_index()
    return stitched
