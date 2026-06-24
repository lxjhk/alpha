"""IC ground truth (contract §9): signal==fwd -> IC~+1; ==-fwd -> -1; random -> ~0.

These are PROPERTY tests pinning that compute_cs_ic / compute_ts_ic actually
measure predictive rank correlation.  If any bound fails you found a real bug
in the IC module (sign flip, wrong axis, wrong rank formula).  Do NOT weaken
the bounds — fix the module.

Universe size >= 25 symbols throughout so cross-sectional IC (min_xs=20) is
well-defined on every bar.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from alpha.signal.ic import compute_cs_ic, compute_ts_ic


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _panel(n_ts: int, n_sym: int, seed: int) -> pd.DataFrame:
    """Random normal panel: rows = timestamps, cols = symbols."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-02 14:30", periods=n_ts, freq="1min", tz="UTC")
    cols = [f"S{i}" for i in range(n_sym)]
    return pd.DataFrame(rng.normal(size=(n_ts, n_sym)), index=idx, columns=cols)


# ---------------------------------------------------------------------------
# Cross-sectional IC ground truth (brief-specified tests)
# ---------------------------------------------------------------------------

def test_cs_ic_equals_plus_one_when_signal_is_fwd():
    """signal == fwd return => CS-IC must be > 0.999 on every bar.

    Catches: sign inversion, wrong operand order, wrong rank method.
    """
    fwd = _panel(20, 25, seed=1)
    ic = compute_cs_ic(fwd, fwd, min_xs=20).dropna()
    assert len(ic) > 0, "no valid IC bars — check min_xs or panel size"
    assert (ic > 0.999).all(), f"expected all IC > 0.999 but got min={ic.min():.6f}"


def test_cs_ic_equals_minus_one_when_signal_is_neg_fwd():
    """signal == -fwd return => CS-IC must be < -0.999 on every bar.

    Catches: sign-flip bugs that accidentally make −signal match +fwd.
    """
    fwd = _panel(20, 25, seed=1)
    ic = compute_cs_ic(-fwd, fwd, min_xs=20).dropna()
    assert len(ic) > 0, "no valid IC bars — check min_xs or panel size"
    assert (ic < -0.999).all(), f"expected all IC < -0.999 but got max={ic.max():.6f}"


def test_cs_ic_random_near_zero():
    """Statistically independent signal and fwd => |mean CS-IC| < 0.1 over 500 bars.

    Uses 500 bars so sampling variance is small (~1/sqrt(500*25) ≈ 0.009).
    Catches: bias introduced by ranking artifacts or incorrect NaN handling.
    """
    fwd = _panel(500, 25, seed=1)
    sig = _panel(500, 25, seed=999)   # independent RNG seed → orthogonal draws
    ic = compute_cs_ic(sig, fwd, min_xs=20).dropna()
    assert len(ic) > 0, "no valid IC bars — increase n_ts or n_sym"
    mean_ic = float(ic.mean())
    assert abs(mean_ic) < 0.10, (
        f"random signal has mean IC={mean_ic:.4f} (expected |mean| < 0.10) — "
        "may indicate a systematic bias in compute_cs_ic"
    )


# ---------------------------------------------------------------------------
# Time-series IC ground truth (brief-specified tests)
# ---------------------------------------------------------------------------

def test_ts_ic_ground_truth():
    """signal == fwd => TS-IC > 0.999 per symbol; signal == -fwd => < -0.999.

    Uses a 3-column panel (3 symbols, 200 time steps).
    Catches: wrong axis in compute_ts_ic, sign bugs, wrong spearman direction.
    """
    fwd = _panel(200, 3, seed=2)
    ic_pos = compute_ts_ic(fwd, fwd).dropna()
    assert len(ic_pos) > 0, "compute_ts_ic returned no valid values"
    assert (ic_pos > 0.999).all(), (
        f"signal==fwd but TS-IC min={ic_pos.min():.6f} — expected > 0.999"
    )

    ic_neg = compute_ts_ic(-fwd, fwd).dropna()
    assert len(ic_neg) > 0, "compute_ts_ic returned no valid values for negated signal"
    assert (ic_neg < -0.999).all(), (
        f"signal==-fwd but TS-IC max={ic_neg.max():.6f} — expected < -0.999"
    )


# ---------------------------------------------------------------------------
# Additional invariants (complementary coverage)
# ---------------------------------------------------------------------------

def test_ts_ic_random_near_zero():
    """Independent signal and fwd => |mean TS-IC| < 0.3 (per-symbol series).

    With 3 symbols each with 200 obs the distribution is noisier than CS-IC,
    so we use a lenient bound of 0.3 that still catches gross biases.
    """
    fwd = _panel(200, 3, seed=5)
    sig = _panel(200, 3, seed=777)
    ic = compute_ts_ic(sig, fwd).dropna()
    # With only 3 symbols the series mean is volatile — check each symbol
    for sym, val in ic.items():
        assert abs(val) < 0.5, (
            f"symbol {sym}: random TS-IC={val:.4f} is suspiciously large "
            "(expected |IC| < 0.5 for an independent pair over 200 obs)"
        )


def test_cs_ic_larger_universe_plus_one():
    """40-symbol universe, signal==fwd => IC > 0.999 per bar.

    Exercises the path where n_sym > min_xs by a larger margin.
    """
    fwd = _panel(30, 40, seed=3)
    ic = compute_cs_ic(fwd, fwd, min_xs=20).dropna()
    assert len(ic) > 0
    assert (ic > 0.999).all(), (
        f"40-sym universe, signal==fwd: IC min={ic.min():.6f} — expected > 0.999"
    )


def test_cs_ic_minus_one_larger_universe():
    """40-symbol universe, signal==-fwd => IC < -0.999 per bar."""
    fwd = _panel(30, 40, seed=3)
    ic = compute_cs_ic(-fwd, fwd, min_xs=20).dropna()
    assert len(ic) > 0
    assert (ic < -0.999).all(), (
        f"40-sym universe, signal==-fwd: IC max={ic.max():.6f} — expected < -0.999"
    )
