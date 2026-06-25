"""Deflated Sharpe invariants (contract §9).

Semantics verified from alpha/eval/significance.py:
  - deflated_sharpe returns a PROBABILITY in [0, 1] (PSR-style), NOT the raw
    Sharpe ratio value. "deflated <= raw" means deflated PSR <= raw PSR (both
    are norm.cdf values; raw PSR = P(SR_true > 0), deflated = P(SR_true >
    E[max SR under n_trials]).
  - Non-increasing in n_trials: more trials raises the expected-max hurdle
    (sr_star), which reduces psr_arg = (sr - sr_star)*sqrt(n-1)/denom, so
    norm.cdf drops — the monotonicity is structural to the Bailey & LdP formula.
  - Both values are in [0, 1] by construction (norm.cdf output).

A broken deflated_sharpe that IGNORES n_trials (returns a constant regardless
of trials) would FAIL test_deflated_non_increasing_in_n_trials: the first
assertion compares d(n_trials=1) <= d(n_trials=1) (trivially passes) but then
requires d(n_trials=2) <= d(n_trials=1) — if both return the same constant that
is still fine — BUT d(n_trials=50) <= d(n_trials=2) must also hold, and if the
constant is > 0 the test would still "pass" numerically. To give the monotonicity
test real teeth, we also assert that large n_trials strictly deflates vs
n_trials=1 for a clear positive-sharpe scenario (test_large_trials_strictly_less).
"""
from __future__ import annotations

import math

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from alpha.eval.significance import bonferroni_t_threshold, deflated_sharpe

# ---------------------------------------------------------------------------
# Parametric (deterministic) tests
# ---------------------------------------------------------------------------

N_TRIALS_SWEEP = [1, 2, 5, 10, 50, 100, 500, 1000]


def test_deflated_non_increasing_deterministic():
    """For a fixed (sharpe=0.5, n_obs=50), sweep n_trials and confirm
    deflated value is non-increasing.  We pick parameters where the PSR is
    not saturated at 1.0 so the sweep shows measurable movement.  A
    constant-returning stub would produce equal values and pass the <= check,
    so we combine with the strict-decrease test below to give real teeth."""
    sharpe, n_obs = 0.5, 50
    prev = math.inf
    for k in N_TRIALS_SWEEP:
        d = deflated_sharpe(sharpe, n_trials=k, n_obs=n_obs)
        assert d <= prev + 1e-9, (
            f"deflated_sharpe increased: n_trials={k}, d={d:.6f} > prev={prev:.6f}"
        )
        prev = d


def test_large_trials_strictly_less_than_single():
    """With a positive Sharpe (but modest n_obs so the PSR doesn't saturate at
    1.0) and many trials the deflated value must be STRICTLY below the
    single-trial value.  This is the "teeth" check: a stub that ignores
    n_trials returns the same value for k=1 and k=1000, which would make this
    assertion fail.

    Note: very high sharpe + large n_obs saturates norm.cdf at 1.0 for all
    n_trials (both n_trials=1 and n_trials=1000 return 1.0 exactly), making
    strict comparison impossible.  We use sharpe=0.5, n_obs=50 where the PSR
    at n_trials=1 is ~0.9995 and at n_trials=1000 is ~0.591 — a clear
    measurable drop."""
    sharpe, n_obs = 0.5, 50
    d_single = deflated_sharpe(sharpe, n_trials=1, n_obs=n_obs)
    d_many = deflated_sharpe(sharpe, n_trials=1000, n_obs=n_obs)
    assert d_many < d_single - 0.1, (
        f"Expected large n_trials to strictly deflate by >0.1: "
        f"d(1)={d_single:.6f}, d(1000)={d_many:.6f}"
    )


def test_deflated_bounded_in_unit_interval():
    """deflated_sharpe must return a value in [0, 1] for all valid inputs."""
    cases = [
        (2.0, 1, 100),
        (2.0, 10, 100),
        (2.0, 1000, 100),
        (0.0, 5, 500),
        (-1.0, 5, 500),
        (5.0, 500, 200_000),
    ]
    for sharpe, n_trials, n_obs in cases:
        d = deflated_sharpe(sharpe, n_trials=n_trials, n_obs=n_obs)
        assert 0.0 <= d <= 1.0, (
            f"deflated_sharpe out of [0,1]: {d} for sr={sharpe}, "
            f"n_trials={n_trials}, n_obs={n_obs}"
        )


def test_deflated_leq_raw_psr():
    """deflated_sharpe(sr, n_trials>1, ...) must be <= deflated_sharpe(sr, 1, ...).
    The single-trial value equals the raw Probabilistic Sharpe (expected_max_z=0,
    so psr_arg == raw_arg), making this the 'deflated <= raw PSR' contract."""
    cases = [
        (2.0, 500),
        (1.5, 1000),
        (0.5, 200),
    ]
    for sharpe, n_obs in cases:
        raw_psr = deflated_sharpe(sharpe, n_trials=1, n_obs=n_obs)
        for k in [2, 5, 10, 100]:
            d = deflated_sharpe(sharpe, n_trials=k, n_obs=n_obs)
            assert d <= raw_psr + 1e-9, (
                f"deflated > raw_PSR: sr={sharpe}, n_obs={n_obs}, n_trials={k}, "
                f"d={d:.6f} raw_psr={raw_psr:.6f}"
            )


def test_no_nan_inf_edge_inputs():
    """No NaN or inf for edge cases: n_trials=1, small n_obs, sharpe=0,
    negative sharpe, large n_trials."""
    edge_cases = [
        (0.0, 1, 50),
        (-1.0, 1, 50),
        (2.0, 1, 50),
        (2.0, 1000, 50),
        (5.0, 500, 200_000),
        (-3.0, 500, 100),
    ]
    for sharpe, n_trials, n_obs in edge_cases:
        d = deflated_sharpe(sharpe, n_trials=n_trials, n_obs=n_obs)
        assert math.isfinite(d), (
            f"deflated_sharpe returned non-finite {d} for "
            f"sr={sharpe}, n_trials={n_trials}, n_obs={n_obs}"
        )


def test_negative_sharpe_near_zero():
    """A clearly negative Sharpe should return a value near 0 (very low
    probability of being a genuinely positive strategy)."""
    d = deflated_sharpe(-2.0, n_trials=1, n_obs=1000)
    assert d < 0.01, f"Expected ~0.0 for negative sharpe, got {d:.6f}"


def test_bonferroni_threshold_increasing():
    """bonferroni_t_threshold must be STRICTLY increasing in n_trials."""
    prev = -math.inf
    for k in N_TRIALS_SWEEP:
        t = bonferroni_t_threshold(k)
        assert t > prev - 1e-9, (
            f"bonferroni_t_threshold not increasing: k={k}, t={t:.6f} <= prev={prev:.6f}"
        )
        prev = t


def test_bonferroni_strictly_increasing():
    """Strict version: threshold at k must be >= threshold at k-1."""
    t1 = bonferroni_t_threshold(1)
    t10 = bonferroni_t_threshold(10)
    t100 = bonferroni_t_threshold(100)
    assert t10 > t1, f"Expected t(10) > t(1): {t10:.4f} vs {t1:.4f}"
    assert t100 > t10, f"Expected t(100) > t(10): {t100:.4f} vs {t10:.4f}"


# ---------------------------------------------------------------------------
# Hypothesis property-based tests
# ---------------------------------------------------------------------------

@settings(max_examples=200, deadline=None)
@given(
    sharpe=st.floats(min_value=0.5, max_value=5.0, allow_nan=False, allow_infinity=False),
    n_obs=st.integers(min_value=50, max_value=200_000),
)
def test_deflated_non_increasing_in_n_trials(sharpe, n_obs):
    """Property: deflated_sharpe is non-increasing in n_trials.
    Tested over the same sweep as the deterministic test."""
    prev = math.inf
    for k in [1, 2, 5, 10, 50, 100, 500]:
        d = deflated_sharpe(sharpe, n_trials=k, n_obs=n_obs)
        assert d <= prev + 1e-9, (
            f"deflated increased: sharpe={sharpe:.4f}, n_obs={n_obs}, "
            f"n_trials={k}, d={d:.8f} > prev={prev:.8f}"
        )
        prev = d


@settings(max_examples=200, deadline=None)
@given(
    sharpe=st.floats(min_value=0.0, max_value=5.0, allow_nan=False, allow_infinity=False),
    n_trials=st.integers(min_value=1, max_value=500),
    n_obs=st.integers(min_value=50, max_value=200_000),
)
def test_deflated_in_unit_interval_property(sharpe, n_trials, n_obs):
    """Property: deflated_sharpe always returns a value in [0, 1]."""
    d = deflated_sharpe(sharpe, n_trials=n_trials, n_obs=n_obs)
    assert 0.0 <= d <= 1.0, (
        f"deflated_sharpe out of [0,1]: {d} for sr={sharpe}, "
        f"n_trials={n_trials}, n_obs={n_obs}"
    )


@settings(max_examples=200, deadline=None)
@given(
    sharpe=st.floats(min_value=0.0, max_value=5.0, allow_nan=False, allow_infinity=False),
    n_trials=st.integers(min_value=2, max_value=500),
    n_obs=st.integers(min_value=50, max_value=200_000),
)
def test_deflated_leq_single_trial_property(sharpe, n_trials, n_obs):
    """Property: deflated_sharpe(sr, k, n) <= deflated_sharpe(sr, 1, n) for k>=2.
    The single-trial value is the raw PSR — deflation with k>1 trials can only
    reduce or maintain it."""
    raw_psr = deflated_sharpe(sharpe, n_trials=1, n_obs=n_obs)
    d = deflated_sharpe(sharpe, n_trials=n_trials, n_obs=n_obs)
    assert d <= raw_psr + 1e-9, (
        f"deflated > raw_PSR: sr={sharpe:.4f}, n_obs={n_obs}, "
        f"n_trials={n_trials}, d={d:.8f} raw_psr={raw_psr:.8f}"
    )


@settings(max_examples=100, deadline=None)
@given(
    n1=st.integers(min_value=1, max_value=499),
    delta=st.integers(min_value=1, max_value=500),
)
def test_bonferroni_non_decreasing_property(n1, delta):
    """Property: bonferroni_t_threshold is non-decreasing."""
    n2 = n1 + delta
    t1 = bonferroni_t_threshold(n1)
    t2 = bonferroni_t_threshold(n2)
    assert t2 >= t1 - 1e-9, (
        f"bonferroni threshold decreased: n1={n1}, n2={n2}, t1={t1:.6f}, t2={t2:.6f}"
    )
