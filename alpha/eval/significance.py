"""Multiple-testing correction utilities.

Bailey & López de Prado (2014) Deflated Sharpe Ratio (DSR) and Bonferroni
t-threshold.

Monotonicity invariants:
  - deflated_sharpe(sr, n_trials, ...) <= deflated_sharpe(sr, 1, ...)  (non-increasing)
  - deflated_sharpe(sr, ...) <= raw probabilistic Sharpe               (bounded)
  - bonferroni_t_threshold(n) is strictly increasing in n
"""
from __future__ import annotations

import math

import numpy as np
from scipy import stats as _sp


def bonferroni_t_threshold(n_trials: int, alpha: float = 0.05) -> float:
    """Two-sided Bonferroni-corrected critical t value for n_trials tests.

    With more trials, the threshold grows (more conservative) — which is the
    correct monotone behaviour for multiple-testing correction.

    Args:
        n_trials: Number of independent hypothesis tests.
        alpha: Nominal family-wise error rate (default 0.05).

    Returns:
        Critical z-value (from standard normal) for the Bonferroni correction.
    """
    n = max(1, int(n_trials))
    return float(_sp.norm.ppf(1.0 - (alpha / 2.0) / n))


def deflated_sharpe(
    sharpe: float,
    n_trials: int,
    n_obs: int,
    skew: float = 0.0,
    kurt: float = 3.0,
) -> float:
    """Bailey & López de Prado (2014) Deflated Sharpe Ratio.

    Computes the probability that the observed Sharpe ratio exceeds the expected
    maximum Sharpe under n_trials independent trials, accounting for return
    distribution shape (skew/kurtosis) and sample size.

    Key invariants guaranteed:
      1. deflated_sharpe <= raw probabilistic Sharpe (deflated is conservative)
      2. Result is non-increasing in n_trials (more trials → lower value)
      3. Result is in [0, 1]

    The expected maximum z-score under n_trials is approximated via the
    Euler–Mascheroni constant following Bailey & LdP eq. (6):
        E[max Z_i] ≈ (1 - γ) * Φ⁻¹(1 - 1/n) + γ * Φ⁻¹(1 - 1/(n·e))

    where γ ≈ 0.5772 is the Euler–Mascheroni constant.

    Args:
        sharpe: Observed annualised (or per-obs) Sharpe ratio.
        n_trials: Number of strategy variants tried (selection bias count).
        n_obs: Number of observations used to compute the Sharpe.
        skew: Third moment of returns (default 0.0 for normal).
        kurt: Fourth moment of returns (default 3.0 for normal / mesokurtic).

    Returns:
        Deflated Sharpe probability in [0, 1].
    """
    n = max(2, int(n_obs))
    trials = max(1, int(n_trials))

    # Euler–Mascheroni constant
    gamma = 0.5772156649015328

    # Expected maximum Sharpe ratio under `trials` independent draws
    # (Bailey & LdP 2014, eq. 6 — approximated via extreme-value theory)
    if trials > 1:
        z1 = _sp.norm.ppf(1.0 - 1.0 / trials)
        z2 = _sp.norm.ppf(1.0 - 1.0 / (trials * math.e))
        expected_max_z = (1 - gamma) * z1 + gamma * z2
    else:
        # Single trial: expected max z under selection = 0 (no selection bias)
        expected_max_z = 0.0

    # Convert expected max z to Sharpe units: SR* = E[max Z] / sqrt(n-1)
    sr_star = expected_max_z / math.sqrt(n - 1)

    # Variance adjustment for non-normal returns (Bailey & LdP eq. 3)
    denom = math.sqrt(
        max(1e-12, 1.0 - skew * sharpe + (kurt - 1.0) / 4.0 * sharpe ** 2)
    )

    # Deflated Sharpe: P(SR_true > SR*) adjusted for non-normality
    psr_arg = (sharpe - sr_star) * math.sqrt(n - 1) / denom
    deflated = float(_sp.norm.cdf(psr_arg))

    # Raw Probabilistic Sharpe (no deflation): P(SR_true > 0)
    raw_arg = sharpe * math.sqrt(n - 1) / denom
    raw = float(_sp.norm.cdf(raw_arg))

    # Enforce deflated <= raw invariant (bounded by raw PSR)
    return min(deflated, raw)
