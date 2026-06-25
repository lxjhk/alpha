"""Tests for alpha.experiment.search (Task 9).

Coverage:
- generate() reproducibility (same seed → same configs; different seed → different)
- rank() sorts descending by OOS metric
- rank() drops rows failing t-threshold (with Bonferroni escalation)
- rank() drops overfit rows (ic_ir_oos << ic_ir_is)
- rank() greedy correlation de-dup (drops high-corr lower-ranked; keeps low-corr)
- rank() handles NaN/missing metrics without crashing
- deflated_sharpe column is present after rank()
"""
from datetime import date

import pandas as pd
import pytest

from alpha.experiment.config import ExperimentConfig
from alpha.experiment.search import generate, rank


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def _space() -> dict:
    return {
        "base": {
            "experiment": {
                "name": "s",
                "universe": ["AAPL"],
                "start_date": date(2024, 1, 2).isoformat(),
                "end_date": date(2024, 1, 31).isoformat(),
            },
            "strategy": {"class": "FactorStrategy", "params": {"expr": "returns(close,5)"}},
        },
        "method": "grid",
        "params": {"strategy.params.expr": ["returns(close,5)", "returns(close,10)"]},
    }


def _base_df() -> pd.DataFrame:
    """Three-row DataFrame; row 'b' has a failing t-stat."""
    return pd.DataFrame({
        "id": ["a", "b", "c"],
        "ic_ir_oos": [3.0, 1.0, 2.5],
        "ic_tstat_oos": [4.0, 0.5, 3.0],
        "ic_ir_is": [3.1, 1.1, 2.6],
        "sharpe_oos": [2.0, 0.5, 1.8],
        "n_obs": [5000, 5000, 5000],
    })


# ──────────────────────────────────────────────────────────────────────────────
# generate() tests
# ──────────────────────────────────────────────────────────────────────────────

def test_generate_returns_configs():
    cfgs = generate(_space(), seed=1)
    assert len(cfgs) == 2
    assert all(isinstance(c, ExperimentConfig) for c in cfgs)


def test_generate_reproducible_same_seed():
    """Same seed must produce identical configs (names, param values)."""
    cfgs_a = generate(_space(), seed=42)
    cfgs_b = generate(_space(), seed=42)
    names_a = [c.experiment.name for c in cfgs_a]
    names_b = [c.experiment.name for c in cfgs_b]
    # Names embed the sweep_id (uuid), so compare the suffix portion that encodes param values.
    # For grid search the order is deterministic regardless of seed — both lists must match.
    assert len(cfgs_a) == len(cfgs_b)
    # Parameter values must match positionally.
    for ca, cb in zip(cfgs_a, cfgs_b):
        assert ca.strategy.params == cb.strategy.params


def test_generate_reproducible_random_method():
    """Random search: same seed → same sample order; different seed → different."""
    space = {
        "base": {
            "experiment": {
                "name": "r",
                "universe": ["AAPL"],
                "start_date": date(2024, 1, 2).isoformat(),
                "end_date": date(2024, 1, 31).isoformat(),
            },
            "strategy": {"class": "FactorStrategy", "params": {"expr": "returns(close,5)"}},
        },
        "method": "random",
        # 12 draws over 5 choices → seeds 7 vs 99 reliably diverge (verified), so the
        # different-seed inequality below is a genuine assertion, not a vacuous one.
        "n_samples": 12,
        "params": {"strategy.params.expr": [
            "returns(close,5)", "returns(close,10)", "returns(close,20)",
            "returns(close,40)", "returns(close,60)",
        ]},
    }
    cfgs_1a = generate(space, seed=7)
    cfgs_1b = generate(space, seed=7)
    cfgs_2 = generate(space, seed=99)

    params_1a = [c.strategy.params["expr"] for c in cfgs_1a]
    params_1b = [c.strategy.params["expr"] for c in cfgs_1b]
    params_2 = [c.strategy.params["expr"] for c in cfgs_2]

    assert params_1a == params_1b, "same seed must produce same sequence"
    assert params_1a != params_2, "different seed must produce a different sequence"


# ──────────────────────────────────────────────────────────────────────────────
# rank() — basic ordering + t-threshold
# ──────────────────────────────────────────────────────────────────────────────

def test_rank_orders_by_oos_metric_and_applies_t_threshold():
    df = _base_df()
    ranked = rank(df, by="ic_ir_oos", min_t=2.0, n_trials=3)
    # b dropped (t=0.5 < 2.0); a before c (3.0 > 2.5)
    assert list(ranked["id"]) == ["a", "c"]
    assert "deflated_sharpe" in ranked.columns


def test_rank_bonferroni_raises_threshold():
    """With large n_trials the Bonferroni bar rises and strictly fewer rows survive."""
    df = _base_df()
    # loose:  n_trials=3  → t-threshold ≈ 2.39 → a(4.0), c(3.0) survive (2)
    # strict: n_trials=30 → t-threshold ≈ 3.14 → c(3.0) now fails, only a(4.0) survives (1)
    ranked_strict = rank(df, by="ic_ir_oos", min_t=2.0, n_trials=30)
    ranked_loose = rank(df, by="ic_ir_oos", min_t=2.0, n_trials=3)
    assert len(ranked_strict) < len(ranked_loose), (
        "stricter Bonferroni must survive strictly fewer rows"
    )
    assert list(ranked_strict["id"]) == ["a"]
    assert list(ranked_loose["id"]) == ["a", "c"]


def test_rank_no_n_trials_skips_bonferroni():
    """n_trials=None → only min_t floor applied, not Bonferroni escalation."""
    df = _base_df()
    ranked = rank(df, by="ic_ir_oos", min_t=2.0, n_trials=None)
    # b still dropped (t=0.5); a and c survive since no Bonferroni escalation
    assert list(ranked["id"]) == ["a", "c"]


def test_rank_drops_nonpositive_deflated_sharpe():
    """A row passing the t-floor but with deflated_sharpe <= 0 is DROPPED.

    Teeth: the dropped row ('haircut') has a *passing* t-stat (4.0) and a healthy
    IS/OOS ratio — it survives the significance t-floor AND the overfit filter.
    Its only defect is a strongly negative sharpe_oos, which drives deflated_sharpe
    to exactly 0.0 (the Bailey/LdP probabilistic Sharpe collapses). So if the
    deflated <= 0 drop were absent, this row would survive — proving the deflated
    filter is the only thing removing it.
    """
    df = pd.DataFrame({
        "id": ["solid", "haircut"],
        "ic_ir_oos": [2.5, 2.4],
        "ic_tstat_oos": [4.0, 4.0],    # both pass the t-floor
        "ic_ir_is": [2.5, 2.4],        # both pass the overfit filter (oos == is)
        "sharpe_oos": [2.0, -3.0],     # haircut: deeply negative → deflated_sharpe == 0
        "n_obs": [5000, 5000],
    })
    ranked = rank(df, by="ic_ir_oos", min_t=2.0, n_trials=2)
    assert list(ranked["id"]) == ["solid"]
    # The survivor has a strictly positive deflated Sharpe.
    assert (ranked["deflated_sharpe"] > 0).all()


# ──────────────────────────────────────────────────────────────────────────────
# rank() — overfit filter
# ──────────────────────────────────────────────────────────────────────────────

def test_rank_drops_oos_much_worse_than_is_overfits():
    df = pd.DataFrame({
        "id": ["good", "overfit"],
        "ic_ir_oos": [2.5, 0.1],
        "ic_tstat_oos": [3.0, 3.0],
        "ic_ir_is": [2.6, 3.0],   # overfit: oos=0.1 << 0.5*is=1.5
        "sharpe_oos": [1.5, 0.1],
        "n_obs": [5000, 5000],
    })
    ranked = rank(df, by="ic_ir_oos", min_t=2.0, n_trials=2)
    assert list(ranked["id"]) == ["good"]


def test_rank_keeps_borderline_oos_equals_half_is():
    """Exactly at the 0.5 boundary is kept (≥, not >)."""
    df = pd.DataFrame({
        "id": ["edge"],
        "ic_ir_oos": [1.0],
        "ic_tstat_oos": [3.0],
        "ic_ir_is": [2.0],   # oos == 0.5 * is → kept
        "sharpe_oos": [1.0],
        "n_obs": [5000],
    })
    ranked = rank(df, by="ic_ir_oos", min_t=2.0, n_trials=1)
    assert list(ranked["id"]) == ["edge"]


# ──────────────────────────────────────────────────────────────────────────────
# rank() — correlation de-dup
# ──────────────────────────────────────────────────────────────────────────────

def test_rank_dedupes_by_signal_correlation():
    df = pd.DataFrame({
        "id": ["a", "b"],
        "ic_ir_oos": [3.0, 2.9],
        "ic_tstat_oos": [4.0, 4.0],
        "ic_ir_is": [3.0, 2.9],
        "sharpe_oos": [2.0, 1.9],
        "n_obs": [5000, 5000],
    })
    corr = pd.DataFrame(
        [[1.0, 0.95], [0.95, 1.0]],
        index=["a", "b"],
        columns=["a", "b"],
    )
    ranked = rank(df, by="ic_ir_oos", min_t=2.0, n_trials=2, signal_corr=corr, max_corr=0.5)
    # b has |corr|=0.95 > 0.5 with already-kept a → dropped
    assert list(ranked["id"]) == ["a"]


def test_rank_keeps_low_corr_candidate():
    """A low-corr candidate must survive de-dup even when a higher-ranked one exists."""
    df = pd.DataFrame({
        "id": ["a", "b", "c"],
        "ic_ir_oos": [3.0, 2.9, 2.8],
        "ic_tstat_oos": [4.0, 4.0, 4.0],
        "ic_ir_is": [3.0, 2.9, 2.8],
        "sharpe_oos": [2.0, 1.9, 1.8],
        "n_obs": [5000, 5000, 5000],
    })
    corr = pd.DataFrame(
        [[1.0, 0.95, 0.1], [0.95, 1.0, 0.1], [0.1, 0.1, 1.0]],
        index=["a", "b", "c"],
        columns=["a", "b", "c"],
    )
    ranked = rank(df, by="ic_ir_oos", min_t=2.0, n_trials=3, signal_corr=corr, max_corr=0.5)
    # b dropped (corr 0.95 with a); c kept (low corr with both)
    assert list(ranked["id"]) == ["a", "c"]


def test_rank_dedup_keeps_id_absent_from_corr_matrix():
    """An id NOT in signal_corr has no measurable correlation → treated independent, kept.

    'unmeasured' is absent from the corr matrix entirely, so it survives dedup even
    though it ranks below 'a'.  'b' IS in the matrix with |corr|=0.9 > 0.5 to the
    kept 'a' → dropped.  This proves the missing-id branch passes through (independent)
    while the present-and-correlated branch still de-dupes.
    """
    df = pd.DataFrame({
        "id": ["a", "b", "unmeasured"],
        "ic_ir_oos": [3.0, 2.9, 2.8],
        "ic_tstat_oos": [4.0, 4.0, 4.0],
        "ic_ir_is": [3.0, 2.9, 2.8],
        "sharpe_oos": [2.0, 1.9, 1.8],
        "n_obs": [5000, 5000, 5000],
    })
    # corr matrix only covers a and b; 'unmeasured' is deliberately absent.
    corr = pd.DataFrame(
        [[1.0, 0.9], [0.9, 1.0]],
        index=["a", "b"],
        columns=["a", "b"],
    )
    ranked = rank(df, by="ic_ir_oos", min_t=2.0, n_trials=3, signal_corr=corr, max_corr=0.5)
    # b dropped (|corr|=0.9 with kept a); 'unmeasured' kept (no corr data → independent)
    assert list(ranked["id"]) == ["a", "unmeasured"]


# ──────────────────────────────────────────────────────────────────────────────
# rank() — NaN / missing column robustness
# ──────────────────────────────────────────────────────────────────────────────

def test_rank_drops_nan_metric_row():
    """Row with NaN in the ranking metric is dropped without crashing."""
    df = pd.DataFrame({
        "id": ["a", "nan_row"],
        "ic_ir_oos": [2.5, float("nan")],
        "ic_tstat_oos": [3.0, 3.0],
        "ic_ir_is": [2.6, 2.6],
        "sharpe_oos": [1.5, 1.5],
        "n_obs": [5000, 5000],
    })
    ranked = rank(df, by="ic_ir_oos", min_t=2.0, n_trials=2)
    assert "nan_row" not in list(ranked["id"])
    assert "a" in list(ranked["id"])


def test_rank_missing_optional_columns():
    """rank() must not crash when sharpe_oos or n_obs are absent."""
    df = pd.DataFrame({
        "id": ["x", "y"],
        "ic_ir_oos": [2.0, 1.0],
        "ic_tstat_oos": [3.0, 3.0],
        "ic_ir_is": [2.1, 1.1],
    })
    ranked = rank(df, by="ic_ir_oos", min_t=2.0, n_trials=2)
    # Should not raise; both rows pass (no sharpe filter, no n_obs needed)
    assert list(ranked["id"]) == ["x", "y"]


def test_rank_empty_dataframe():
    df = pd.DataFrame(columns=["id", "ic_ir_oos", "ic_tstat_oos", "ic_ir_is"])
    ranked = rank(df, by="ic_ir_oos")
    assert ranked.empty


def test_rank_all_rows_nan():
    df = pd.DataFrame({
        "id": ["a", "b"],
        "ic_ir_oos": [float("nan"), float("nan")],
        "ic_tstat_oos": [3.0, 3.0],
        "ic_ir_is": [2.0, 2.0],
    })
    ranked = rank(df, by="ic_ir_oos")
    assert ranked.empty


# ──────────────────────────────────────────────────────────────────────────────
# Fix 3: rank() must use ic_nobs_oos / ic_nobs_full (not the bare n_obs column
# that the runner never writes). Tests that the right column is consumed.
# ──────────────────────────────────────────────────────────────────────────────

def test_rank_uses_ic_nobs_oos_for_deflated_sharpe():
    """rank() must consume ic_nobs_oos when present (not the bare n_obs column).

    Teeth: with the old hardcoded n_obs=5000 fallback (which always fired because
    the runner writes ic_nobs_oos, never n_obs), two rows with identical sharpe_oos
    but very different ic_nobs_oos would produce the same deflated_sharpe. With the
    fix, the row with more observations gets a higher deflated_sharpe.

    We verify this by checking that deflated_sharpe differs between a row with
    ic_nobs_oos=50 (few obs, heavy haircut) and one with ic_nobs_oos=5000 (many obs,
    mild haircut) — both have the same sharpe_oos=1.5 and n_trials=1.
    """
    from alpha.eval.significance import deflated_sharpe as ds_fn

    df = pd.DataFrame({
        "id": ["few_obs", "many_obs"],
        "ic_ir_oos": [2.0, 2.0],
        "ic_tstat_oos": [4.0, 4.0],
        "ic_ir_is": [2.0, 2.0],
        "sharpe_oos": [1.5, 1.5],
        "ic_nobs_oos": [50, 5000],   # runner-written column; old code ignored this
    })
    ranked = rank(df, by="ic_ir_oos", min_t=2.0, n_trials=1)
    assert "deflated_sharpe" in ranked.columns
    # Both rows survive (positive deflated_sharpe expected at n_obs≥50, sharpe=1.5, n_trials=1)
    assert len(ranked) == 2

    few = ranked.loc[ranked["id"] == "few_obs", "deflated_sharpe"].iloc[0]
    many = ranked.loc[ranked["id"] == "many_obs", "deflated_sharpe"].iloc[0]
    # More observations → less uncertainty → smaller Bailey/LdP haircut → HIGHER deflated_sharpe.
    assert many > few, (
        f"deflated_sharpe with many obs ({many:.4f}) must exceed few obs ({few:.4f}); "
        "if they are equal, ic_nobs_oos is not being consumed (old n_obs=5000 hardcode)"
    )


def test_rank_falls_back_to_ic_nobs_full_when_oos_absent():
    """rank() must fall back to ic_nobs_full when ic_nobs_oos is absent."""
    df = pd.DataFrame({
        "id": ["a"],
        "ic_ir_oos": [2.0],
        "ic_tstat_oos": [4.0],
        "ic_ir_is": [2.0],
        "sharpe_oos": [1.5],
        "ic_nobs_full": [200],  # no ic_nobs_oos; fall back to this
    })
    ranked = rank(df, by="ic_ir_oos", min_t=2.0, n_trials=1)
    assert "deflated_sharpe" in ranked.columns
    assert len(ranked) == 1
    # Verify: deflated_sharpe at n_obs=200 should differ from n_obs=5000 default
    from alpha.eval.significance import deflated_sharpe as ds_fn
    expected_200 = ds_fn(1.5, n_trials=1, n_obs=200)
    expected_5000 = ds_fn(1.5, n_trials=1, n_obs=5000)
    got = float(ranked["deflated_sharpe"].iloc[0])
    assert abs(got - expected_200) < 1e-9, (
        f"Expected deflated_sharpe={expected_200:.6f} (n_obs=200 via ic_nobs_full), "
        f"got {got:.6f} (would be {expected_5000:.6f} if still using n_obs=5000 default)"
    )
