"""Search hooks: generate candidate ExperimentConfigs and rank experiment results.

generate():  Expand a search space dict into a list of ExperimentConfigs (seeded,
             reproducible).  Delegates grid/random combinatorics to ParameterSweep.

rank():      OOS-ranked survivor set with:
             1. Bonferroni/min-t significance filter (ic_tstat_oos gate).
             2. Deflated Sharpe computation (multiple-testing haircut).
             3. Overfit drop (ic_ir_oos << ic_ir_is).
             4. Greedy correlation de-duplication (keep top; drop later candidates
                whose |corr| to any already-kept survivor exceeds max_corr).

Designed as the substrate for an agent-driven alpha factory — guards against
overfit, redundant, and statistically spurious alphas.
"""
from __future__ import annotations

import pandas as pd

from alpha.eval.significance import bonferroni_t_threshold, deflated_sharpe
from alpha.experiment.config import ExperimentConfig
from alpha.experiment.sweep import ParameterSweep


def generate(space: dict, seed: int = 42) -> list[ExperimentConfig]:
    """Build a list of candidate ExperimentConfigs from a search space description.

    Parameters
    ----------
    space:
        {
          "base":    {experiment: ..., strategy: ...},  # ExperimentConfig-compatible dict
          "method":  "grid" | "random",
          "params":  {"dotted.path": [v1, v2, ...]},
          "n_samples": int,  # required only for method="random"
        }
    seed:
        Passed to ParameterSweep for reproducible random draws.

    Returns
    -------
    list[ExperimentConfig]
        One config per combination / sample; same seed → same list.
    """
    base = ExperimentConfig.model_validate(space["base"])
    # All keys except "base" form the sweep config (method, params, n_samples, …)
    sweep_cfg = {k: v for k, v in space.items() if k != "base"}
    return ParameterSweep(base, sweep_cfg, seed=seed).generate_configs()


def rank(
    results: pd.DataFrame,
    by: str = "ic_ir_oos",
    min_t: float = 2.0,
    n_trials: int | None = None,
    signal_corr: pd.DataFrame | None = None,
    max_corr: float = 0.5,
) -> pd.DataFrame:
    """Rank experiment results with significance, overfit, and correlation filters.

    Pipeline
    --------
    1. Drop rows with NaN in the ``by`` metric.
    2. Significance gate: keep rows where ``ic_tstat_oos`` ≥ effective t-threshold.
       Threshold = max(min_t, bonferroni_t_threshold(n_trials)) when n_trials is given,
       else min_t.
    3. Compute ``deflated_sharpe`` from ``sharpe_oos`` (added as a new column) and
       drop rows where ``deflated_sharpe <= 0`` — the multiple-testing haircut: an
       alpha that passed the raw t-floor but whose probabilistic Sharpe collapses to
       zero once n_trials selection bias is accounted for does NOT survive.
    4. Overfit drop: remove rows where ``ic_ir_oos < 0.5 * ic_ir_is`` (OOS < half of IS).
    5. Sort descending by ``by`` metric.
    6. Correlation de-dup: greedily keep the top-ranked survivor; for each subsequent
       candidate, drop it if |corr| to any already-kept survivor exceeds ``max_corr``.
       An id absent from ``signal_corr`` (no measurable correlation) is treated as
       independent and kept.

    Parameters
    ----------
    results:
        DataFrame with one row per experiment.  Expected columns include:
        ``id``, ``ic_ir_oos``, ``ic_ir_is``, ``ic_tstat_oos``, ``sharpe_oos``,
        ``ic_nobs_oos`` (preferred) or ``ic_nobs_full`` (fallback) for observation counts.
        Missing/NaN metric rows are handled gracefully (dropped where required).
    by:
        Column name to rank by (descending).  Default ``"ic_ir_oos"``.
    min_t:
        Minimum absolute t-stat required (raw floor before Bonferroni).
    n_trials:
        Number of trials tested.  When given, the Bonferroni bar is applied;
        also used for the deflated Sharpe computation.
    signal_corr:
        Square DataFrame of pairwise signal correlations, indexed/columned by ``id``.
        When provided, enables correlation de-duplication.
    max_corr:
        Maximum tolerated absolute pairwise correlation with any already-kept alpha.
        Candidates exceeding this threshold are dropped.  Default 0.5.

    Returns
    -------
    pd.DataFrame
        Surviving rows, sorted best-first, with ``deflated_sharpe`` column added
        (when ``sharpe_oos`` is present).  All survivors have ``deflated_sharpe > 0``.
    """
    if results.empty:
        return results.copy()

    df = results.copy()

    # ── 1. Drop NaN in the ranking metric ──────────────────────────────────────
    if by in df.columns:
        df = df[df[by].notna()]
    if df.empty:
        return df.reset_index(drop=True)

    # ── 2. Significance gate ────────────────────────────────────────────────────
    if n_trials is not None:
        t_thresh = max(min_t, bonferroni_t_threshold(n_trials))
    else:
        t_thresh = min_t

    if "ic_tstat_oos" in df.columns:
        df = df[df["ic_tstat_oos"].abs() >= t_thresh]

    if df.empty:
        return df.reset_index(drop=True)

    # ── 3. Deflated Sharpe (multiple-testing haircut) ──────────────────────────
    if "sharpe_oos" in df.columns:
        # Prefer ic_nobs_oos (the column the runner actually writes), fall back to
        # ic_nobs_full, then to a documented default of 5000. The bare "n_obs" column
        # is never written by the runner so the old fallback always fired; prefer the
        # real columns so deflated_sharpe uses the actual observation count.
        if "ic_nobs_oos" in df.columns:
            n_obs_series = df["ic_nobs_oos"]
        elif "ic_nobs_full" in df.columns:
            n_obs_series = df["ic_nobs_full"]
        elif "n_obs" in df.columns:
            n_obs_series = df["n_obs"]
        else:
            n_obs_series = pd.Series(5000, index=df.index)
        effective_trials = n_trials if n_trials is not None else 1
        df["deflated_sharpe"] = [
            deflated_sharpe(
                float(s),
                n_trials=effective_trials,
                n_obs=int(max(n, 2)),
            )
            for s, n in zip(df["sharpe_oos"], n_obs_series)
        ]
        # Multiple-testing haircut (contract §4.5): drop alphas whose deflated Sharpe
        # has collapsed to <= 0 — their statistical case has evaporated once the
        # selection bias of n_trials is accounted for, even if the raw t-stat passed.
        df = df[df["deflated_sharpe"] > 0]
        if df.empty:
            return df.reset_index(drop=True)

    # ── 4. Overfit drop: ic_ir_oos < 0.5 * ic_ir_is ──────────────────────────
    if "ic_ir_oos" in df.columns and "ic_ir_is" in df.columns:
        df = df[df["ic_ir_oos"] >= 0.5 * df["ic_ir_is"]]

    if df.empty:
        return df.reset_index(drop=True)

    # ── 5. Sort descending by the OOS metric ───────────────────────────────────
    df = df.sort_values(by, ascending=False).reset_index(drop=True)

    # ── 6. Greedy correlation de-duplication ───────────────────────────────────
    if signal_corr is not None and "id" in df.columns:
        kept: list[str] = []
        keep_rows: list[int] = []
        for i, rid in enumerate(df["id"]):
            redundant = any(
                rid in signal_corr.index
                and k in signal_corr.columns
                and abs(float(signal_corr.loc[rid, k])) > max_corr
                for k in kept
            )
            if not redundant:
                kept.append(str(rid))
                keep_rows.append(i)
        df = df.iloc[keep_rows].reset_index(drop=True)

    return df
