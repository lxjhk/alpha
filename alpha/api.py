"""Agent SDK — stable, JSON-friendly surface for LLM agents.

All public functions return plain Python dicts/lists/floats/ints/strs/bools
(no numpy types, no pandas objects) so agents can safely call json.dumps().

Canonical identifier key is ``"id"`` everywhere (never ``"experiment_id"``).

Contract §4.8 of docs/superpowers/specs/2026-06-24-alpha-interfaces.md.
"""
from __future__ import annotations

import logging
import math
import os
from pathlib import Path

from alpha.experiment.config import ExperimentConfig
from alpha.experiment.store import ResultStore
from alpha.service.jobqueue import JobQueue

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _results_dir() -> Path:
    return Path(os.environ.get("ALPHA_RESULTS_DIR", "results"))


def _store() -> ResultStore:
    return ResultStore(_results_dir())


def _load_config(config: dict | Path) -> ExperimentConfig:
    if isinstance(config, (str, Path)):
        return ExperimentConfig.from_yaml(Path(config))
    return ExperimentConfig.model_validate(config)


def _clean(v):
    """Convert non-JSON-safe scalars to safe equivalents."""
    # numpy scalar → Python scalar
    try:
        import numpy as np  # optional dep; don't fail if absent
        if isinstance(v, (np.floating,)):
            v = float(v)
        elif isinstance(v, (np.integer,)):
            v = int(v)
        elif isinstance(v, np.bool_):
            v = bool(v)
    except ImportError:
        pass
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return None
    return v


def _clean_row(row: dict) -> dict:
    return {k: _clean(v) for k, v in row.items()}


def _ic_decay_map(metrics: dict) -> dict[int, float]:
    """Reconstruct {horizon -> mean_ic} from ``ic_decay_h<H>`` keys the runner stamped."""
    out: dict[int, float] = {}
    for k, v in metrics.items():
        if k.startswith("ic_decay_h"):
            try:
                horizon = int(k[len("ic_decay_h"):])
                out[horizon] = _clean(float(v))
            except (ValueError, TypeError):
                continue
    return dict(sorted(out.items()))


def _ic_decay_sane(decay: dict[int, float]) -> bool:
    """True when |IC| is non-increasing across ascending horizons (no mid-horizon spike)."""
    horizons = sorted(decay)
    mags = [abs(decay[h]) for h in horizons if decay[h] is not None]
    if len(mags) < 2:
        return True  # trivially sane
    return all(mags[i] <= mags[i - 1] + 1e-12 for i in range(1, len(mags)))


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def submit(config: dict | Path) -> dict:
    """Validate *config*, create a result directory, enqueue, and return immediately.

    Returns ``{"id": str, "status": "queued"}``.  Non-blocking — the worker
    daemon picks the job up asynchronously.
    """
    cfg = _load_config(config)
    store = _store()
    eid = store.init_experiment(cfg)          # writes meta.json (status=pending) + config.json
    JobQueue(_results_dir()).enqueue(eid, cfg) # writes _queue/pending/<id>.json
    return {"id": eid, "status": "queued"}    # canonical identifier KEY is "id"


def status(experiment_id: str) -> dict:
    """Return the meta.json dict for *experiment_id* (has key ``"id"``)."""
    return _clean_row(_store().get_meta(experiment_id))


def results(filter: dict | None = None) -> list[dict]:
    """Return all experiment rows (meta + metrics joined).

    If *filter* is provided, simple equality/range filters are applied:
    - ``{"status": "completed"}`` — exact-match on any column
    - ``{"min_<col>": value}`` — keep rows where col >= value
    - ``{"max_<col>": value}`` — keep rows where col <= value

    Each row has key ``"id"``.
    """
    df = _store().get_all()
    if df.empty:
        return []

    if filter:
        for k, v in filter.items():
            if k.startswith("min_"):
                col = k[4:]
                if col in df.columns:
                    df = df[df[col] >= v]
                else:
                    logger.warning(
                        "results filter %r references column %r which is absent from all rows; "
                        "filter has no effect",
                        k,
                        col,
                    )
            elif k.startswith("max_"):
                col = k[4:]
                if col in df.columns:
                    df = df[df[col] <= v]
                else:
                    logger.warning(
                        "results filter %r references column %r which is absent from all rows; "
                        "filter has no effect",
                        k,
                        col,
                    )
            elif k in df.columns:
                df = df[df[k] == v]
            else:
                logger.warning(
                    "results filter %r references column %r which is absent from all rows; "
                    "filter has no effect",
                    k,
                    k,
                )

    records = df.to_dict("records")
    return [_clean_row(row) for row in records]


def evaluate(experiment_id: str) -> dict:
    """Return a decision-ready evaluation dict for *experiment_id*.

    Required keys (contract §4.8):
    ``id``, ``ic_ir_oos``, ``ic_mean_oos``, ``ic_tstat_oos``,
    ``deflated_sharpe``, ``max_corr_to_library``, ``ic_decay``,
    ``ic_decay_sane``, ``n_trials``.

    Falls back to ``*_full`` variants when there is no OOS split in metrics.
    ``max_corr_to_library`` is 0.0 when the library is empty or signals are
    not comparable (best-effort, always JSON-serializable).
    """
    store = _store()
    metrics: dict = store.get_metrics(experiment_id)

    # --- max absolute correlation to any promoted library alpha (best-effort) ---
    max_corr: float = 0.0
    try:
        import pandas as pd

        lib = store.library()
        lib_ids = [r["id"] for r in lib if r["id"] != experiment_id]
        if lib_ids:
            target_series = store.get_ic_series(experiment_id)
            if len(target_series) > 0:
                # Correlate ic Series directly: align each library member's ic_series
                # with the target on their common timestamps (Spearman), take max abs.
                corrs: list[float] = []
                for lid in lib_ids:
                    member_series = store.get_ic_series(lid)
                    if len(member_series) == 0:
                        continue
                    # Align on common timestamps to avoid index-mismatch NaNs.
                    combined = pd.concat(
                        [target_series.rename("target"), member_series.rename("member")],
                        axis=1,
                    ).dropna()
                    if len(combined) < 2:
                        continue
                    rho = combined["target"].corr(combined["member"], method="spearman")
                    if pd.notna(rho):
                        corrs.append(abs(float(rho)))
                if corrs:
                    max_corr = max(corrs)
    except Exception as exc:
        # Best-effort per contract, but make the degradation observable: a silent
        # 0.0 here would let a genuinely-redundant alpha slip through the
        # evaluator's dedup gate (max_corr_to_library < 0.5) as a false negative.
        logger.warning(
            "max_corr_to_library fallback to 0.0 for %s: %s", experiment_id, exc
        )
        max_corr = 0.0

    # --- ic_decay from runner-stamped ic_decay_h<H> scalar metrics -----------
    decay = _ic_decay_map(metrics)

    return {
        "id": experiment_id,
        "ic_ir_oos": _clean(metrics.get("ic_ir_oos", metrics.get("ic_ir_full"))),
        "ic_mean_oos": _clean(metrics.get("ic_mean_oos", metrics.get("ic_mean_full"))),
        "ic_tstat_oos": _clean(metrics.get("ic_tstat_oos", metrics.get("ic_tstat_full"))),
        "deflated_sharpe": _clean(metrics.get("deflated_sharpe")),
        "max_corr_to_library": _clean(max_corr),
        "ic_decay": decay,
        "ic_decay_sane": _ic_decay_sane(decay),
        "n_trials": _clean(metrics.get("n_trials")),
    }


def write_verdict(experiment_id: str, verdict: dict) -> None:
    """Persist *verdict* dict to ``<results_dir>/<id>/verdict.json``."""
    _store().write_verdict(experiment_id, verdict)


def promote(experiment_id: str) -> None:
    """Copy experiment artifacts into the ``promoted/`` library."""
    _store().promote(experiment_id)


def library() -> list[dict]:
    """Return all promoted alphas (each row has key ``"id"``)."""
    return _store().library()
