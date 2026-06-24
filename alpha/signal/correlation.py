"""Pairwise rank-correlation across experiments' signal panels."""
from __future__ import annotations

import numpy as np
import pandas as pd


def compute_signal_correlation(signal_map: dict[str, pd.DataFrame]) -> pd.DataFrame:
    names = list(signal_map.keys())
    flats = {name: panel.stack(future_stack=True) for name, panel in signal_map.items()}
    mat = pd.DataFrame(flats)
    corr = mat.corr(method="spearman").reindex(index=names, columns=names)
    # The contract guarantees a unit diagonal. Force it explicitly so the
    # degenerate single-experiment case (1x1 NaN from pairwise self-corr)
    # still reports 1.0. Operate on a writable copy of the values array.
    vals = corr.to_numpy(copy=True)
    np.fill_diagonal(vals, 1.0)
    return pd.DataFrame(vals, index=names, columns=names)
