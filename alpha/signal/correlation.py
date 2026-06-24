"""Pairwise rank-correlation across experiments' signal panels."""
from __future__ import annotations

import pandas as pd


def compute_signal_correlation(signal_map: dict[str, pd.DataFrame]) -> pd.DataFrame:
    names = list(signal_map.keys())
    flats = {name: panel.stack(future_stack=True) for name, panel in signal_map.items()}
    mat = pd.DataFrame(flats)
    corr = mat.corr(method="spearman")
    return corr.reindex(index=names, columns=names)
