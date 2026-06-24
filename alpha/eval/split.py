"""IS/OOS split by date. IS = ts < split; OOS = ts >= split."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import pandas as pd


@dataclass
class Split:
    is_mask: pd.Series
    oos_mask: pd.Series


def split_is_oos(index: pd.DatetimeIndex, oos_split_date: date | None) -> Split:
    """Partition a DatetimeIndex into in-sample and out-of-sample masks.

    Args:
        index: UTC DatetimeIndex to partition.
        oos_split_date: First date of the OOS period. Timestamps strictly
            before this date are IS; timestamps on or after are OOS.
            If None, everything is IS (is_mask=all True, oos_mask=all False).

    Returns:
        Split dataclass with boolean Series aligned to `index`.
    """
    if oos_split_date is None:
        return Split(
            is_mask=pd.Series(True, index=index),
            oos_mask=pd.Series(False, index=index),
        )
    split_ts = pd.Timestamp(oos_split_date, tz="UTC")
    return Split(
        is_mask=pd.Series(index < split_ts, index=index),
        oos_mask=pd.Series(index >= split_ts, index=index),
    )
