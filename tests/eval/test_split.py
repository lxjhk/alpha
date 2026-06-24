from datetime import date

import pandas as pd

from alpha.eval.split import split_is_oos, Split


def test_split_partitions_index():
    idx = pd.date_range("2024-01-02", periods=10, freq="D", tz="UTC")
    sp = split_is_oos(idx, date(2024, 1, 6))
    assert isinstance(sp, Split)
    assert (sp.is_mask & sp.oos_mask).sum() == 0
    assert (sp.is_mask | sp.oos_mask).all()
    assert sp.is_mask.sum() == 4  # Jan 2,3,4,5 are before the split
    assert sp.oos_mask.sum() == 6


def test_split_none_all_in_sample_false_oos():
    idx = pd.date_range("2024-01-02", periods=5, freq="D", tz="UTC")
    sp = split_is_oos(idx, None)
    assert sp.is_mask.all()
    assert not sp.oos_mask.any()
