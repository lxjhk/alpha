import pandas as pd

from alpha.data.calendar import TradingCalendar


def _idx(*utc_strings):
    return pd.DatetimeIndex(pd.to_datetime(list(utc_strings), utc=True), name="timestamp")


def test_session_id_is_trading_date_label():
    cal = TradingCalendar()
    # 14:30 UTC == 09:30 ET on 2024-01-02; 20:59 UTC == 15:59 ET same day.
    idx = _idx("2024-01-02T14:30:00Z", "2024-01-02T20:59:00Z")
    sid = cal.session_id(idx)
    assert (sid == "2024-01-02").all()


def test_session_id_overnight_changes_label():
    cal = TradingCalendar()
    idx = _idx("2024-01-02T20:59:00Z", "2024-01-03T14:30:00Z")
    sid = cal.session_id(idx)
    assert sid.iloc[0] == "2024-01-02"
    assert sid.iloc[1] == "2024-01-03"


def test_is_session_open_regular_hours():
    cal = TradingCalendar()
    idx = _idx(
        "2024-01-02T14:30:00Z",  # 09:30 ET -> open
        "2024-01-02T20:59:00Z",  # 15:59 ET -> open
        "2024-01-02T21:00:00Z",  # 16:00 ET -> closed (boundary exclusive)
        "2024-01-02T13:00:00Z",  # 08:00 ET -> pre-market closed
    )
    out = cal.is_session_open(idx)
    assert list(out) == [True, True, False, False]


def test_is_session_open_weekend_closed():
    cal = TradingCalendar()
    # 2024-01-06 is a Saturday.
    idx = _idx("2024-01-06T15:00:00Z")
    assert not cal.is_session_open(idx).iloc[0]


def test_dst_crossing_eastern_local_is_correct():
    cal = TradingCalendar()
    # US DST starts Sun 2024-03-10. Mon 2024-03-11 is the first weekday on EDT
    # (UTC-4), so 13:30 UTC == 09:30 EDT -> session open. Under EST (UTC-5) the
    # same 13:30 UTC would be 08:30 (pre-market closed), so a green result here
    # proves the conversion is DST-aware rather than a fixed offset.
    idx = _idx("2024-03-11T13:30:00Z")
    assert cal.is_session_open(idx).iloc[0]
    assert cal.session_id(idx).iloc[0] == "2024-03-11"

    # Contrast: a winter (EST) date at the same 13:30 UTC is 08:30 ET -> closed.
    est_idx = _idx("2024-01-02T13:30:00Z")
    assert not cal.is_session_open(est_idx).iloc[0]
