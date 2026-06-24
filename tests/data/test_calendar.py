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
