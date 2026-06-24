"""US equity trading calendar (regular hours 09:30-16:00 US/Eastern).

session_id labels each timestamp with its trading date; is_session_open marks
regular-hours weekday bars. Holidays beyond weekends are not enumerated here
(deferred); the session label/openness logic is what session-aware code relies
on, and it is correct for the overnight-gap problem.
"""
from __future__ import annotations

import datetime as _dt

import pandas as pd

_TZ = "US/Eastern"
_OPEN = _dt.time(9, 30)
_CLOSE = _dt.time(16, 0)


class TradingCalendar:
    def __init__(self, tz: str = _TZ):
        self.tz = tz

    def _eastern(self, index: pd.DatetimeIndex) -> pd.DatetimeIndex:
        if index.tz is None:
            index = index.tz_localize("UTC")
        return index.tz_convert(self.tz)

    def session_id(self, index: pd.DatetimeIndex) -> pd.Series:
        et = self._eastern(index)
        labels = et.normalize().strftime("%Y-%m-%d")
        return pd.Series(labels, index=index, name="session_id")

    def is_session_open(self, index: pd.DatetimeIndex) -> pd.Series:
        et = self._eastern(index)
        weekday_ok = et.weekday < 5
        mins = et.hour * 60 + et.minute
        open_min = _OPEN.hour * 60 + _OPEN.minute
        close_min = _CLOSE.hour * 60 + _CLOSE.minute
        in_hours = (mins >= open_min) & (mins < close_min)
        out = weekday_ok & in_hours
        return pd.Series(out, index=index, name="is_session_open").astype(bool)
