"""Session-aware pre-computed forward returns.

fwd[h](t) = close(t+h)/close(t) - 1, computed WITHIN a trading session.
NULL when t+h falls in a later session (prevents overnight-gap leakage).
Stored as table fwd(symbol, ts, horizon, fwd_return).
"""
from __future__ import annotations

from datetime import date
from pathlib import Path

import duckdb
import pandas as pd

from alpha.data.calendar import TradingCalendar

_SCHEMA = """
CREATE TABLE IF NOT EXISTS fwd (
    symbol VARCHAR,
    ts TIMESTAMPTZ,
    horizon INTEGER,
    fwd_return DOUBLE,
    PRIMARY KEY (symbol, ts, horizon)
);
"""


class ForwardReturnStore:
    def __init__(self, db_path: Path, read_only: bool = False):
        self.db_path = Path(db_path)
        self.read_only = read_only
        if not read_only:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            con = duckdb.connect(str(self.db_path))
            con.execute(_SCHEMA)
            con.close()

    def _connect(self):
        return duckdb.connect(str(self.db_path), read_only=self.read_only)

    def precompute(
        self,
        symbol: str,
        bars: pd.DataFrame,
        calendar: TradingCalendar,
        horizons: list[int] = [1, 5, 10, 20, 60],
    ) -> None:
        if self.read_only:
            raise RuntimeError("ForwardReturnStore opened read_only; cannot precompute")
        sid = calendar.session_id(bars.index)
        close = bars["close"]
        frames = []
        for h in horizons:
            # shift(-h) WITHIN each session; cross-session lookups become NaN.
            fwd_close = close.groupby(sid.values).shift(-h)
            fwd = fwd_close / close - 1.0
            frames.append(
                pd.DataFrame(
                    {
                        "symbol": symbol,
                        "ts": bars.index,
                        "horizon": h,
                        "fwd_return": fwd.values,
                    }
                )
            )
        out = pd.concat(frames, ignore_index=True)
        con = self._connect()
        con.register("incoming", out)
        con.execute(
            "DELETE FROM fwd WHERE symbol = ? AND ts IN (SELECT ts FROM incoming) "
            "AND horizon IN (SELECT DISTINCT horizon FROM incoming)",
            [symbol],
        )
        con.execute("INSERT INTO fwd SELECT * FROM incoming")
        con.unregister("incoming")
        con.close()

    def get_panel(
        self, symbols: list[str], start: date, end: date, horizon: int
    ) -> pd.DataFrame:
        con = self._connect()
        try:
            placeholders = ",".join(["?"] * len(symbols))
            # Stored ts is TIMESTAMPTZ (UTC). Bounds MUST be tz-aware UTC, else
            # DuckDB coerces naive timestamps using the session's LOCAL tz and
            # silently shifts the window by the local offset on non-UTC machines.
            start_utc = pd.Timestamp(start, tz="UTC")
            end_excl = pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1)
            q = (
                f"SELECT ts, symbol, fwd_return FROM fwd "
                f"WHERE horizon = ? AND symbol IN ({placeholders}) "
                f"AND ts >= ? AND ts < ? ORDER BY ts"
            )
            df = con.execute(
                q, [horizon, *symbols, start_utc, end_excl]
            ).fetchdf()
        finally:
            con.close()
        if df.empty:
            idx = pd.DatetimeIndex([], tz="UTC", name="timestamp")
            return pd.DataFrame(index=idx, columns=symbols, dtype=float)
        df["ts"] = pd.to_datetime(df["ts"], utc=True)
        panel = df.pivot(index="ts", columns="symbol", values="fwd_return")
        panel = panel.reindex(columns=symbols)
        panel.index.name = "timestamp"
        return panel
