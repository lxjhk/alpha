"""DuckDB-backed write-once / read-many bar store.

Table ``bars(symbol, ts, open, high, low, close, volume)``, PK (symbol, ts).
Companion table ``cached_dates(symbol, day)``, PK (symbol, day), records which
UTC calendar days have been ingested so ``missing_ranges`` can detect interior
gaps (and ``get`` can return ``None`` when any requested day is uncached).
Workers open it ``read_only=True`` — DuckDB allows unlimited concurrent readers.
"""
from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import duckdb
import pandas as pd

_SCHEMA = """
CREATE TABLE IF NOT EXISTS bars (
    symbol VARCHAR,
    ts TIMESTAMPTZ,
    open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE, volume DOUBLE,
    PRIMARY KEY (symbol, ts)
);
CREATE TABLE IF NOT EXISTS cached_dates (
    symbol VARCHAR,
    day DATE,
    PRIMARY KEY (symbol, day)
);
"""


class DataCache:
    def __init__(self, db_path: Path, read_only: bool = False):
        self.db_path = Path(db_path)
        self.read_only = read_only
        if not read_only:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            con = duckdb.connect(str(self.db_path))
            con.execute(_SCHEMA)
            con.close()

    def _connect(self) -> duckdb.DuckDBPyConnection:
        return duckdb.connect(str(self.db_path), read_only=self.read_only)

    def put(self, symbol: str, df: pd.DataFrame) -> None:
        if self.read_only:
            raise RuntimeError("DataCache opened read_only; cannot put")
        rows = df.reset_index()
        rows = rows.rename(columns={rows.columns[0]: "ts"})
        rows["symbol"] = symbol
        rows = rows[["symbol", "ts", "open", "high", "low", "close", "volume"]]
        # Distinct UTC calendar days present in this frame.
        days = pd.DataFrame(
            {
                "symbol": symbol,
                "day": pd.DatetimeIndex(df.index).tz_convert("UTC").normalize().date,
            }
        ).drop_duplicates()
        con = self._connect()
        con.register("incoming", rows)
        con.execute(
            "DELETE FROM bars WHERE symbol = ? AND ts IN (SELECT ts FROM incoming)",
            [symbol],
        )
        con.execute("INSERT INTO bars SELECT * FROM incoming")
        con.unregister("incoming")
        con.register("incoming_days", days)
        con.execute("INSERT OR IGNORE INTO cached_dates SELECT * FROM incoming_days")
        con.unregister("incoming_days")
        con.close()

    def get(self, symbol: str, start: date, end: date) -> pd.DataFrame | None:
        # Honor the contract: None if ANY requested day is uncached.
        if self.missing_ranges(symbol, start, end):
            return None
        con = self._connect()
        try:
            q = (
                "SELECT ts, open, high, low, close, volume FROM bars "
                "WHERE symbol = ? AND ts >= ? AND ts < ? ORDER BY ts"
            )
            end_excl = pd.Timestamp(end) + pd.Timedelta(days=1)
            df = con.execute(q, [symbol, pd.Timestamp(start), end_excl]).fetchdf()
        finally:
            con.close()
        if df.empty:
            return None
        idx = pd.to_datetime(df["ts"], utc=True)
        idx.name = "timestamp"
        df = df.drop(columns=["ts"])
        df.index = pd.DatetimeIndex(idx)
        df["volume"] = df["volume"].astype("int64")
        return df

    def missing_ranges(
        self, symbol: str, start: date, end: date
    ) -> list[tuple[date, date]]:
        con = self._connect()
        try:
            rows = con.execute(
                "SELECT day FROM cached_dates "
                "WHERE symbol = ? AND day >= ? AND day <= ? ORDER BY day",
                [symbol, start, end],
            ).fetchall()
        finally:
            con.close()
        cached = {r[0] for r in rows}
        # Walk the requested span day by day, grouping consecutive uncached
        # days into contiguous (range_start, range_end) tuples.
        ranges: list[tuple[date, date]] = []
        run_start: date | None = None
        prev: date | None = None
        day = start
        while day <= end:
            if day not in cached:
                if run_start is None:
                    run_start = day
                prev = day
            else:
                if run_start is not None:
                    ranges.append((run_start, prev))
                    run_start = None
            day = day + timedelta(days=1)
        if run_start is not None:
            ranges.append((run_start, prev))
        return ranges
