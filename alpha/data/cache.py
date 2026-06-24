"""DuckDB-backed write-once / read-many bar store.

Table ``bars(symbol, ts, open, high, low, close, volume)``, PK (symbol, ts).
Workers open it ``read_only=True`` — DuckDB allows unlimited concurrent readers.
"""
from __future__ import annotations

from datetime import date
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
        con = self._connect()
        con.execute(_SCHEMA)
        con.register("incoming", rows)
        con.execute(
            "DELETE FROM bars WHERE symbol = ? AND ts IN (SELECT ts FROM incoming)",
            [symbol],
        )
        con.execute("INSERT INTO bars SELECT * FROM incoming")
        con.unregister("incoming")
        con.close()

    def get(self, symbol: str, start: date, end: date) -> pd.DataFrame | None:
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
        return df

    def missing_ranges(
        self, symbol: str, start: date, end: date
    ) -> list[tuple[date, date]]:
        existing = self.get(symbol, start, end)
        if existing is None or existing.empty:
            return [(start, end)]
        return []
