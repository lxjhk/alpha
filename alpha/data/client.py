"""Async HTTP wrapper around the Massive API.

PLACEHOLDERS pending Massive docs — the constants and `_parse_response` below
are a best guess. When the real docs arrive, change ONLY the constants and
`_parse_response`; the retry/batch logic is provider-agnostic.
"""
from __future__ import annotations

import asyncio
from datetime import date

import httpx
import pandas as pd

# === UPDATE: confirm against Massive API docs ===============================
BARS_ENDPOINT = "/bars/{symbol}"      # UPDATE: real endpoint path template
AUTH_HEADER = "Authorization"          # UPDATE: real auth header name
AUTH_SCHEME = "Bearer"                  # UPDATE: real auth scheme
PARAM_START = "start"                   # UPDATE: real query param names
PARAM_END = "end"
PARAM_FREQ = "freq"
RESULTS_KEY = "results"                 # UPDATE: real results container key
FIELD_TS = "t"                          # UPDATE: real per-bar field names
FIELD_OPEN = "o"
FIELD_HIGH = "h"
FIELD_LOW = "l"
FIELD_CLOSE = "c"
FIELD_VOLUME = "v"
# ===========================================================================

_MAX_RETRIES = 3
_BACKOFF_BASE = 0.05  # seconds; grows 2**attempt


class MassiveAPIClient:
    def __init__(self, api_key: str, base_url: str = "https://api.massiveapi.com/v1"):
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")

    def _headers(self) -> dict[str, str]:
        # UPDATE: adjust if Massive uses a non-Bearer scheme or custom header.
        return {AUTH_HEADER: f"{AUTH_SCHEME} {self.api_key}"}

    def _parse_response(self, payload: dict) -> pd.DataFrame:
        """Translate raw JSON into the canonical OHLCV panel.

        UPDATE: this is the single place to change when the real response
        schema is known. Everything else is provider-agnostic.
        """
        rows = payload.get(RESULTS_KEY, [])
        if not rows:
            return _empty_bars()
        df = pd.DataFrame(rows)
        out = pd.DataFrame(
            {
                "open": df[FIELD_OPEN].astype(float),
                "high": df[FIELD_HIGH].astype(float),
                "low": df[FIELD_LOW].astype(float),
                "close": df[FIELD_CLOSE].astype(float),
                "volume": df[FIELD_VOLUME].astype("int64"),
            }
        )
        idx = pd.to_datetime(df[FIELD_TS], utc=True)
        idx.name = "timestamp"
        out.index = pd.DatetimeIndex(idx)
        return out.sort_index()

    async def get_bars(
        self, symbol: str, start: date, end: date, freq: str = "1m"
    ) -> pd.DataFrame:
        url = self.base_url + BARS_ENDPOINT.format(symbol=symbol)
        params = {
            PARAM_START: start.isoformat(),
            PARAM_END: end.isoformat(),
            PARAM_FREQ: freq,
        }
        async with httpx.AsyncClient(headers=self._headers(), timeout=30.0) as cli:
            last_exc: Exception | None = None
            for attempt in range(_MAX_RETRIES):
                try:
                    resp = await cli.get(url, params=params)
                    if resp.status_code >= 500:
                        raise httpx.HTTPStatusError(
                            "server error", request=resp.request, response=resp
                        )
                    resp.raise_for_status()
                    return self._parse_response(resp.json())
                except (httpx.HTTPStatusError, httpx.TransportError) as exc:
                    # 4xx are client errors (bad symbol, unauthorized, invalid
                    # date) — not transient, so re-raise immediately without
                    # burning retries. Only 5xx and transport errors retry.
                    if (
                        isinstance(exc, httpx.HTTPStatusError)
                        and exc.response.status_code < 500
                    ):
                        raise
                    last_exc = exc
                    if attempt == _MAX_RETRIES - 1:
                        break
                    await asyncio.sleep(_BACKOFF_BASE * (2**attempt))
            raise RuntimeError(f"get_bars failed for {symbol}: {last_exc}")

    async def get_bars_batch(
        self, symbols: list[str], start: date, end: date, freq: str = "1m"
    ) -> dict[str, pd.DataFrame]:
        results = await asyncio.gather(
            *[self.get_bars(s, start, end, freq) for s in symbols]
        )
        return dict(zip(symbols, results))


def _empty_bars() -> pd.DataFrame:
    idx = pd.DatetimeIndex([], tz="UTC", name="timestamp")
    dtypes = {"open": float, "high": float, "low": float, "close": float, "volume": "int64"}
    return pd.DataFrame(
        {c: pd.Series(dtype=dt) for c, dt in dtypes.items()},
        index=idx,
    )
