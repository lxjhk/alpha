"""Async HTTP wrapper around the Massive API (Polygon.io-compatible).

Wire format: Polygon-style aggregates endpoint under /v2/aggs.
Auth: apiKey query param (Bearer header rejected).
Pagination: follow next_url until absent.
Retry: 5xx + transport errors + 429 (rate-limit) retry up to _MAX_RETRIES.
       4xx (except 429) re-raise immediately.
"""
from __future__ import annotations

import asyncio
import re
from datetime import date
from urllib.parse import urlsplit

import httpx
import pandas as pd

# === Frequency map: "1m" → (multiplier, timespan) ===========================
_FREQ_MAP: dict[str, tuple[int, str]] = {
    "1m": (1, "minute"),
    "5m": (5, "minute"),
    "15m": (15, "minute"),
    "30m": (30, "minute"),
    "1h": (1, "hour"),
    "1d": (1, "day"),
}
# ===========================================================================

_MAX_RETRIES = 3
_BACKOFF_BASE = 0.05  # seconds; grows 2**attempt

# Status codes that are retryable (server-side / transient)
_RETRYABLE_STATUS = {429, 500, 502, 503, 504}
# Status codes that indicate a rate limit (should retry, not raise immediately)
_RATE_LIMIT_STATUS = {429}


class MassiveAPIClient:
    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.massive.com",
    ):
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        # Derive host (scheme + netloc) from base_url, ignoring any path suffix.
        parsed = urlsplit(self.base_url)
        self._host = f"{parsed.scheme}://{parsed.netloc}"

    def _redact(self, text: str) -> str:
        """Scrub the apiKey from any error/log text.

        Because auth is a query param, httpx error messages embed the full
        request URL including ``?apiKey=<real key>``. This must never reach a
        raised exception, log line, or persisted artifact (e.g. the
        ``error`` field in results/<id>/meta.json). Two passes:
          1. Replace any ``apiKey=<value>`` query value with ``apiKey=***``.
          2. Replace the literal api_key substring (in case it appears
             outside a query-param context).
        """
        # 1. Query-param form: apiKey=<anything not & or whitespace>
        redacted = re.sub(r"(apiKey=)[^&\s]+", r"\1***", text)
        # 2. Bare literal key anywhere else (only if non-empty to avoid
        #    replacing the empty string everywhere).
        if self.api_key:
            redacted = redacted.replace(self.api_key, "***")
        return redacted

    def _bars_url(self, symbol: str, start: date, end: date, freq: str) -> str:
        mult, timespan = _FREQ_MAP.get(freq, (1, "minute"))
        return (
            f"{self._host}/v2/aggs/ticker/{symbol}"
            f"/range/{mult}/{timespan}"
            f"/{start.isoformat()}/{end.isoformat()}"
        )

    def _base_params(self) -> dict[str, str]:
        return {
            "apiKey": self.api_key,
            "adjusted": "true",
            "sort": "asc",
            "limit": "50000",
        }

    def _parse_response(self, rows: list[dict]) -> pd.DataFrame:
        """Translate a list of raw bar dicts into the canonical OHLCV panel."""
        if not rows:
            return _empty_bars()
        df = pd.DataFrame(rows)
        out = pd.DataFrame(
            {
                "open": df["o"].astype(float),
                "high": df["h"].astype(float),
                "low": df["l"].astype(float),
                "close": df["c"].astype(float),
                "volume": df["v"].astype("int64"),
            }
        )
        # t is epoch milliseconds UTC
        idx = pd.to_datetime(df["t"], unit="ms", utc=True)
        idx.name = "timestamp"
        out.index = pd.DatetimeIndex(idx)
        return out.sort_index()

    async def get_bars(
        self, symbol: str, start: date, end: date, freq: str = "1m"
    ) -> pd.DataFrame:
        url = self._bars_url(symbol, start, end, freq)
        params = self._base_params()

        async with httpx.AsyncClient(timeout=30.0) as cli:
            all_rows: list[dict] = []
            last_exc: Exception | None = None

            for attempt in range(_MAX_RETRIES):
                try:
                    resp = await cli.get(url, params=params)
                    status = resp.status_code

                    # 5xx and rate-limit (429) are retryable
                    if status in _RETRYABLE_STATUS:
                        raise httpx.HTTPStatusError(
                            f"retryable error {status}",
                            request=resp.request,
                            response=resp,
                        )

                    # Other 4xx (401, 403, 404…) — not transient, raise immediately
                    if 400 <= status < 500:
                        resp.raise_for_status()

                    resp.raise_for_status()
                    payload = resp.json()

                    # Accumulate first-page results
                    all_rows.extend(payload.get("results") or [])

                    # Pagination: follow next_url until gone
                    next_url: str | None = payload.get("next_url")
                    while next_url:
                        # next_url does NOT include apiKey — append it
                        sep = "&" if "?" in next_url else "?"
                        paginated_url = f"{next_url}{sep}apiKey={self.api_key}"
                        page_resp = await cli.get(paginated_url)
                        if page_resp.status_code in _RETRYABLE_STATUS:
                            # surface as retryable by re-raising the outer loop
                            raise httpx.HTTPStatusError(
                                f"retryable error {page_resp.status_code}",
                                request=page_resp.request,
                                response=page_resp,
                            )
                        page_resp.raise_for_status()
                        page_payload = page_resp.json()
                        all_rows.extend(page_payload.get("results") or [])
                        next_url = page_payload.get("next_url")

                    return self._parse_response(all_rows)

                except (httpx.HTTPStatusError, httpx.TransportError) as exc:
                    # Non-retryable 4xx (not 429): raise immediately, but
                    # REDACT the message — httpx embeds the full request URL
                    # (incl. ?apiKey=<key>) in its str(), so a bare `raise`
                    # would leak the credential into exception text / artifacts.
                    if (
                        isinstance(exc, httpx.HTTPStatusError)
                        and exc.response.status_code not in _RETRYABLE_STATUS
                        and 400 <= exc.response.status_code < 500
                    ):
                        raise httpx.HTTPStatusError(
                            self._redact(str(exc)),
                            request=exc.request,
                            response=exc.response,
                        ) from None

                    last_exc = exc
                    if attempt == _MAX_RETRIES - 1:
                        break
                    await asyncio.sleep(_BACKOFF_BASE * (2**attempt))

            # Redact last_exc — for HTTPStatusError its str() carries the
            # apiKey-bearing URL; never persist the raw key.
            raise RuntimeError(
                f"get_bars failed for {symbol}: {self._redact(str(last_exc))}"
            )

    async def get_bars_batch(
        self, symbols: list[str], start: date, end: date, freq: str = "1m"
    ) -> dict[str, pd.DataFrame]:
        results = await asyncio.gather(
            *[self.get_bars(s, start, end, freq) for s in symbols]
        )
        return dict(zip(symbols, results))


def _empty_bars() -> pd.DataFrame:
    idx = pd.DatetimeIndex([], tz="UTC", name="timestamp")
    dtypes = {
        "open": float,
        "high": float,
        "low": float,
        "close": float,
        "volume": "int64",
    }
    return pd.DataFrame(
        {c: pd.Series(dtype=dt) for c, dt in dtypes.items()},
        index=idx,
    )
