"""Tests for MassiveAPIClient against the real Polygon-style wire format.

All tests are offline — respx-mocked, no real network calls.
"""
from datetime import date

import httpx
import pandas as pd
import pytest
import respx

from alpha.data.client import MassiveAPIClient


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_T1_MS = 1704202200000   # 2024-01-02T14:30:00Z in epoch milliseconds
_T2_MS = 1704202260000   # 2024-01-02T14:31:00Z in epoch milliseconds


def _fake_payload(*, next_url: str | None = None) -> dict:
    """Single-page Polygon-style response with two 1-minute bars."""
    payload: dict = {
        "ticker": "AAPL",
        "queryCount": 2,
        "resultsCount": 2,
        "adjusted": True,
        "results": [
            {
                "t": _T1_MS,
                "o": 100.0,
                "h": 101.0,
                "l": 99.5,
                "c": 100.5,
                "v": 1000,
                "vw": 100.25,
                "n": 120,
            },
            {
                "t": _T2_MS,
                "o": 100.5,
                "h": 101.5,
                "l": 100.0,
                "c": 101.0,
                "v": 1200,
                "vw": 100.75,
                "n": 140,
            },
        ],
        "status": "OK",
        "request_id": "abc123",
    }
    if next_url is not None:
        payload["next_url"] = next_url
    return payload


def _aggs_url(symbol: str) -> str:
    """Match the real /v2/aggs path for a given symbol."""
    return f"https://api.massive.com/v2/aggs/ticker/{symbol}/range/1/minute"


# ---------------------------------------------------------------------------
# Parsing: t(ms) → UTC timestamp, correct columns, volume int64
# ---------------------------------------------------------------------------


@respx.mock
@pytest.mark.asyncio
async def test_get_bars_parses_into_utc_panel():
    respx.get(url__regex=rf".*{_aggs_url('AAPL')}.*").mock(
        return_value=httpx.Response(200, json=_fake_payload())
    )
    client = MassiveAPIClient(api_key="testkey")
    df = await client.get_bars("AAPL", date(2024, 1, 2), date(2024, 1, 2))

    assert list(df.columns) == ["open", "high", "low", "close", "volume"]
    assert df.index.name == "timestamp"
    assert str(df.index.tz) == "UTC"
    assert len(df) == 2

    # Verify epoch-ms → UTC mapping
    expected_ts0 = pd.Timestamp(_T1_MS, unit="ms", tz="UTC")
    assert df.index[0] == expected_ts0

    assert df["close"].iloc[0] == 100.5
    assert df["volume"].dtype == "int64"
    assert df["open"].dtype == float


# ---------------------------------------------------------------------------
# Auth: apiKey query param, NO Authorization header
# ---------------------------------------------------------------------------


@respx.mock
@pytest.mark.asyncio
async def test_auth_uses_api_key_query_param_not_bearer_header():
    captured: dict = {}

    def _capture(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["auth_header"] = request.headers.get("Authorization")
        return httpx.Response(200, json=_fake_payload())

    respx.get(url__regex=rf".*{_aggs_url('AAA')}.*").mock(side_effect=_capture)
    client = MassiveAPIClient(api_key="secret_key_123")
    await client.get_bars("AAA", date(2024, 1, 2), date(2024, 1, 2))

    # apiKey must be a query parameter
    assert "apiKey=secret_key_123" in captured["url"]
    # No Authorization / Bearer header should be present
    assert captured["auth_header"] is None


# ---------------------------------------------------------------------------
# 4xx not retried: 401 raises immediately after 1 call
# ---------------------------------------------------------------------------


@respx.mock
@pytest.mark.asyncio
async def test_get_bars_401_not_retried():
    route = respx.get(url__regex=rf".*{_aggs_url('AAPL')}.*").mock(
        return_value=httpx.Response(401, json={"status": "ERROR", "error": "Unauthorized"})
    )
    client = MassiveAPIClient(api_key="bad_key")
    with pytest.raises(httpx.HTTPStatusError):
        await client.get_bars("AAPL", date(2024, 1, 2), date(2024, 1, 2))
    assert route.call_count == 1


@respx.mock
@pytest.mark.asyncio
async def test_get_bars_403_not_retried():
    route = respx.get(url__regex=rf".*{_aggs_url('AAPL')}.*").mock(
        return_value=httpx.Response(403, json={"status": "ERROR", "error": "Forbidden"})
    )
    client = MassiveAPIClient(api_key="bad_key")
    with pytest.raises(httpx.HTTPStatusError):
        await client.get_bars("AAPL", date(2024, 1, 2), date(2024, 1, 2))
    assert route.call_count == 1


# ---------------------------------------------------------------------------
# 429 is retried then succeeds
# ---------------------------------------------------------------------------


@respx.mock
@pytest.mark.asyncio
async def test_get_bars_429_retried_then_succeeds():
    route = respx.get(url__regex=rf".*{_aggs_url('AAPL')}.*")
    route.side_effect = [
        httpx.Response(429, json={"status": "ERROR", "error": "rate limit"}),
        httpx.Response(200, json=_fake_payload()),
    ]
    client = MassiveAPIClient(api_key="testkey")
    df = await client.get_bars("AAPL", date(2024, 1, 2), date(2024, 1, 2))
    assert len(df) == 2
    assert route.call_count == 2


# ---------------------------------------------------------------------------
# 5xx retries then succeeds
# ---------------------------------------------------------------------------


@respx.mock
@pytest.mark.asyncio
async def test_get_bars_5xx_retries_then_succeeds():
    route = respx.get(url__regex=rf".*{_aggs_url('AAPL')}.*")
    route.side_effect = [
        httpx.Response(503),
        httpx.Response(503),
        httpx.Response(200, json=_fake_payload()),
    ]
    client = MassiveAPIClient(api_key="testkey")
    df = await client.get_bars("AAPL", date(2024, 1, 2), date(2024, 1, 2))
    assert len(df) == 2
    assert route.call_count == 3


# ---------------------------------------------------------------------------
# Empty results: OK status with no data → empty frame, no crash
# ---------------------------------------------------------------------------


@respx.mock
@pytest.mark.asyncio
async def test_get_bars_empty_results_returns_empty_frame():
    empty_payload = {
        "ticker": "AAPL",
        "queryCount": 0,
        "resultsCount": 0,
        "adjusted": True,
        "results": [],
        "status": "OK",
        "request_id": "xyz",
    }
    respx.get(url__regex=rf".*{_aggs_url('AAPL')}.*").mock(
        return_value=httpx.Response(200, json=empty_payload)
    )
    client = MassiveAPIClient(api_key="testkey")
    df = await client.get_bars("AAPL", date(2024, 1, 2), date(2024, 1, 2))

    assert df.empty
    assert list(df.columns) == ["open", "high", "low", "close", "volume"]
    assert df.index.name == "timestamp"
    assert str(df.index.tz) == "UTC"
    assert df["volume"].dtype == "int64"


@respx.mock
@pytest.mark.asyncio
async def test_get_bars_missing_results_key_returns_empty_frame():
    """status=OK but 'results' key is absent entirely — no crash."""
    payload = {"ticker": "AAPL", "queryCount": 0, "resultsCount": 0,
               "status": "OK", "request_id": "xyz"}
    respx.get(url__regex=rf".*{_aggs_url('AAPL')}.*").mock(
        return_value=httpx.Response(200, json=payload)
    )
    client = MassiveAPIClient(api_key="testkey")
    df = await client.get_bars("AAPL", date(2024, 1, 2), date(2024, 1, 2))
    assert df.empty
    assert list(df.columns) == ["open", "high", "low", "close", "volume"]


# ---------------------------------------------------------------------------
# Pagination: next_url fetched and results concatenated
# ---------------------------------------------------------------------------


@respx.mock
@pytest.mark.asyncio
async def test_get_bars_pagination_concatenates_results():
    """When next_url is present the client fetches it and concatenates results."""
    page2_url = "https://api.massive.com/v2/aggs/ticker/AAPL/range/1/minute/2024-01-02/2024-01-02?cursor=abc"

    # Page 2 bar times
    _T3_MS = _T2_MS + 60_000  # one minute after T2

    page2_payload = {
        "ticker": "AAPL",
        "queryCount": 1,
        "resultsCount": 1,
        "adjusted": True,
        "results": [{"t": _T3_MS, "o": 101.0, "h": 102.0, "l": 100.5, "c": 101.5, "v": 900, "vw": 101.25, "n": 80}],
        "status": "OK",
        "request_id": "page2",
    }

    # First request: /v2/aggs path with next_url
    respx.get(url__regex=rf".*{_aggs_url('AAPL')}.*cursor.*").mock(
        return_value=httpx.Response(200, json=page2_payload)
    )
    respx.get(url__regex=rf".*{_aggs_url('AAPL')}.*").mock(
        return_value=httpx.Response(200, json=_fake_payload(next_url=page2_url))
    )

    client = MassiveAPIClient(api_key="testkey")
    df = await client.get_bars("AAPL", date(2024, 1, 2), date(2024, 1, 2))

    # Should have all 3 bars (2 from page 1 + 1 from page 2)
    assert len(df) == 3
    assert list(df.columns) == ["open", "high", "low", "close", "volume"]
    # Sorted ascending
    assert df.index[0] < df.index[1] < df.index[2]


# ---------------------------------------------------------------------------
# batch returns dict
# ---------------------------------------------------------------------------


@respx.mock
@pytest.mark.asyncio
async def test_get_bars_batch_returns_dict():
    for sym in ["AAA", "BBB"]:
        respx.get(url__regex=rf".*{_aggs_url(sym)}.*").mock(
            return_value=httpx.Response(200, json=_fake_payload())
        )
    client = MassiveAPIClient(api_key="testkey")
    out = await client.get_bars_batch(
        ["AAA", "BBB"], date(2024, 1, 2), date(2024, 1, 2)
    )
    assert set(out.keys()) == {"AAA", "BBB"}
    assert all(isinstance(v, pd.DataFrame) for v in out.values())
    assert all(len(v) == 2 for v in out.values())


# ---------------------------------------------------------------------------
# URL structure: host derived from base_url, /v3 prefix dropped for /v2 bars
# ---------------------------------------------------------------------------


@respx.mock
@pytest.mark.asyncio
async def test_bars_url_uses_v2_aggs_not_v3_path():
    """base_url=https://api.massive.com/v3 still routes bars to /v2/aggs."""
    captured: dict = {}

    def _capture(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        return httpx.Response(200, json=_fake_payload())

    # Match any URL that has /v2/aggs (not /v3/...)
    respx.get(url__regex=r".*api\.massive\.com.*").mock(side_effect=_capture)

    client = MassiveAPIClient(
        api_key="k", base_url="https://api.massive.com/v3"
    )
    await client.get_bars("TSLA", date(2024, 1, 2), date(2024, 1, 2))

    assert "/v2/aggs/ticker/TSLA" in captured["url"]
    assert "/v3" not in captured["url"].split("?")[0]


# ---------------------------------------------------------------------------
# Credential safety: apiKey must NEVER appear in raised exception messages
# ---------------------------------------------------------------------------

_SECRET = "super_secret_api_key_abc123"


@respx.mock
@pytest.mark.asyncio
async def test_4xx_error_message_redacts_api_key():
    """A 401 (whose httpx error embeds the apiKey-bearing URL) must raise an
    exception whose str() does NOT contain the real key."""
    respx.get(url__regex=rf".*{_aggs_url('AAPL')}.*").mock(
        return_value=httpx.Response(401, json={"status": "ERROR", "error": "bad key"})
    )
    client = MassiveAPIClient(api_key=_SECRET)
    with pytest.raises(httpx.HTTPStatusError) as exc_info:
        await client.get_bars("AAPL", date(2024, 1, 2), date(2024, 1, 2))

    msg = str(exc_info.value)
    # The real key must be scrubbed; the redaction marker must be present.
    assert _SECRET not in msg
    assert "apiKey=***" in msg
    # Sanity: the underlying URL did carry the key (so this test is meaningful).
    assert _SECRET in str(exc_info.value.request.url)


@respx.mock
@pytest.mark.asyncio
async def test_persistent_failure_runtimeerror_redacts_api_key():
    """After exhausting retries, the RuntimeError message must not leak the key."""
    respx.get(url__regex=rf".*{_aggs_url('AAPL')}.*").mock(
        return_value=httpx.Response(503)
    )
    client = MassiveAPIClient(api_key=_SECRET)
    with pytest.raises(RuntimeError) as exc_info:
        await client.get_bars("AAPL", date(2024, 1, 2), date(2024, 1, 2))

    msg = str(exc_info.value)
    assert _SECRET not in msg
    assert "get_bars failed for AAPL" in msg


def test_redact_helper_scrubs_query_and_literal():
    """_redact scrubs both the apiKey=<value> query form and the bare literal."""
    client = MassiveAPIClient(api_key=_SECRET)
    text = (
        f"GET https://api.massive.com/v2/aggs/ticker/AAPL/range/1/minute/"
        f"2024-01-02/2024-01-02?apiKey={_SECRET}&adjusted=true raised; "
        f"key was {_SECRET}"
    )
    out = client._redact(text)
    assert _SECRET not in out
    assert "apiKey=***" in out
    # The bare literal occurrence is also scrubbed.
    assert out.endswith("key was ***")
