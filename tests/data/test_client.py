from datetime import date

import httpx
import pandas as pd
import pytest
import respx

from alpha.data.client import MassiveAPIClient, BARS_ENDPOINT


def _fake_payload():
    # Shape matches the PLACEHOLDER schema in _parse_response.
    return {
        "results": [
            {"t": "2024-01-02T14:30:00Z", "o": 100.0, "h": 101.0, "l": 99.5, "c": 100.5, "v": 1000},
            {"t": "2024-01-02T14:31:00Z", "o": 100.5, "h": 101.5, "l": 100.0, "c": 101.0, "v": 1200},
        ]
    }


@respx.mock
@pytest.mark.asyncio
async def test_get_bars_parses_into_utc_panel():
    respx.get(url__regex=rf".*{BARS_ENDPOINT.format(symbol='AAPL')}.*").mock(
        return_value=httpx.Response(200, json=_fake_payload())
    )
    client = MassiveAPIClient(api_key="k")
    df = await client.get_bars("AAPL", date(2024, 1, 2), date(2024, 1, 2))
    assert list(df.columns) == ["open", "high", "low", "close", "volume"]
    assert df.index.name == "timestamp"
    assert str(df.index.tz) == "UTC"
    assert len(df) == 2
    assert df["close"].iloc[0] == 100.5
    assert df["volume"].dtype == "int64"


@respx.mock
@pytest.mark.asyncio
async def test_get_bars_4xx_not_retried():
    route = respx.get(url__regex=rf".*{BARS_ENDPOINT.format(symbol='AAPL')}.*").mock(
        return_value=httpx.Response(404)
    )
    client = MassiveAPIClient(api_key="k")
    with pytest.raises(httpx.HTTPStatusError):
        await client.get_bars("AAPL", date(2024, 1, 2), date(2024, 1, 2))
    assert route.call_count == 1


@respx.mock
@pytest.mark.asyncio
async def test_get_bars_retries_then_succeeds():
    route = respx.get(url__regex=rf".*{BARS_ENDPOINT.format(symbol='AAPL')}.*")
    route.side_effect = [
        httpx.Response(503),
        httpx.Response(503),
        httpx.Response(200, json=_fake_payload()),
    ]
    client = MassiveAPIClient(api_key="k")
    df = await client.get_bars("AAPL", date(2024, 1, 2), date(2024, 1, 2))
    assert len(df) == 2
    assert route.call_count == 3


@respx.mock
@pytest.mark.asyncio
async def test_get_bars_batch_returns_dict():
    for sym in ["AAA", "BBB"]:
        respx.get(url__regex=rf".*{BARS_ENDPOINT.format(symbol=sym)}.*").mock(
            return_value=httpx.Response(200, json=_fake_payload())
        )
    client = MassiveAPIClient(api_key="k")
    out = await client.get_bars_batch(["AAA", "BBB"], date(2024, 1, 2), date(2024, 1, 2))
    assert set(out.keys()) == {"AAA", "BBB"}
    assert all(isinstance(v, pd.DataFrame) for v in out.values())


@respx.mock
@pytest.mark.asyncio
async def test_auth_header_sent():
    captured = {}

    def _capture(request):
        captured["auth"] = request.headers.get("Authorization")
        return httpx.Response(200, json=_fake_payload())

    respx.get(url__regex=rf".*{BARS_ENDPOINT.format(symbol='AAA')}.*").mock(side_effect=_capture)
    client = MassiveAPIClient(api_key="secret")
    await client.get_bars("AAA", date(2024, 1, 2), date(2024, 1, 2))
    assert captured["auth"] == "Bearer secret"
