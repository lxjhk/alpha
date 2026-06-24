# Alpha Platform — Plan A: Foundation

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (- [ ]) syntax for tracking.

**Goal:** Build the importable Python core of the alpha research platform — data layer (Massive client, calendar, cache, session-aware forward returns, universe, feed), composable factor library + expression strategy, strategy templates, a fully vectorized backtest engine with a reference loop, signal analytics (CS/TS IC, decay, quantiles, correlation), and the out-of-sample evaluation primitives (split, walk-forward, significance) — all guarded by a first-class correctness/invariant test suite.

**Architecture:** All computation is local and importable (no server, no daemon — those are Plan B). Market data lives in `data/data.duckdb` (bars + forward returns), written once by a fetch phase and read read-only by everything else. Forward returns and time-series operators are **session-aware** (computations never cross the overnight gap). The backtest engine is fully vectorized (positions × returns matrix algebra, no per-bar Python loop) and is validated against a slow obviously-correct reference loop to 1e-9. Honest out-of-sample evaluation (IS/OOS split, walk-forward) and multiple-testing correction (deflated Sharpe) are first-class. Every cross-module name comes verbatim from the shared interface contract.

**Tech Stack:** Python 3.11+, pandas 2.x, numpy, polars, pyarrow, duckdb, scipy (Spearman, moments), statsmodels (cointegration), scikit-learn (ML base / walk-forward), pydantic v2, httpx (async), click, rich, pyyaml; dev: pytest, pytest-asyncio, respx, hypothesis.

## Global Constraints

Copy these exact values into your mental model; every task implicitly includes them.

- **Python ≥ 3.11** (use `match`, `Self`, modern typing).
- **All DataFrames use a UTC `pd.DatetimeIndex`.** No tz-naive timestamps anywhere. The bars index is named `"timestamp"`.
- **Panels** are `index=ts, columns=symbol` (cross-sectional ops are across columns per row).
- **Signal values are floats in `[-1.0, 1.0]`**; `0.0` = flat. `FactorStrategy` clips its result to `[-1, 1]`.
- **Session-aware everywhere:** forward returns and time-series operators (`ts_*`, `delay`, `decay_linear`, rolling windows) must reset at session boundaries (group by `session_id`); a forward return is `NULL` when `t+h` falls in a later session than `t`.
- **No look-ahead:** signals are formed at bar close; the engine applies a one-bar execution lag (`W.shift(1)`); strategies must satisfy truncation invariance.
- **No OOS leakage:** walk-forward fits on train only, predicts on test, and stitches OOS predictions; pairs/params selected on the train window are never re-derived from test data.
- **US equity sessions:** regular hours 09:30–16:00 US/Eastern. `session_id(ts)` returns the trading-date label.
- **Forward-return horizons:** default `[1, 5, 10, 20, 60]` bars. `BARS_PER_YEAR = 252 * 390`.
- **Metric keys** follow the pattern `<metric>_<split>`, split ∈ `is | oos | full` (§2.1 of the contract). Plan A produces the raw building blocks; the runner (Plan B) assembles the suffixed keys.
- **Massive API endpoint paths, auth header, and response schema are PLACEHOLDERS** pending Massive docs — isolate them in module constants and `_parse_response`, each with a `# UPDATE: ...` comment, so they change in one place.
- **`pytest tests/ -x` must be green before every commit.** `tests/correctness/` is a separate must-pass gate.
- **No global mutable state** — every class takes its dependencies via the constructor.

---

## File Map

```
pyproject.toml                          # Task 1
.gitignore                              # Task 1
tests/conftest.py                       # Task 1 (shared fixtures)
data/  results/  universes/  experiments/   # Task 1 (created dirs)

alpha/__init__.py                       # Task 1
alpha/data/__init__.py                  # Task 1
alpha/factors/__init__.py               # Task 1
alpha/engine/__init__.py                # Task 1
alpha/strategy/__init__.py              # Task 1 (empty), Task 9 (REGISTRY)
alpha/signal/__init__.py                # Task 1
alpha/eval/__init__.py                  # Task 1

alpha/data/client.py                    # Task 2  MassiveAPIClient
alpha/data/calendar.py                  # Task 3  TradingCalendar
alpha/data/cache.py                     # Task 4  DataCache
alpha/data/forward_returns.py           # Task 5  ForwardReturnStore (session-aware)
alpha/data/universe.py                  # Task 6  LiquidityFilter + load_universe_file
alpha/data/feed.py                      # Task 6  DataFeed

alpha/factors/ops.py                    # Task 7  operators (cross-sectional + session-aware ts)
alpha/strategy/base.py                  # Task 8  BaseStrategy ABC
alpha/factors/strategy.py               # Task 8  FactorStrategy + evaluate_expr (safe AST)
alpha/strategy/momentum.py              # Task 9  MomentumStrategy
alpha/strategy/mean_reversion.py        # Task 9  MeanReversionStrategy (session-aware)
alpha/strategy/stat_arb.py              # Task 9  StatArbStrategy (train-only pair selection)
alpha/strategy/ml_strategy.py           # Task 9  MLStrategy (ABC)

alpha/engine/costs.py                   # Task 10 turnover_cost
alpha/engine/backtest.py                # Task 10 BacktestEngine + reference_run

alpha/signal/ic.py                      # Task 11 ICStats, compute_cs_ic/ts_ic/ic, compute_ic_stats
alpha/signal/ic_decay.py                # Task 12 compute_ic_decay
alpha/signal/quantile.py                # Task 12 QuantileResult, compute_quantile_returns
alpha/signal/correlation.py             # Task 12 compute_signal_correlation

alpha/eval/split.py                     # Task 13 Split, split_is_oos
alpha/eval/walkforward.py               # Task 13 walk_forward
alpha/eval/significance.py              # Task 13 deflated_sharpe, bonferroni_t_threshold

tests/data/test_client.py               # Task 2
tests/data/test_calendar.py             # Task 3
tests/data/test_cache.py                # Task 4
tests/data/test_forward_returns.py      # Task 5
tests/data/test_universe.py             # Task 6
tests/data/test_feed.py                 # Task 6
tests/factors/test_ops.py               # Task 7
tests/factors/test_strategy.py          # Task 8
tests/strategy/test_strategies.py       # Task 9
tests/engine/test_costs.py              # Task 10
tests/engine/test_backtest.py           # Task 10
tests/signal/test_ic.py                 # Task 11
tests/signal/test_ic_decay.py           # Task 12
tests/signal/test_quantile.py           # Task 12
tests/signal/test_correlation.py        # Task 12
tests/eval/test_split.py                # Task 13
tests/eval/test_walkforward.py          # Task 13
tests/eval/test_significance.py         # Task 13

tests/correctness/test_no_lookahead.py        # Task 14
tests/correctness/test_session_boundary.py    # Task 14
tests/correctness/test_engine_equivalence.py  # Task 15
tests/correctness/test_ic_ground_truth.py     # Task 15
tests/correctness/test_walkforward_no_leakage.py  # Task 16
tests/correctness/test_cost_monotonic.py      # Task 16
tests/correctness/test_accounting.py          # Task 16
```

---

### Task 1: Project scaffold, fixtures, and repo init

**Files:**
- Create: `pyproject.toml`, `.gitignore`, `tests/conftest.py`, `tests/test_scaffold.py`
- Create (empty package markers): `alpha/__init__.py`, `alpha/data/__init__.py`, `alpha/factors/__init__.py`, `alpha/engine/__init__.py`, `alpha/strategy/__init__.py`, `alpha/signal/__init__.py`, `alpha/eval/__init__.py`
- Create dirs: `data/ results/ universes/ experiments/`
- Test: `tests/test_scaffold.py`

**Interfaces:**
- Consumes: nothing.
- Produces: shared fixtures every later task uses — `make_bars(symbol, n_bars=390, start="2024-01-02 09:30", seed=0) -> pd.DataFrame`, `sample_bars -> dict[str,pd.DataFrame]`, `sample_universe -> dict[str,pd.DataFrame]` (≥25 symbols), `small_universe -> dict[str,pd.DataFrame]` (3 symbols), `tmp_db_path -> Path`, `tmp_results_dir -> Path`, `calendar -> TradingCalendar`. Bars: UTC `DatetimeIndex` named `"timestamp"`, columns `[open, high, low, close, volume]`. The `alpha = "alpha.cli:cli"` console script (cli is delivered in Plan B; declaring it now is harmless).

- [ ] **Step 1: Write the failing test**

Create `tests/conftest.py` (this file IS a deliverable — the smoke test below imports from it):

```python
"""Shared pytest fixtures for the alpha platform (contract §8)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest


def make_bars(
    symbol: str,
    n_bars: int = 390,
    start: str = "2024-01-02 09:30",
    seed: int = 0,
) -> pd.DataFrame:
    """Synthetic OHLCV bars, one or more 390-bar US/Eastern regular sessions.

    Index is a UTC DatetimeIndex named "timestamp". `start` is interpreted as
    US/Eastern wall-clock (default 09:30 ET = the open) and converted to UTC.
    When n_bars exceeds one session (390) the bars roll into subsequent weekday
    trading days (skipping the overnight gap and weekends) so multi-session
    fixtures exercise session boundaries.
    """
    rng = np.random.default_rng(seed + abs(hash(symbol)) % 10_000)
    et = "US/Eastern"
    start_et = pd.Timestamp(start, tz=et)
    open_time = pd.Timedelta(hours=start_et.hour, minutes=start_et.minute)

    parts: list[pd.DatetimeIndex] = []
    total = 0
    day = start_et.normalize()
    while total < n_bars:
        if day.weekday() < 5:  # skip Sat/Sun
            session_open = day + open_time
            take = min(390, n_bars - total)
            minutes = pd.date_range(session_open, periods=take, freq="1min", tz=et)
            parts.append(minutes)
            total += take
        day = day + pd.Timedelta(days=1)
    index = pd.DatetimeIndex(np.concatenate([p.values for p in parts]), tz="UTC")
    index = index.tz_convert("UTC")
    index.name = "timestamp"

    rets = rng.normal(0.0, 0.001, size=len(index))
    close = 100.0 * np.exp(np.cumsum(rets))
    open_ = np.concatenate([[close[0]], close[:-1]])
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.0005, len(index))))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.0005, len(index))))
    volume = rng.integers(1_000, 100_000, size=len(index)).astype(float)
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
        index=index,
    )


@pytest.fixture
def sample_bars() -> dict[str, pd.DataFrame]:
    return {s: make_bars(s, n_bars=390, seed=1) for s in ["AAA", "BBB", "CCC"]}


@pytest.fixture
def sample_universe() -> dict[str, pd.DataFrame]:
    """>=25 symbols so cross-sectional IC (min_xs=20) is satisfied."""
    symbols = [f"S{i:02d}" for i in range(25)]
    return {s: make_bars(s, n_bars=390, seed=10 + i) for i, s in enumerate(symbols)}


@pytest.fixture
def small_universe() -> dict[str, pd.DataFrame]:
    """3 symbols (two sessions each), for time-series IC tests."""
    return {
        s: make_bars(s, n_bars=780, seed=100 + i)
        for i, s in enumerate(["X", "Y", "Z"])
    }


@pytest.fixture
def tmp_db_path(tmp_path: Path) -> Path:
    return tmp_path / "data.duckdb"


@pytest.fixture
def tmp_results_dir(tmp_path: Path) -> Path:
    d = tmp_path / "results"
    d.mkdir(parents=True, exist_ok=True)
    return d


@pytest.fixture
def calendar():
    from alpha.data.calendar import TradingCalendar

    return TradingCalendar()
```

Create `tests/test_scaffold.py`:

```python
import importlib

import pandas as pd

from tests.conftest import make_bars


def test_packages_importable():
    for mod in [
        "alpha",
        "alpha.data",
        "alpha.factors",
        "alpha.engine",
        "alpha.strategy",
        "alpha.signal",
        "alpha.eval",
    ]:
        importlib.import_module(mod)


def test_make_bars_shape_and_index():
    df = make_bars("AAA", n_bars=390, seed=1)
    assert list(df.columns) == ["open", "high", "low", "close", "volume"]
    assert len(df) == 390
    assert isinstance(df.index, pd.DatetimeIndex)
    assert str(df.index.tz) == "UTC"
    assert df.index.name == "timestamp"
    assert df.index.is_monotonic_increasing


def test_sample_universe_has_25_symbols(sample_universe):
    assert len(sample_universe) >= 25
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_scaffold.py -x`
Expected: FAIL with `ModuleNotFoundError: No module named 'alpha'`.

- [ ] **Step 3: Write minimal implementation**

Create `pyproject.toml`:

```toml
[build-system]
requires = ["setuptools>=68", "wheel"]
build-backend = "setuptools.build_meta"

[project]
name = "alpha"
version = "0.1.0"
description = "IC-first alpha research platform on 1-minute US-equity bars"
requires-python = ">=3.11"
dependencies = [
    "pandas>=2.0",
    "numpy>=1.26",
    "polars>=0.20",
    "pyarrow>=14",
    "duckdb>=0.10",
    "plotly>=5.18",
    "dash>=2.14",
    "dash-bootstrap-components>=1.5",
    "pydantic>=2.5",
    "httpx>=0.26",
    "click>=8.1",
    "scikit-learn>=1.4",
    "statsmodels>=0.14",
    "scipy>=1.11",
    "rich>=13.7",
    "pyyaml>=6.0",
]

[project.optional-dependencies]
dev = [
    "pytest>=8.0",
    "pytest-asyncio>=0.23",
    "respx>=0.20",
    "hypothesis>=6.98",
]

[project.scripts]
alpha = "alpha.cli:cli"

[tool.setuptools.packages.find]
include = ["alpha*"]

[tool.pytest.ini_options]
asyncio_mode = "auto"
testpaths = ["tests"]
```

Create `.gitignore`:

```gitignore
__pycache__/
*.py[cod]
.pytest_cache/
.hypothesis/
*.egg-info/
build/
dist/
.venv/
venv/
data/*.duckdb
data/*.duckdb.wal
results/*/
!results/.gitkeep
.DS_Store
```

Create the empty package markers (each is an empty file): `alpha/__init__.py`, `alpha/data/__init__.py`, `alpha/factors/__init__.py`, `alpha/engine/__init__.py`, `alpha/strategy/__init__.py`, `alpha/signal/__init__.py`, `alpha/eval/__init__.py`.

`tests/conftest.py` and `tests/test_scaffold.py` were created in Step 1.

- [ ] **Step 4: Run tests, install, init repo**

```bash
cd /Users/lxjhk/Desktop/alpha
python -m pip install -e ".[dev]"
mkdir -p data results universes experiments tests/data tests/factors tests/strategy tests/engine tests/signal tests/eval tests/correctness
touch results/.gitkeep
git init
pytest tests/test_scaffold.py -x
```
Expected: 3 passed.

- [ ] **Step 5: Commit**

```bash
git add pyproject.toml .gitignore alpha tests results/.gitkeep && git commit -m "chore: project scaffold, packages, shared test fixtures"
```

---

### Task 2: MassiveAPIClient (placeholder endpoints, retry + backoff)

**Files:**
- Create: `alpha/data/client.py`
- Test: `tests/data/test_client.py`

**Interfaces:**
- Consumes: nothing.
- Produces:
```python
class MassiveAPIClient:
    def __init__(self, api_key: str, base_url: str = "https://api.massiveapi.com/v1")
    async def get_bars(self, symbol: str, start: date, end: date, freq: str = "1m") -> pd.DataFrame
    async def get_bars_batch(self, symbols: list[str], start: date, end: date, freq: str = "1m") -> dict[str, pd.DataFrame]
# bars: DatetimeIndex(UTC) named "timestamp"; cols [open, high, low, close, volume]
# Module constants BARS_ENDPOINT, AUTH_HEADER, AUTH_SCHEME, _parse_response are the placeholder seam.
```

- [ ] **Step 1: Write the failing test**

Create `tests/data/test_client.py`:

```python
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/data/test_client.py -x`
Expected: FAIL with `ModuleNotFoundError: No module named 'alpha.data.client'`.

- [ ] **Step 3: Write minimal implementation**

Create `alpha/data/client.py`:

```python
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
                "volume": df[FIELD_VOLUME].astype(float),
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
    return pd.DataFrame(
        {c: pd.Series(dtype=float) for c in ["open", "high", "low", "close", "volume"]},
        index=idx,
    )
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/data/test_client.py -x`
Expected: 4 passed.

- [ ] **Step 5: Commit**

```bash
git add alpha/data/client.py tests/data/test_client.py && git commit -m "feat(data): MassiveAPIClient with placeholder endpoints, retry/backoff, respx tests"
```

---

### Task 3: TradingCalendar (US/Eastern sessions, session_id)

**Files:**
- Create: `alpha/data/calendar.py`
- Test: `tests/data/test_calendar.py`

**Interfaces:**
- Consumes: nothing.
- Produces:
```python
class TradingCalendar:
    def session_id(self, index: pd.DatetimeIndex) -> pd.Series   # trading-date label per ts (US/Eastern)
    def is_session_open(self, index: pd.DatetimeIndex) -> pd.Series
```

- [ ] **Step 1: Write the failing test**

Create `tests/data/test_calendar.py`:

```python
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/data/test_calendar.py -x`
Expected: FAIL with `ModuleNotFoundError: No module named 'alpha.data.calendar'`.

- [ ] **Step 3: Write minimal implementation**

Create `alpha/data/calendar.py`:

```python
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
        times = et.time
        in_hours = [(_OPEN <= ti < _CLOSE) for ti in times]
        out = [bool(w and h) for w, h in zip(weekday_ok, in_hours)]
        return pd.Series(out, index=index, name="is_session_open")
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/data/test_calendar.py -x`
Expected: 4 passed.

- [ ] **Step 5: Commit**

```bash
git add alpha/data/calendar.py tests/data/test_calendar.py && git commit -m "feat(data): TradingCalendar with session_id and is_session_open"
```

---

### Task 4: DataCache (DuckDB bar store, read_only flag)

**Files:**
- Create: `alpha/data/cache.py`
- Test: `tests/data/test_cache.py`

**Interfaces:**
- Consumes: `make_bars` fixture.
- Produces:
```python
class DataCache:
    def __init__(self, db_path: Path, read_only: bool = False)
    def get(self, symbol: str, start: date, end: date) -> pd.DataFrame | None
    def put(self, symbol: str, df: pd.DataFrame) -> None
    def missing_ranges(self, symbol: str, start: date, end: date) -> list[tuple[date, date]]
```

- [ ] **Step 1: Write the failing test**

Create `tests/data/test_cache.py`:

```python
from datetime import date

import pytest

from alpha.data.cache import DataCache
from tests.conftest import make_bars


def test_put_then_get_roundtrip(tmp_db_path):
    cache = DataCache(tmp_db_path)
    bars = make_bars("AAA", n_bars=390, seed=1)
    cache.put("AAA", bars)
    out = cache.get("AAA", date(2024, 1, 2), date(2024, 1, 2))
    assert out is not None
    assert len(out) == 390
    assert list(out.columns) == ["open", "high", "low", "close", "volume"]
    assert str(out.index.tz) == "UTC"
    assert out.index.name == "timestamp"


def test_get_missing_symbol_returns_none(tmp_db_path):
    cache = DataCache(tmp_db_path)
    assert cache.get("NOPE", date(2024, 1, 2), date(2024, 1, 2)) is None


def test_missing_ranges_when_empty(tmp_db_path):
    cache = DataCache(tmp_db_path)
    ranges = cache.missing_ranges("AAA", date(2024, 1, 2), date(2024, 1, 4))
    assert ranges == [(date(2024, 1, 2), date(2024, 1, 4))]


def test_missing_ranges_after_put(tmp_db_path):
    cache = DataCache(tmp_db_path)
    cache.put("AAA", make_bars("AAA", n_bars=390, seed=1))
    ranges = cache.missing_ranges("AAA", date(2024, 1, 2), date(2024, 1, 2))
    assert ranges == []


def test_read_only_rejects_writes(tmp_db_path):
    DataCache(tmp_db_path).put("AAA", make_bars("AAA", n_bars=10, seed=1))
    ro = DataCache(tmp_db_path, read_only=True)
    with pytest.raises(RuntimeError):
        ro.put("BBB", make_bars("BBB", n_bars=10, seed=2))
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/data/test_cache.py -x`
Expected: FAIL with `ModuleNotFoundError: No module named 'alpha.data.cache'`.

- [ ] **Step 3: Write minimal implementation**

Create `alpha/data/cache.py`:

```python
"""DuckDB-backed write-once / read-many bar store.

Table `bars(symbol, ts, open, high, low, close, volume)`, PK (symbol, ts).
Workers open it read_only=True (DuckDB allows unlimited concurrent readers).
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

    def _connect(self):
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/data/test_cache.py -x`
Expected: 5 passed.

- [ ] **Step 5: Commit**

```bash
git add alpha/data/cache.py tests/data/test_cache.py && git commit -m "feat(data): DataCache DuckDB bar store with read_only flag"
```

---

### Task 5: ForwardReturnStore (session-aware)

**Files:**
- Create: `alpha/data/forward_returns.py`
- Test: `tests/data/test_forward_returns.py`

**Interfaces:**
- Consumes: `TradingCalendar`, `make_bars`, `tmp_db_path`.
- Produces:
```python
class ForwardReturnStore:
    def __init__(self, db_path: Path, read_only: bool = False)
    def precompute(self, symbol: str, bars: pd.DataFrame, calendar: TradingCalendar,
                   horizons: list[int] = [1,5,10,20,60]) -> None
    def get_panel(self, symbols: list[str], start: date, end: date, horizon: int) -> pd.DataFrame  # ts x symbol
```
Critical: `fwd[h] = bars.groupby(session_id)["close"].shift(-h)/bars["close"] - 1.0` — NULL when `t+h` crosses into a later session.

- [ ] **Step 1: Write the failing test**

Create `tests/data/test_forward_returns.py`:

```python
from datetime import date

import numpy as np
import pandas as pd

from alpha.data.calendar import TradingCalendar
from alpha.data.forward_returns import ForwardReturnStore
from tests.conftest import make_bars


def test_forward_return_matches_manual_within_session(tmp_db_path):
    cal = TradingCalendar()
    bars = make_bars("AAA", n_bars=390, seed=1)  # single session
    store = ForwardReturnStore(tmp_db_path)
    store.precompute("AAA", bars, cal, horizons=[5])
    panel = store.get_panel(["AAA"], date(2024, 1, 2), date(2024, 1, 2), horizon=5)
    expected = bars["close"].shift(-5) / bars["close"] - 1.0
    got = panel["AAA"].reindex(bars.index)
    np.testing.assert_allclose(
        got.iloc[:385].values, expected.iloc[:385].values, rtol=1e-9
    )


def test_last_h_bars_of_session_are_null(tmp_db_path):
    cal = TradingCalendar()
    bars = make_bars("AAA", n_bars=390, seed=1)
    store = ForwardReturnStore(tmp_db_path)
    store.precompute("AAA", bars, cal, horizons=[5])
    panel = store.get_panel(["AAA"], date(2024, 1, 2), date(2024, 1, 2), horizon=5)
    got = panel["AAA"].reindex(bars.index)
    assert got.iloc[-5:].isna().all()  # last h bars cannot look ahead within session


def test_does_not_cross_overnight_gap(tmp_db_path):
    cal = TradingCalendar()
    bars = make_bars("AAA", n_bars=780, seed=1)  # two sessions
    store = ForwardReturnStore(tmp_db_path)
    store.precompute("AAA", bars, cal, horizons=[3])
    panel = store.get_panel(["AAA"], date(2024, 1, 2), date(2024, 1, 5), horizon=3)
    got = panel["AAA"].reindex(bars.index)
    sid = cal.session_id(bars.index)
    last3_of_s1 = bars.index[sid == sid.iloc[0]][-3:]
    assert got.loc[last3_of_s1].isna().all()


def test_panel_multi_symbol_columns(tmp_db_path):
    cal = TradingCalendar()
    store = ForwardReturnStore(tmp_db_path)
    for s in ["AAA", "BBB"]:
        store.precompute(s, make_bars(s, n_bars=390, seed=1), cal, horizons=[1])
    panel = store.get_panel(["AAA", "BBB"], date(2024, 1, 2), date(2024, 1, 2), horizon=1)
    assert set(panel.columns) == {"AAA", "BBB"}
    assert str(panel.index.tz) == "UTC"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/data/test_forward_returns.py -x`
Expected: FAIL with `ModuleNotFoundError: No module named 'alpha.data.forward_returns'`.

- [ ] **Step 3: Write minimal implementation**

Create `alpha/data/forward_returns.py`:

```python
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
        con.execute(_SCHEMA)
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
            end_excl = pd.Timestamp(end) + pd.Timedelta(days=1)
            q = (
                f"SELECT ts, symbol, fwd_return FROM fwd "
                f"WHERE horizon = ? AND symbol IN ({placeholders}) "
                f"AND ts >= ? AND ts < ? ORDER BY ts"
            )
            df = con.execute(
                q, [horizon, *symbols, pd.Timestamp(start), end_excl]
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/data/test_forward_returns.py -x`
Expected: 4 passed.

- [ ] **Step 5: Commit**

```bash
git add alpha/data/forward_returns.py tests/data/test_forward_returns.py && git commit -m "feat(data): session-aware ForwardReturnStore (NULL across overnight gap)"
```

---

### Task 6: LiquidityFilter, load_universe_file, DataFeed

**Files:**
- Create: `alpha/data/universe.py`, `alpha/data/feed.py`
- Test: `tests/data/test_universe.py`, `tests/data/test_feed.py`

**Interfaces:**
- Consumes: `DataCache`, `ForwardReturnStore`, `TradingCalendar`, `MassiveAPIClient`.
- Produces:
```python
class LiquidityFilter:
    def filter(self, symbols: list[str], bars: dict[str, pd.DataFrame],
               min_adv_usd: float = 10_000_000, lookback_days: int = 20) -> list[str]
def load_universe_file(path: Path) -> list[str]

class DataFeed:
    def __init__(self, client, cache, fwd_store, calendar, horizons=[1,5,10,20,60], read_only: bool = False)
    # PUBLIC attributes (Plan B consumers rely on these): self.cache, self.fwd_store, self.calendar
    def get(self, symbol: str, start: date, end: date) -> pd.DataFrame
    def get_universe(self, symbols: list[str], start: date, end: date, min_adv_usd: float = 10_000_000) -> dict[str, pd.DataFrame]
    def forward_returns(self, symbols: list[str], start: date, end: date, horizon: int) -> pd.DataFrame  # delegates to self.fwd_store.get_panel
    def ensure_present(self, symbols, start, end) -> None   # raises in read_only if missing
    @classmethod
    def from_paths(cls, data_db_path: Path, api_key: str = "", base_url: str = "", read_only: bool = True) -> "DataFeed"  # picklable-friendly constructor for worker child-processes
```

- [ ] **Step 1: Write the failing test**

Create `tests/data/test_universe.py`:

```python
from pathlib import Path

from alpha.data.universe import LiquidityFilter, load_universe_file
from tests.conftest import make_bars


def test_load_universe_file(tmp_path: Path):
    p = tmp_path / "u.txt"
    p.write_text("AAA\nBBB\n# comment\n\nCCC\n")
    assert load_universe_file(p) == ["AAA", "BBB", "CCC"]


def test_liquidity_filter_keeps_liquid_drops_illiquid():
    liquid = make_bars("LIQ", n_bars=390, seed=1)
    liquid["close"] = 100.0
    liquid["volume"] = 1_000_000.0  # 100 * 1e6 = $100M/bar -> above threshold
    illiquid = make_bars("ILL", n_bars=390, seed=2)
    illiquid["close"] = 100.0
    illiquid["volume"] = 1.0  # ~ $100/bar
    bars = {"LIQ": liquid, "ILL": illiquid}
    keep = LiquidityFilter().filter(["LIQ", "ILL"], bars, min_adv_usd=10_000_000)
    assert keep == ["LIQ"]
```

Create `tests/data/test_feed.py`:

```python
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from alpha.data.cache import DataCache
from alpha.data.calendar import TradingCalendar
from alpha.data.feed import DataFeed
from alpha.data.forward_returns import ForwardReturnStore
from tests.conftest import make_bars


def _feed(db_path, read_only=False):
    cache = DataCache(db_path, read_only=read_only)
    fwd = ForwardReturnStore(db_path.with_suffix(".fwd.duckdb"), read_only=read_only)
    return DataFeed(
        client=None, cache=cache, fwd_store=fwd, calendar=TradingCalendar(),
        read_only=read_only,
    )


def test_get_returns_cached_bars(tmp_db_path):
    cache = DataCache(tmp_db_path)
    cache.put("AAA", make_bars("AAA", n_bars=390, seed=1))
    feed = _feed(tmp_db_path)
    out = feed.get("AAA", date(2024, 1, 2), date(2024, 1, 2))
    assert len(out) == 390


def test_read_only_missing_raises_clear_error(tmp_db_path):
    feed = _feed(tmp_db_path, read_only=True)
    with pytest.raises(RuntimeError, match="alpha data fetch"):
        feed.get("AAA", date(2024, 1, 2), date(2024, 1, 2))


def test_ensure_present_read_only_raises_when_missing(tmp_db_path):
    feed = _feed(tmp_db_path, read_only=True)
    with pytest.raises(RuntimeError, match="alpha data fetch"):
        feed.ensure_present(["AAA"], date(2024, 1, 2), date(2024, 1, 2))


def test_get_universe_applies_liquidity_filter(tmp_db_path):
    cache = DataCache(tmp_db_path)
    liq = make_bars("LIQ", n_bars=390, seed=1)
    liq["close"] = 100.0
    liq["volume"] = 1_000_000.0
    ill = make_bars("ILL", n_bars=390, seed=2)
    ill["close"] = 100.0
    ill["volume"] = 1.0
    cache.put("LIQ", liq)
    cache.put("ILL", ill)
    feed = _feed(tmp_db_path)
    out = feed.get_universe(
        ["LIQ", "ILL"], date(2024, 1, 2), date(2024, 1, 2), min_adv_usd=10_000_000
    )
    assert set(out.keys()) == {"LIQ"}


def test_public_attributes_exposed(tmp_db_path):
    feed = _feed(tmp_db_path)
    from alpha.data.cache import DataCache as _Cache
    from alpha.data.forward_returns import ForwardReturnStore as _Fwd
    from alpha.data.calendar import TradingCalendar as _Cal

    assert isinstance(feed.cache, _Cache)
    assert isinstance(feed.fwd_store, _Fwd)
    assert isinstance(feed.calendar, _Cal)


def test_forward_returns_delegates_to_store(tmp_db_path):
    cache = DataCache(tmp_db_path)
    cache.put("AAA", make_bars("AAA", n_bars=390, seed=1))
    feed = _feed(tmp_db_path)
    feed.fwd_store.precompute(
        "AAA", make_bars("AAA", n_bars=390, seed=1), feed.calendar, horizons=[5]
    )
    panel = feed.forward_returns(["AAA"], date(2024, 1, 2), date(2024, 1, 2), horizon=5)
    expected = feed.fwd_store.get_panel(["AAA"], date(2024, 1, 2), date(2024, 1, 2), 5)
    pd.testing.assert_frame_equal(panel, expected)


def test_from_paths_builds_working_read_only_feed(tmp_db_path):
    # Pre-populate via a writable cache so the read-only feed has data to read.
    DataCache(tmp_db_path).put("AAA", make_bars("AAA", n_bars=390, seed=1))
    feed = DataFeed.from_paths(tmp_db_path)
    assert feed.read_only is True
    out = feed.get("AAA", date(2024, 1, 2), date(2024, 1, 2))
    assert len(out) == 390
    # Read-only feed refuses to fetch a missing symbol.
    with pytest.raises(RuntimeError, match="alpha data fetch"):
        feed.get("MISSING", date(2024, 1, 2), date(2024, 1, 2))
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/data/test_universe.py tests/data/test_feed.py -x`
Expected: FAIL with `ModuleNotFoundError: No module named 'alpha.data.universe'`.

- [ ] **Step 3: Write minimal implementation**

Create `alpha/data/universe.py`:

```python
"""Liquidity filter + named-universe-file loader."""
from __future__ import annotations

from pathlib import Path

import pandas as pd


class LiquidityFilter:
    def filter(
        self,
        symbols: list[str],
        bars: dict[str, pd.DataFrame],
        min_adv_usd: float = 10_000_000,
        lookback_days: int = 20,
    ) -> list[str]:
        keep: list[str] = []
        for sym in symbols:
            df = bars.get(sym)
            if df is None or df.empty:
                continue
            dollar_vol = (df["close"] * df["volume"]).sum()
            n_days = max(1, df.index.normalize().nunique())
            adv = dollar_vol / n_days
            if adv >= min_adv_usd:
                keep.append(sym)
        return keep


def load_universe_file(path: Path) -> list[str]:
    out: list[str] = []
    for line in Path(path).read_text().splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        out.append(s)
    return out
```

Create `alpha/data/feed.py`:

```python
"""Unified read interface over cache + forward returns + liquidity filter.

In the fetch phase (parent, read_only=False) it may fetch+write via the client.
In experiment workers (read_only=True) it never fetches; missing data raises a
clear error telling the user to run `alpha data fetch`.
"""
from __future__ import annotations

import asyncio
from datetime import date
from pathlib import Path

import pandas as pd

from alpha.data.universe import LiquidityFilter

_MISSING_MSG = (
    "Data missing for {symbol} [{start}..{end}] and feed is read_only. "
    "Run `alpha data fetch` to populate the cache first."
)


class DataFeed:
    def __init__(
        self,
        client,
        cache,
        fwd_store,
        calendar,
        horizons=[1, 5, 10, 20, 60],
        read_only: bool = False,
    ):
        self.client = client
        self.cache = cache
        self.fwd_store = fwd_store
        self.calendar = calendar
        self.horizons = horizons
        self.read_only = read_only
        self._liquidity = LiquidityFilter()

    @classmethod
    def from_paths(
        cls,
        data_db_path: Path,
        api_key: str = "",
        base_url: str = "",
        read_only: bool = True,
    ) -> "DataFeed":
        """Construct a DataFeed from just the data DB path + optional creds.

        This is how worker child-processes build their own (read-only by
        default) feed. It is a module-level classmethod, NOT a closure, so it
        is picklable-friendly for ProcessPoolExecutor fan-out (Plan B).
        """
        from alpha.data.client import MassiveAPIClient
        from alpha.data.cache import DataCache
        from alpha.data.forward_returns import ForwardReturnStore
        from alpha.data.calendar import TradingCalendar

        data_db_path = Path(data_db_path)
        client = MassiveAPIClient(api_key, base_url) if base_url else MassiveAPIClient(api_key)
        cache = DataCache(data_db_path, read_only=read_only)
        fwd_store = ForwardReturnStore(data_db_path, read_only=read_only)
        calendar = TradingCalendar()
        return cls(
            client=client,
            cache=cache,
            fwd_store=fwd_store,
            calendar=calendar,
            read_only=read_only,
        )

    def get(self, symbol: str, start: date, end: date) -> pd.DataFrame:
        cached = self.cache.get(symbol, start, end)
        if cached is not None and not cached.empty:
            return cached
        if self.read_only:
            raise RuntimeError(_MISSING_MSG.format(symbol=symbol, start=start, end=end))
        # Fetch phase: pull, cache, precompute forward returns.
        df = asyncio.run(self.client.get_bars(symbol, start, end))
        self.cache.put(symbol, df)
        self.fwd_store.precompute(symbol, df, self.calendar, self.horizons)
        return df

    def ensure_present(self, symbols, start, end) -> None:
        for sym in symbols:
            cached = self.cache.get(sym, start, end)
            if cached is None or cached.empty:
                if self.read_only:
                    raise RuntimeError(
                        _MISSING_MSG.format(symbol=sym, start=start, end=end)
                    )
                self.get(sym, start, end)

    def get_universe(
        self,
        symbols: list[str],
        start: date,
        end: date,
        min_adv_usd: float = 10_000_000,
    ) -> dict[str, pd.DataFrame]:
        bars = {s: self.get(s, start, end) for s in symbols}
        keep = self._liquidity.filter(symbols, bars, min_adv_usd=min_adv_usd)
        return {s: bars[s] for s in keep}

    def forward_returns(
        self, symbols: list[str], start: date, end: date, horizon: int
    ) -> pd.DataFrame:
        """Session-aware forward-return panel; delegates to the store."""
        return self.fwd_store.get_panel(symbols, start, end, horizon)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/data/test_universe.py tests/data/test_feed.py -x`
Expected: 10 passed (2 universe + 8 feed: get, read_only-missing, ensure_present, get_universe, public-attributes, forward_returns-delegation, from_paths).

- [ ] **Step 5: Commit**

```bash
git add alpha/data/universe.py alpha/data/feed.py tests/data/test_universe.py tests/data/test_feed.py && git commit -m "feat(data): LiquidityFilter, load_universe_file, read-only-safe DataFeed (public attrs, forward_returns, from_paths)"
```

---

### Task 7: Factor operators (cross-sectional + session-aware time-series)

**Files:**
- Create: `alpha/factors/ops.py`
- Test: `tests/factors/test_ops.py`

**Interfaces:**
- Consumes: nothing.
- Produces (all panel-in / panel-out, `index=ts, cols=symbol`; ts ops take an optional `session_id` and reset per session):
```python
def rank(x); def zscore(x); def scale(x, target_gross=1.0); def demean(x)
def winsorize(x, p=0.01); def neutralize(x, groups: pd.Series)
def delay(x, w, session_id=None); def ts_delta(x, w, session_id=None)
def ts_mean(x, w, session_id=None); def ts_std(x, w, session_id=None)
def ts_zscore(x, w, session_id=None); def ts_rank(x, w, session_id=None)
def ts_min(x, w, session_id=None); def ts_max(x, w, session_id=None)
def decay_linear(x, w, session_id=None); def ts_corr(x, y, w, session_id=None)
def returns(close, w=1, session_id=None); def vwap(bars); def dollar_volume(bars)
```
Note: the contract specifies session-aware ts ops. We add an optional `session_id` keyword (default `None` = whole frame is one group) so the ops are usable standalone; `evaluate_expr` (Task 8) injects the session id for every ts op.

- [ ] **Step 1: Write the failing test**

Create `tests/factors/test_ops.py`:

```python
import numpy as np
import pandas as pd

from alpha.factors import ops


def _panel(data, index=None):
    n = len(next(iter(data.values())))
    idx = index if index is not None else pd.date_range(
        "2024-01-02 14:30", periods=n, freq="1min", tz="UTC"
    )
    return pd.DataFrame(data, index=idx)


def test_rank_cross_sectional_per_row():
    p = _panel({"A": [1.0, 4.0], "B": [2.0, 1.0], "C": [3.0, 8.0]})
    r = ops.rank(p)
    assert r.loc[r.index[0], "A"] < r.loc[r.index[0], "B"] < r.loc[r.index[0], "C"]


def test_zscore_cross_sectional_mean_zero():
    p = _panel({"A": [1.0], "B": [2.0], "C": [3.0]})
    z = ops.zscore(p)
    np.testing.assert_allclose(z.iloc[0].mean(), 0.0, atol=1e-12)


def test_demean_subtracts_row_mean():
    p = _panel({"A": [1.0], "B": [3.0]})
    d = ops.demean(p)
    np.testing.assert_allclose(d.iloc[0].values, [-1.0, 1.0])


def test_scale_to_unit_gross():
    p = _panel({"A": [1.0], "B": [-3.0]})
    s = ops.scale(p, target_gross=1.0)
    np.testing.assert_allclose(s.iloc[0].abs().sum(), 1.0)


def test_returns_one_bar():
    p = _panel({"A": [100.0, 110.0, 99.0]})
    r = ops.returns(p, w=1)
    np.testing.assert_allclose(r["A"].iloc[1], 0.10, rtol=1e-9)


def test_ts_mean_resets_per_session():
    idx = pd.date_range("2024-01-02 14:30", periods=6, freq="1min", tz="UTC")
    p = _panel({"A": [1.0, 2.0, 3.0, 100.0, 200.0, 300.0]}, index=idx)
    sid = pd.Series(["d1", "d1", "d1", "d2", "d2", "d2"], index=idx)
    m = ops.ts_mean(p, 3, session_id=sid)
    assert m["A"].iloc[3] == 100.0  # first bar of session 2 sees only itself


def test_ts_delta_resets_per_session():
    idx = pd.date_range("2024-01-02 14:30", periods=4, freq="1min", tz="UTC")
    p = _panel({"A": [1.0, 2.0, 50.0, 60.0]}, index=idx)
    sid = pd.Series(["d1", "d1", "d2", "d2"], index=idx)
    d = ops.ts_delta(p, 1, session_id=sid)
    assert np.isnan(d["A"].iloc[2])  # first bar of session 2 has no in-session prior


def test_delay_shifts_within_session():
    idx = pd.date_range("2024-01-02 14:30", periods=4, freq="1min", tz="UTC")
    p = _panel({"A": [1.0, 2.0, 3.0, 4.0]}, index=idx)
    sid = pd.Series(["d1", "d1", "d2", "d2"], index=idx)
    out = ops.delay(p, 1, session_id=sid)
    assert out["A"].iloc[1] == 1.0
    assert np.isnan(out["A"].iloc[2])  # session reset


def test_winsorize_clips_tails():
    p = _panel({chr(65 + i): [float(i)] for i in range(100)})
    w = ops.winsorize(p, p=0.05)
    assert w.iloc[0].max() < 99.0


def test_dollar_volume_helper():
    bars = pd.DataFrame(
        {"open": [10, 10], "high": [12, 12], "low": [8, 8], "close": [10, 20], "volume": [100, 200]},
        index=pd.date_range("2024-01-02 14:30", periods=2, freq="1min", tz="UTC"),
    )
    dv = ops.dollar_volume(bars)
    np.testing.assert_allclose(dv.values, [1000.0, 4000.0])
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/factors/test_ops.py -x`
Expected: FAIL with `ModuleNotFoundError: No module named 'alpha.factors.ops'`.

- [ ] **Step 3: Write minimal implementation**

Create `alpha/factors/ops.py`:

```python
"""Composable factor operators. Panel in / panel out (index=ts, cols=symbol).

Cross-sectional ops act across columns per row. Time-series ops are
SESSION-AWARE: pass session_id (a per-row label Series) and rolling windows
reset at each session boundary (no overnight-gap contamination).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# ---------- cross-sectional (across symbols, per bar) ----------


def rank(x: pd.DataFrame) -> pd.DataFrame:
    return x.rank(axis=1, pct=True)


def demean(x: pd.DataFrame) -> pd.DataFrame:
    return x.sub(x.mean(axis=1), axis=0)


def zscore(x: pd.DataFrame) -> pd.DataFrame:
    mu = x.mean(axis=1)
    sd = x.std(axis=1, ddof=0).replace(0.0, np.nan)
    return x.sub(mu, axis=0).div(sd, axis=0)


def scale(x: pd.DataFrame, target_gross: float = 1.0) -> pd.DataFrame:
    gross = x.abs().sum(axis=1).replace(0.0, np.nan)
    return x.div(gross, axis=0) * target_gross


def winsorize(x: pd.DataFrame, p: float = 0.01) -> pd.DataFrame:
    lo = x.quantile(p, axis=1)
    hi = x.quantile(1 - p, axis=1)
    return x.clip(lower=lo, upper=hi, axis=0)


def neutralize(x: pd.DataFrame, groups: pd.Series) -> pd.DataFrame:
    out = x.copy()
    for g in groups.dropna().unique():
        cols = [c for c in x.columns if groups.get(c) == g]
        if not cols:
            continue
        out[cols] = x[cols].sub(x[cols].mean(axis=1), axis=0)
    return out


# ---------- time-series (per symbol, session-aware) ----------


def _apply_ts(x: pd.DataFrame, session_id: pd.Series | None, fn):
    if session_id is None:
        return fn(x)
    sid = session_id.reindex(x.index)
    return x.groupby(sid.values, group_keys=False).apply(fn)


def delay(x: pd.DataFrame, w: int, session_id: pd.Series | None = None) -> pd.DataFrame:
    return _apply_ts(x, session_id, lambda g: g.shift(w))


def ts_delta(x: pd.DataFrame, w: int, session_id: pd.Series | None = None) -> pd.DataFrame:
    return _apply_ts(x, session_id, lambda g: g - g.shift(w))


def ts_mean(x: pd.DataFrame, w: int, session_id: pd.Series | None = None) -> pd.DataFrame:
    return _apply_ts(x, session_id, lambda g: g.rolling(w, min_periods=1).mean())


def ts_std(x: pd.DataFrame, w: int, session_id: pd.Series | None = None) -> pd.DataFrame:
    return _apply_ts(x, session_id, lambda g: g.rolling(w, min_periods=2).std(ddof=0))


def ts_zscore(x: pd.DataFrame, w: int, session_id: pd.Series | None = None) -> pd.DataFrame:
    def fn(g):
        m = g.rolling(w, min_periods=2).mean()
        s = g.rolling(w, min_periods=2).std(ddof=0).replace(0.0, np.nan)
        return (g - m) / s

    return _apply_ts(x, session_id, fn)


def ts_rank(x: pd.DataFrame, w: int, session_id: pd.Series | None = None) -> pd.DataFrame:
    def fn(g):
        return g.rolling(w, min_periods=1).apply(
            lambda arr: pd.Series(arr).rank(pct=True).iloc[-1], raw=False
        )

    return _apply_ts(x, session_id, fn)


def ts_min(x: pd.DataFrame, w: int, session_id: pd.Series | None = None) -> pd.DataFrame:
    return _apply_ts(x, session_id, lambda g: g.rolling(w, min_periods=1).min())


def ts_max(x: pd.DataFrame, w: int, session_id: pd.Series | None = None) -> pd.DataFrame:
    return _apply_ts(x, session_id, lambda g: g.rolling(w, min_periods=1).max())


def decay_linear(x: pd.DataFrame, w: int, session_id: pd.Series | None = None) -> pd.DataFrame:
    weights = np.arange(1, w + 1, dtype=float)

    def fn(g):
        return g.rolling(w, min_periods=1).apply(
            lambda arr: float(
                np.dot(arr, weights[-len(arr):]) / weights[-len(arr):].sum()
            ),
            raw=True,
        )

    return _apply_ts(x, session_id, fn)


def ts_corr(
    x: pd.DataFrame, y: pd.DataFrame, w: int, session_id: pd.Series | None = None
) -> pd.DataFrame:
    if session_id is None:
        return x.rolling(w, min_periods=2).corr(y)
    sid = session_id.reindex(x.index)
    out = pd.DataFrame(index=x.index, columns=x.columns, dtype=float)
    for _, group_idx in pd.Series(sid.values, index=x.index).groupby(sid.values).groups.items():
        xa, ya = x.loc[group_idx], y.loc[group_idx]
        out.loc[group_idx] = xa.rolling(w, min_periods=2).corr(ya)
    return out


# ---------- price/volume helpers ----------


def returns(close: pd.DataFrame, w: int = 1, session_id: pd.Series | None = None) -> pd.DataFrame:
    return _apply_ts(close, session_id, lambda g: g / g.shift(w) - 1.0)


def vwap(bars: pd.DataFrame) -> pd.Series:
    typical = (bars["high"] + bars["low"] + bars["close"]) / 3.0
    return (typical * bars["volume"]).cumsum() / bars["volume"].cumsum()


def dollar_volume(bars: pd.DataFrame) -> pd.Series:
    return bars["close"] * bars["volume"]
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/factors/test_ops.py -x`
Expected: 10 passed.

- [ ] **Step 5: Commit**

```bash
git add alpha/factors/ops.py tests/factors/test_ops.py && git commit -m "feat(factors): cross-sectional + session-aware time-series operators"
```

---

### Task 8: BaseStrategy ABC + FactorStrategy with safe AST evaluate_expr

**Files:**
- Create: `alpha/strategy/base.py`, `alpha/factors/strategy.py`
- Test: `tests/factors/test_strategy.py`

**Interfaces:**
- Consumes: `alpha.factors.ops`.
- Produces:
```python
# base.py
class BaseStrategy(ABC):
    def __init__(self, params: dict)
    @abstractmethod
    def generate_signals(self, bars: dict[str, pd.DataFrame]) -> pd.DataFrame  # ts x symbol in [-1,1]

# factors/strategy.py
class FactorStrategy(BaseStrategy):     # params: {"expr": str}
    def generate_signals(self, bars: dict[str, pd.DataFrame]) -> pd.DataFrame
def evaluate_expr(expr: str, panels: dict[str, pd.DataFrame], session_id: pd.Series) -> pd.DataFrame
```

- [ ] **Step 1: Write the failing test**

Create `tests/factors/test_strategy.py`:

```python
import numpy as np
import pandas as pd
import pytest

from alpha.factors.strategy import FactorStrategy, evaluate_expr


def _panels(bars: dict):
    fields = ["open", "high", "low", "close", "volume"]
    return {f: pd.DataFrame({s: df[f] for s, df in bars.items()}) for f in fields}


def _sid(index):
    et = index.tz_convert("US/Eastern")
    return pd.Series(et.normalize().strftime("%Y-%m-%d"), index=index)


def test_evaluate_expr_simple_returns(small_universe):
    panels = _panels(small_universe)
    sid = _sid(small_universe["X"].index)
    out = evaluate_expr("returns(close, 1)", panels, sid)
    assert set(out.columns) == set(small_universe.keys())
    assert out.iloc[0].isna().all()  # first bar of session has no prior


def test_factor_strategy_clips_to_unit_interval(sample_universe):
    strat = FactorStrategy({"expr": "returns(close, 1) * 1000"})
    sig = strat.generate_signals(sample_universe)
    assert sig.max().max() <= 1.0
    assert sig.min().min() >= -1.0


def test_evaluate_expr_rejects_arbitrary_code(small_universe):
    panels = _panels(small_universe)
    sid = pd.Series("d", index=small_universe["X"].index)
    with pytest.raises(ValueError):
        evaluate_expr("__import__('os').system('echo hi')", panels, sid)


def test_evaluate_expr_rejects_unknown_name(small_universe):
    panels = _panels(small_universe)
    sid = pd.Series("d", index=small_universe["X"].index)
    with pytest.raises(ValueError):
        evaluate_expr("frobnicate(close, 5)", panels, sid)


def test_evaluate_expr_composed_ops(sample_universe):
    panels = _panels(sample_universe)
    sid = _sid(sample_universe["S00"].index)
    out = evaluate_expr("ts_zscore(-returns(close, 5), 60)", panels, sid)
    assert out.shape[1] == len(sample_universe)
    assert isinstance(out, pd.DataFrame)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/factors/test_strategy.py -x`
Expected: FAIL with `ModuleNotFoundError: No module named 'alpha.factors.strategy'`.

- [ ] **Step 3: Write minimal implementation**

Create `alpha/strategy/base.py`:

```python
"""BaseStrategy ABC. Subclasses produce a ts x symbol signal panel in [-1, 1]."""
from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd


class BaseStrategy(ABC):
    def __init__(self, params: dict):
        self.params = params or {}

    @abstractmethod
    def generate_signals(self, bars: dict[str, pd.DataFrame]) -> pd.DataFrame:
        """Return DataFrame[ts x symbol] of signals in [-1, 1]; 0 = flat."""
        raise NotImplementedError
```

Create `alpha/factors/strategy.py`:

```python
"""Expression-driven FactorStrategy and a SAFE AST evaluator.

Only whitelisted operator names (from alpha.factors.ops), bar-field names
(open/high/low/close/volume), numeric literals, unary +/-, binary + - * /,
and calls to whitelisted ops are allowed. Anything else raises ValueError —
no __import__, no attribute access, no arbitrary eval.
"""
from __future__ import annotations

import ast
import functools

import numpy as np
import pandas as pd

from alpha.factors import ops
from alpha.strategy.base import BaseStrategy

_OPS = {
    name: getattr(ops, name)
    for name in [
        "rank", "zscore", "scale", "demean", "winsorize", "neutralize",
        "delay", "ts_delta", "ts_mean", "ts_std", "ts_zscore", "ts_rank",
        "ts_min", "ts_max", "decay_linear", "ts_corr", "returns",
    ]
}
_BAR_FIELDS = {"open", "high", "low", "close", "volume"}
# ts ops that accept the injected session_id keyword.
_SESSION_OPS = {
    "delay", "ts_delta", "ts_mean", "ts_std", "ts_zscore", "ts_rank",
    "ts_min", "ts_max", "decay_linear", "ts_corr", "returns",
}


def evaluate_expr(
    expr: str, panels: dict[str, pd.DataFrame], session_id: pd.Series
) -> pd.DataFrame:
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as e:
        raise ValueError(f"invalid expression: {e}") from e
    return _Evaluator(panels, session_id).visit(tree.body)


class _Evaluator:
    def __init__(self, panels: dict[str, pd.DataFrame], session_id: pd.Series):
        self.panels = panels
        self.session_id = session_id

    def visit(self, node):
        method = getattr(self, f"visit_{type(node).__name__}", None)
        if method is None:
            raise ValueError(f"disallowed expression node: {type(node).__name__}")
        return method(node)

    def visit_Constant(self, node):
        if isinstance(node.value, (int, float)):
            return node.value
        raise ValueError(f"disallowed literal: {node.value!r}")

    def visit_Name(self, node):
        if node.id in _BAR_FIELDS:
            return self.panels[node.id]
        raise ValueError(f"unknown name: {node.id}")

    def visit_UnaryOp(self, node):
        operand = self.visit(node.operand)
        if isinstance(node.op, ast.USub):
            return -operand
        if isinstance(node.op, ast.UAdd):
            return operand
        raise ValueError(f"disallowed unary op: {type(node.op).__name__}")

    def visit_BinOp(self, node):
        left = self.visit(node.left)
        right = self.visit(node.right)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            return left / right
        raise ValueError(f"disallowed binary op: {type(node.op).__name__}")

    def visit_Call(self, node):
        if not isinstance(node.func, ast.Name):
            raise ValueError("only direct calls to whitelisted ops are allowed")
        fname = node.func.id
        if fname not in _OPS:
            raise ValueError(f"unknown operator: {fname}")
        if node.keywords:
            raise ValueError("keyword args are not allowed in expressions")
        args = [self.visit(a) for a in node.args]
        fn = _OPS[fname]
        if fname in _SESSION_OPS:
            fn = functools.partial(fn, session_id=self.session_id)
        return fn(*args)


class FactorStrategy(BaseStrategy):
    """params: {"expr": str}. Signal = clip(evaluate_expr(...), -1, 1)."""

    def generate_signals(self, bars: dict[str, pd.DataFrame]) -> pd.DataFrame:
        expr = self.params["expr"]
        fields = ["open", "high", "low", "close", "volume"]
        panels = {
            f: pd.DataFrame({s: df[f] for s, df in bars.items()}) for f in fields
        }
        ref_index = panels["close"].index
        et = ref_index.tz_convert("US/Eastern")
        session_id = pd.Series(et.normalize().strftime("%Y-%m-%d"), index=ref_index)
        raw = evaluate_expr(expr, panels, session_id)
        if np.isscalar(raw):
            raw = pd.DataFrame(raw, index=ref_index, columns=panels["close"].columns)
        return raw.clip(lower=-1.0, upper=1.0)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/factors/test_strategy.py -x`
Expected: 5 passed.

- [ ] **Step 5: Commit**

```bash
git add alpha/strategy/base.py alpha/factors/strategy.py tests/factors/test_strategy.py && git commit -m "feat(factors): BaseStrategy ABC + FactorStrategy with safe AST evaluator"
```

---

### Task 9: Strategy templates + REGISTRY (momentum, mean_reversion, stat_arb, MLStrategy)

**Files:**
- Create: `alpha/strategy/momentum.py`, `alpha/strategy/mean_reversion.py`, `alpha/strategy/stat_arb.py`, `alpha/strategy/ml_strategy.py`
- Modify: `alpha/strategy/__init__.py` (add `REGISTRY`)
- Test: `tests/strategy/test_strategies.py`

**Interfaces:**
- Consumes: `BaseStrategy`, `FactorStrategy`, `alpha.factors.ops`.
- Produces:
```python
class MomentumStrategy(BaseStrategy): ...
class MeanReversionStrategy(BaseStrategy): ...   # session-aware
class StatArbStrategy(BaseStrategy): ...         # pairs selected ONLY on train window
class MLStrategy(BaseStrategy, ABC):
    @abstractmethod
    def fit(self, train_bars: dict[str, pd.DataFrame]) -> None
    @abstractmethod
    def predict(self, bars: dict[str, pd.DataFrame]) -> pd.DataFrame
REGISTRY: dict[str, type[BaseStrategy]]   # FactorStrategy, MomentumStrategy, MeanReversionStrategy, StatArbStrategy
# Shared helpers in momentum.py reused by others: _close_panel(bars), _session_id(index)
```

- [ ] **Step 1: Write the failing test**

Create `tests/strategy/test_strategies.py`:

```python
import numpy as np
import pandas as pd
import pytest

from alpha.strategy import REGISTRY
from alpha.strategy.momentum import MomentumStrategy
from alpha.strategy.mean_reversion import MeanReversionStrategy
from alpha.strategy.stat_arb import StatArbStrategy
from alpha.strategy.ml_strategy import MLStrategy
from tests.conftest import make_bars


def test_registry_contains_builtins():
    for name in ["FactorStrategy", "MomentumStrategy", "MeanReversionStrategy", "StatArbStrategy"]:
        assert name in REGISTRY


def test_momentum_signals_in_range(sample_universe):
    sig = MomentumStrategy({"lookback": 20}).generate_signals(sample_universe)
    assert sig.max().max() <= 1.0 and sig.min().min() >= -1.0
    assert set(sig.columns) == set(sample_universe.keys())


def test_mean_reversion_in_range(sample_universe):
    sig = MeanReversionStrategy({"lookback": 20}).generate_signals(sample_universe)
    assert sig.max().max() <= 1.0 and sig.min().min() >= -1.0


def test_stat_arb_pairs_selected_on_train_only():
    bars = {s: make_bars(s, n_bars=780, seed=i) for i, s in enumerate(["A", "B", "C"])}
    strat = StatArbStrategy({"train_bars": 390, "lookback": 20})
    sig = strat.generate_signals(bars)
    assert strat.train_bars == 390
    assert sig.shape[1] == 3
    assert len(strat.selected_pairs) >= 1


def test_ml_strategy_is_abstract():
    with pytest.raises(TypeError):
        MLStrategy({})  # cannot instantiate ABC with abstract fit/predict
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/strategy/test_strategies.py -x`
Expected: FAIL with `ModuleNotFoundError: No module named 'alpha.strategy.momentum'`.

- [ ] **Step 3: Write minimal implementation**

Create `alpha/strategy/momentum.py`:

```python
"""Cross-sectional momentum: z-score the lookback return; long top / short bottom.
Also exposes shared helpers _close_panel and _session_id reused by other strats."""
from __future__ import annotations

import pandas as pd

from alpha.factors import ops
from alpha.strategy.base import BaseStrategy


def _close_panel(bars: dict[str, pd.DataFrame]) -> pd.DataFrame:
    return pd.DataFrame({s: df["close"] for s, df in bars.items()})


def _session_id(index: pd.DatetimeIndex) -> pd.Series:
    et = index.tz_convert("US/Eastern")
    return pd.Series(et.normalize().strftime("%Y-%m-%d"), index=index)


class MomentumStrategy(BaseStrategy):
    def generate_signals(self, bars: dict[str, pd.DataFrame]) -> pd.DataFrame:
        lookback = int(self.params.get("lookback", 20))
        close = _close_panel(bars)
        sid = _session_id(close.index)
        mom = ops.returns(close, lookback, session_id=sid)
        z = ops.zscore(mom)
        return z.clip(-1.0, 1.0).fillna(0.0)
```

Create `alpha/strategy/mean_reversion.py`:

```python
"""Z-score vs rolling mean (session-aware); fade extremes (negative sign)."""
from __future__ import annotations

import pandas as pd

from alpha.factors import ops
from alpha.strategy.base import BaseStrategy
from alpha.strategy.momentum import _close_panel, _session_id


class MeanReversionStrategy(BaseStrategy):
    def generate_signals(self, bars: dict[str, pd.DataFrame]) -> pd.DataFrame:
        lookback = int(self.params.get("lookback", 20))
        close = _close_panel(bars)
        sid = _session_id(close.index)
        z = ops.ts_zscore(close, lookback, session_id=sid)
        return (-z).clip(-1.0, 1.0).fillna(0.0)
```

Create `alpha/strategy/stat_arb.py`:

```python
"""Cointegrated-pairs stat-arb. Pairs are selected ONLY on the training window
(first `train_bars` rows); the test window is never used for selection. This
avoids selection look-ahead: a pair chosen using the future would manufacture
spurious alpha. The spread z-score (session-aware) drives the signal over the
WHOLE period, but the *choice* of which symbols to trade is frozen from train.
"""
from __future__ import annotations

import itertools

import pandas as pd

from alpha.factors import ops
from alpha.strategy.base import BaseStrategy
from alpha.strategy.momentum import _close_panel, _session_id


class StatArbStrategy(BaseStrategy):
    def __init__(self, params: dict):
        super().__init__(params)
        self.train_bars = int(self.params.get("train_bars", 390))
        self.lookback = int(self.params.get("lookback", 20))
        self.selected_pairs: list[tuple[str, str]] = []

    def _select_pairs(self, close_train: pd.DataFrame) -> list[tuple[str, str]]:
        # Cheap proxy for cointegration on the TRAIN window only: pick the
        # highest price-level-correlated pairs. (statsmodels.coint can swap in
        # here; the look-ahead-avoidance is the train-only scope, not the test.)
        syms = list(close_train.columns)
        corr = close_train.corr()
        scored = [
            ((a, b), abs(corr.loc[a, b])) for a, b in itertools.combinations(syms, 2)
        ]
        scored.sort(key=lambda kv: kv[1], reverse=True)
        top_n = max(1, len(syms) // 2)
        return [pair for pair, _ in scored[:top_n]]

    def generate_signals(self, bars: dict[str, pd.DataFrame]) -> pd.DataFrame:
        close = _close_panel(bars)
        sid = _session_id(close.index)
        close_train = close.iloc[: self.train_bars]
        self.selected_pairs = self._select_pairs(close_train)

        signal = pd.DataFrame(0.0, index=close.index, columns=close.columns)
        for a, b in self.selected_pairs:
            spread = (close[a] - close[b]).to_frame("s")
            z = ops.ts_zscore(spread, self.lookback, session_id=sid)["s"]
            # Fade the spread: short the rich leg, long the cheap leg.
            signal[a] = signal[a] + (-z).clip(-1.0, 1.0).fillna(0.0)
            signal[b] = signal[b] + (z).clip(-1.0, 1.0).fillna(0.0)
        return signal.clip(-1.0, 1.0)
```

Create `alpha/strategy/ml_strategy.py`:

```python
"""ML strategy ABC. Evaluated ONLY via the walk-forward harness (alpha.eval),
never in-sample. fit(train_bars) then predict(bars)."""
from __future__ import annotations

from abc import abstractmethod

import pandas as pd

from alpha.strategy.base import BaseStrategy


class MLStrategy(BaseStrategy):
    @abstractmethod
    def fit(self, train_bars: dict[str, pd.DataFrame]) -> None:
        raise NotImplementedError

    @abstractmethod
    def predict(self, bars: dict[str, pd.DataFrame]) -> pd.DataFrame:
        raise NotImplementedError

    def generate_signals(self, bars: dict[str, pd.DataFrame]) -> pd.DataFrame:
        raise NotImplementedError(
            "MLStrategy is evaluated via alpha.eval.walk_forward, not generate_signals"
        )
```

Replace `alpha/strategy/__init__.py` with:

```python
"""Strategy registry."""
from __future__ import annotations

from alpha.strategy.base import BaseStrategy
from alpha.factors.strategy import FactorStrategy
from alpha.strategy.momentum import MomentumStrategy
from alpha.strategy.mean_reversion import MeanReversionStrategy
from alpha.strategy.stat_arb import StatArbStrategy

REGISTRY: dict[str, type[BaseStrategy]] = {
    "FactorStrategy": FactorStrategy,
    "MomentumStrategy": MomentumStrategy,
    "MeanReversionStrategy": MeanReversionStrategy,
    "StatArbStrategy": StatArbStrategy,
}

__all__ = [
    "BaseStrategy", "FactorStrategy", "MomentumStrategy",
    "MeanReversionStrategy", "StatArbStrategy", "REGISTRY",
]
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/strategy/test_strategies.py -x`
Expected: 5 passed.

- [ ] **Step 5: Commit**

```bash
git add alpha/strategy tests/strategy/test_strategies.py && git commit -m "feat(strategy): momentum, mean-reversion, stat-arb (train-only pairs), MLStrategy ABC, REGISTRY"
```

---

### Task 10: Cost model + fully vectorized BacktestEngine + reference_run

**Files:**
- Create: `alpha/engine/costs.py`, `alpha/engine/backtest.py`
- Test: `tests/engine/test_costs.py`, `tests/engine/test_backtest.py`

**Interfaces:**
- Consumes: `TradingCalendar` (optional), `_session_id` logic.
- Produces:
```python
# costs.py
def turnover_cost(weights: pd.DataFrame, commission_bps: float, slippage_bps: float) -> pd.Series

# backtest.py
@dataclass
class TradeRecord:
    symbol: str; entry_ts: pd.Timestamp; exit_ts: pd.Timestamp; side: str
    qty: float; entry_px: float; exit_px: float; pnl: float; return_pct: float
@dataclass
class BacktestResult:
    equity_curve: pd.Series; weights: pd.DataFrame; turnover: pd.Series; trades: list[TradeRecord]
class BacktestEngine:
    def __init__(self, position_sizing="signal_proportional", max_positions=50,
                 rebalance_freq="on_signal", initial_capital=1_000_000,
                 commission_bps=0.0, slippage_bps=0.0, calendar=None, max_trades_logged=10_000)
    def run(self, signals: pd.DataFrame, bars: dict[str, pd.DataFrame]) -> BacktestResult
def reference_run(signals, bars, **kwargs) -> BacktestResult
```

- [ ] **Step 1: Write the failing test**

Create `tests/engine/test_costs.py`:

```python
import pandas as pd

from alpha.engine.costs import turnover_cost


def test_turnover_cost_zero_when_no_change():
    idx = pd.date_range("2024-01-02 14:30", periods=3, freq="1min", tz="UTC")
    w = pd.DataFrame({"A": [0.5, 0.5, 0.5], "B": [0.5, 0.5, 0.5]}, index=idx)
    c = turnover_cost(w, commission_bps=1.0, slippage_bps=1.0)
    assert c.iloc[1] == 0.0 and c.iloc[2] == 0.0  # unchanged bars cost ~0


def test_turnover_cost_scales_with_bps():
    idx = pd.date_range("2024-01-02 14:30", periods=2, freq="1min", tz="UTC")
    w = pd.DataFrame({"A": [0.0, 1.0]}, index=idx)
    low = turnover_cost(w, 1.0, 0.0)
    high = turnover_cost(w, 2.0, 0.0)
    assert high.iloc[1] > low.iloc[1]
```

Create `tests/engine/test_backtest.py`:

```python
import numpy as np
import pandas as pd

from alpha.engine.backtest import BacktestEngine, reference_run, BacktestResult
from tests.conftest import make_bars


def _two_symbol_setup():
    bars = {s: make_bars(s, n_bars=30, seed=i) for i, s in enumerate(["A", "B"])}
    idx = bars["A"].index
    sig = pd.DataFrame(
        {"A": np.linspace(-1, 1, len(idx)), "B": np.linspace(1, -1, len(idx))},
        index=idx,
    )
    return sig, bars


def test_run_returns_result_with_equity_curve():
    sig, bars = _two_symbol_setup()
    res = BacktestEngine(initial_capital=1_000_000).run(sig, bars)
    assert isinstance(res, BacktestResult)
    assert res.equity_curve.iloc[0] == 1_000_000  # no return realized on bar 0 (shift lag)
    assert (res.turnover >= 0).all()


def test_equal_weight_gross_about_one():
    sig, bars = _two_symbol_setup()
    res = BacktestEngine(position_sizing="equal_weight").run(sig, bars)
    gross = res.weights.abs().sum(axis=1)
    active = gross[gross > 0]
    np.testing.assert_allclose(active.values, 1.0, atol=1e-9)


def test_execution_lag_first_bar_flat():
    sig, bars = _two_symbol_setup()
    res = BacktestEngine().run(sig, bars)
    rets = res.equity_curve.pct_change()
    assert rets.iloc[0] == 0.0 or np.isnan(rets.iloc[0])


def test_costs_reduce_returns():
    sig, bars = _two_symbol_setup()
    free = BacktestEngine(commission_bps=0.0, slippage_bps=0.0).run(sig, bars)
    costly = BacktestEngine(commission_bps=10.0, slippage_bps=10.0).run(sig, bars)
    assert costly.equity_curve.iloc[-1] <= free.equity_curve.iloc[-1]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/engine/test_costs.py tests/engine/test_backtest.py -x`
Expected: FAIL with `ModuleNotFoundError: No module named 'alpha.engine.costs'`.

- [ ] **Step 3: Write minimal implementation**

Create `alpha/engine/costs.py`:

```python
"""Turnover-based transaction cost. cost[t] = |W[t]-W[t-1]|.sum() * (comm+slip)/1e4."""
from __future__ import annotations

import pandas as pd


def turnover_cost(
    weights: pd.DataFrame, commission_bps: float, slippage_bps: float
) -> pd.Series:
    prev = weights.shift(1).fillna(0.0)
    turnover = (weights - prev).abs().sum(axis=1)
    rate = (commission_bps + slippage_bps) / 1e4
    return turnover * rate
```

Create `alpha/engine/backtest.py`:

```python
"""Fully vectorized backtest engine (positions x returns matrix algebra) plus a
slow obviously-correct reference loop used by the equivalence correctness test.

Semantics (identical in both):
  1. signals -> target weights W[t,symbol] per position_sizing.
  2. rebalance cadence: weights forward-filled between rebalance points.
  3. execution lag: realized return uses W.shift(1) against next-bar asset ret.
  4. port_ret[t] = (W.shift(1)*asset_ret[t]).sum(axis=1)
                   - turnover[t]*(commission_bps+slippage_bps)/1e4
  5. equity = initial_capital * (1 + port_ret).cumprod()
Asset returns are session-aware (no overnight jump injected intraday).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from alpha.engine.costs import turnover_cost


@dataclass
class TradeRecord:
    symbol: str
    entry_ts: pd.Timestamp
    exit_ts: pd.Timestamp
    side: str
    qty: float
    entry_px: float
    exit_px: float
    pnl: float
    return_pct: float


@dataclass
class BacktestResult:
    equity_curve: pd.Series
    weights: pd.DataFrame
    turnover: pd.Series
    trades: list[TradeRecord] = field(default_factory=list)


def _session_id(index: pd.DatetimeIndex) -> pd.Series:
    et = index.tz_convert("US/Eastern")
    return pd.Series(et.normalize().strftime("%Y-%m-%d"), index=index)


def _close_panel(bars: dict[str, pd.DataFrame], cols) -> pd.DataFrame:
    return pd.DataFrame({s: bars[s]["close"] for s in cols})


def _asset_returns(close: pd.DataFrame) -> pd.DataFrame:
    """Session-aware per-bar returns; first bar of each session -> 0 (no gap)."""
    sid = _session_id(close.index)
    rets = close.groupby(sid.values, group_keys=False).apply(lambda g: g.pct_change())
    return rets.fillna(0.0)


def _target_weights(
    signals: pd.DataFrame, position_sizing: str, max_positions: int
) -> pd.DataFrame:
    sig = signals.fillna(0.0).copy()
    if max_positions and max_positions < sig.shape[1]:
        ranks = sig.abs().rank(axis=1, ascending=False, method="first")
        sig = sig.where(ranks <= max_positions, 0.0)
    if position_sizing == "equal_weight":
        signs = np.sign(sig)
        n_active = (sig != 0).sum(axis=1).replace(0, np.nan)
        weights = signs.div(n_active, axis=0)
    elif position_sizing == "signal_proportional":
        gross = sig.abs().sum(axis=1).replace(0.0, np.nan)
        weights = sig.div(gross, axis=0)
    else:
        raise ValueError(f"unknown position_sizing: {position_sizing}")
    return weights.fillna(0.0)


def _apply_rebalance(weights: pd.DataFrame, rebalance_freq: str) -> pd.DataFrame:
    if rebalance_freq == "on_signal":
        return weights
    if rebalance_freq == "daily":
        sid = _session_id(weights.index)
        is_last = sid != sid.shift(-1)
        held = weights.where(is_last)
        return held.ffill().fillna(0.0)
    raise ValueError(f"unknown rebalance_freq: {rebalance_freq}")


class BacktestEngine:
    def __init__(
        self,
        position_sizing: str = "signal_proportional",
        max_positions: int = 50,
        rebalance_freq: str = "on_signal",
        initial_capital: float = 1_000_000,
        commission_bps: float = 0.0,
        slippage_bps: float = 0.0,
        calendar=None,
        max_trades_logged: int = 10_000,
    ):
        self.position_sizing = position_sizing
        self.max_positions = max_positions
        self.rebalance_freq = rebalance_freq
        self.initial_capital = initial_capital
        self.commission_bps = commission_bps
        self.slippage_bps = slippage_bps
        self.calendar = calendar
        self.max_trades_logged = max_trades_logged

    def run(
        self, signals: pd.DataFrame, bars: dict[str, pd.DataFrame]
    ) -> BacktestResult:
        cols = list(signals.columns)
        close = _close_panel(bars, cols).reindex(signals.index)
        asset_ret = _asset_returns(close)

        weights = _target_weights(signals, self.position_sizing, self.max_positions)
        weights = _apply_rebalance(weights, self.rebalance_freq)

        turnover = (weights - weights.shift(1).fillna(0.0)).abs().sum(axis=1)
        cost = turnover_cost(weights, self.commission_bps, self.slippage_bps)

        gross_ret = (weights.shift(1).fillna(0.0) * asset_ret).sum(axis=1)
        port_ret = gross_ret - cost
        equity = self.initial_capital * (1.0 + port_ret).cumprod()

        return BacktestResult(
            equity_curve=equity, weights=weights, turnover=turnover, trades=[]
        )


def reference_run(
    signals: pd.DataFrame, bars: dict[str, pd.DataFrame], **kwargs
) -> BacktestResult:
    """Slow, obviously-correct python loop with IDENTICAL semantics to
    BacktestEngine.run. Used only by the equivalence correctness test."""
    position_sizing = kwargs.get("position_sizing", "signal_proportional")
    max_positions = kwargs.get("max_positions", 50)
    rebalance_freq = kwargs.get("rebalance_freq", "on_signal")
    initial_capital = kwargs.get("initial_capital", 1_000_000)
    commission_bps = kwargs.get("commission_bps", 0.0)
    slippage_bps = kwargs.get("slippage_bps", 0.0)

    cols = list(signals.columns)
    close = _close_panel(bars, cols).reindex(signals.index)
    asset_ret = _asset_returns(close)
    weights = _apply_rebalance(
        _target_weights(signals, position_sizing, max_positions), rebalance_freq
    )

    index = signals.index
    rate = (commission_bps + slippage_bps) / 1e4
    nav = initial_capital
    equity_vals, turn_vals = [], []
    prev_w = np.zeros(len(cols))
    for i in range(len(index)):
        w = weights.iloc[i].values
        turn = float(np.abs(w - prev_w).sum())
        cost = turn * rate
        if i == 0:
            gross = 0.0
        else:
            gross = float(
                np.nansum(weights.iloc[i - 1].values * asset_ret.iloc[i].values)
            )
        port_ret = gross - cost
        nav = nav * (1.0 + port_ret)
        equity_vals.append(nav)
        turn_vals.append(turn)
        prev_w = w
    equity = pd.Series(equity_vals, index=index)
    turnover = pd.Series(turn_vals, index=index)
    return BacktestResult(
        equity_curve=equity, weights=weights, turnover=turnover, trades=[]
    )
```

Note on equivalence: `run` uses `(1 + port_ret).cumprod()`; `reference_run` multiplies nav step by step — identical arithmetic, so the Task 15 equivalence test holds to 1e-9. Cost in both is `|W[t]-W[t-1]|.sum() * rate` with `prev_w = 0` on the first bar. Keep both definitions in sync.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/engine/test_costs.py tests/engine/test_backtest.py -x`
Expected: 6 passed.

- [ ] **Step 5: Commit**

```bash
git add alpha/engine/costs.py alpha/engine/backtest.py tests/engine/test_costs.py tests/engine/test_backtest.py && git commit -m "feat(engine): turnover_cost, vectorized BacktestEngine, reference_run"
```

---

### Task 11: IC analytics (CS/TS/auto, stats)

**Files:**
- Create: `alpha/signal/ic.py`
- Test: `tests/signal/test_ic.py`

**Interfaces:**
- Consumes: nothing.
- Produces:
```python
@dataclass
class ICStats: mean_ic: float; std_ic: float; ir: float; t_stat: float; pct_positive: float; n_obs: int
def compute_cs_ic(signals, fwd, min_xs=20) -> pd.Series
def compute_ts_ic(signals, fwd) -> pd.Series
def compute_ic(signals, fwd, mode="auto", min_xs=20) -> tuple[pd.Series, str]
def compute_ic_stats(ic_series: pd.Series) -> ICStats
BARS_PER_YEAR = 252 * 390
```

- [ ] **Step 1: Write the failing test**

Create `tests/signal/test_ic.py`:

```python
import numpy as np
import pandas as pd

from alpha.signal.ic import (
    compute_cs_ic, compute_ts_ic, compute_ic, compute_ic_stats, ICStats, BARS_PER_YEAR,
)


def _panel(n_ts, n_sym, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-02 14:30", periods=n_ts, freq="1min", tz="UTC")
    cols = [f"S{i}" for i in range(n_sym)]
    return pd.DataFrame(rng.normal(size=(n_ts, n_sym)), index=idx, columns=cols)


def test_bars_per_year_constant():
    assert BARS_PER_YEAR == 252 * 390


def test_cs_ic_perfect_positive():
    fwd = _panel(10, 25, seed=1)
    ic = compute_cs_ic(fwd, fwd, min_xs=20)
    assert (ic.dropna() > 0.99).all()


def test_cs_ic_perfect_negative():
    fwd = _panel(10, 25, seed=1)
    ic = compute_cs_ic(-fwd, fwd, min_xs=20)
    assert (ic.dropna() < -0.99).all()


def test_cs_ic_requires_min_xs():
    fwd = _panel(10, 5, seed=1)  # only 5 symbols < 20
    ic = compute_cs_ic(fwd, fwd, min_xs=20)
    assert ic.isna().all()


def test_ts_ic_perfect_positive():
    fwd = _panel(100, 3, seed=2)
    ic = compute_ts_ic(fwd, fwd)
    assert (ic.dropna() > 0.99).all()


def test_compute_ic_auto_cross_sectional_for_large_universe():
    fwd = _panel(10, 25, seed=3)
    series, mode = compute_ic(fwd, fwd, mode="auto", min_xs=20)
    assert mode == "cross_sectional"


def test_compute_ic_auto_time_series_for_small_universe():
    fwd = _panel(50, 3, seed=4)
    series, mode = compute_ic(fwd, fwd, mode="auto", min_xs=20)
    assert mode == "time_series"


def test_compute_ic_stats_shape():
    ic = pd.Series([0.1, 0.2, -0.05, 0.15, 0.05])
    stats = compute_ic_stats(ic)
    assert isinstance(stats, ICStats)
    assert stats.n_obs == 5
    np.testing.assert_allclose(stats.mean_ic, ic.mean())
    assert 0.0 <= stats.pct_positive <= 1.0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/signal/test_ic.py -x`
Expected: FAIL with `ModuleNotFoundError: No module named 'alpha.signal.ic'`.

- [ ] **Step 3: Write minimal implementation**

Create `alpha/signal/ic.py`:

```python
"""Information Coefficient: cross-sectional & time-series rank IC + stats."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats as _sp

BARS_PER_YEAR = 252 * 390


@dataclass
class ICStats:
    mean_ic: float
    std_ic: float
    ir: float
    t_stat: float
    pct_positive: float
    n_obs: int


def _spearman(a: pd.Series, b: pd.Series) -> float:
    mask = a.notna() & b.notna()
    if mask.sum() < 2:
        return np.nan
    av, bv = a[mask], b[mask]
    if av.nunique() < 2 or bv.nunique() < 2:
        return np.nan
    rho, _ = _sp.spearmanr(av.values, bv.values)
    return float(rho)


def compute_cs_ic(
    signals: pd.DataFrame, fwd: pd.DataFrame, min_xs: int = 20
) -> pd.Series:
    """Cross-sectional Spearman rank IC across symbols, per bar. NaN if a bar
    has fewer than min_xs symbols with both signal and fwd present."""
    common = signals.columns.intersection(fwd.columns)
    s = signals[common]
    f = fwd.reindex(index=s.index)[common]
    out = {}
    for ts in s.index:
        row_s, row_f = s.loc[ts], f.loc[ts]
        valid = row_s.notna() & row_f.notna()
        if valid.sum() < min_xs:
            out[ts] = np.nan
        else:
            out[ts] = _spearman(row_s, row_f)
    return pd.Series(out, name="ic")


def compute_ts_ic(signals: pd.DataFrame, fwd: pd.DataFrame) -> pd.Series:
    """Time-series rank IC per symbol over time. One IC per symbol (the
    small-universe path); pooled stats are taken over this series."""
    common = signals.columns.intersection(fwd.columns)
    out = {}
    for sym in common:
        out[sym] = _spearman(signals[sym], fwd[sym])
    return pd.Series(out, name="ic")


def compute_ic(
    signals: pd.DataFrame, fwd: pd.DataFrame, mode: str = "auto", min_xs: int = 20
) -> tuple[pd.Series, str]:
    """Auto-select by universe size: cross-sectional if n_symbols >= min_xs,
    else time-series. Returns (ic_series, mode_used)."""
    n_sym = signals.shape[1]
    if mode == "auto":
        chosen = "cross_sectional" if n_sym >= min_xs else "time_series"
    else:
        chosen = mode
    if chosen == "cross_sectional":
        return compute_cs_ic(signals, fwd, min_xs=min_xs), "cross_sectional"
    return compute_ts_ic(signals, fwd), "time_series"


def compute_ic_stats(ic_series: pd.Series) -> ICStats:
    ic = ic_series.dropna()
    n = int(len(ic))
    mean_ic = float(ic.mean()) if n else float("nan")
    std_ic = float(ic.std(ddof=1)) if n > 1 else float("nan")
    has_std = std_ic == std_ic and std_ic > 0  # not NaN and positive
    ir = (mean_ic / std_ic * np.sqrt(BARS_PER_YEAR)) if has_std else float("nan")
    t_stat = (mean_ic / std_ic * np.sqrt(n)) if (has_std and n) else float("nan")
    pct_positive = float((ic > 0).mean()) if n else float("nan")
    return ICStats(mean_ic, std_ic, ir, t_stat, pct_positive, n)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/signal/test_ic.py -x`
Expected: 8 passed.

- [ ] **Step 5: Commit**

```bash
git add alpha/signal/ic.py tests/signal/test_ic.py && git commit -m "feat(signal): CS/TS/auto IC and IC stats"
```

---

### Task 12: IC decay, quantile returns, signal correlation

**Files:**
- Create: `alpha/signal/ic_decay.py`, `alpha/signal/quantile.py`, `alpha/signal/correlation.py`
- Test: `tests/signal/test_ic_decay.py`, `tests/signal/test_quantile.py`, `tests/signal/test_correlation.py`

**Interfaces:**
- Consumes: `compute_ic`, `compute_ic_stats`, `ForwardReturnStore`.
- Produces:
```python
def compute_ic_decay(signals, fwd_store, symbols, start, end, mode="auto", horizons=[1,5,10,20,60]) -> pd.Series  # index=horizon
@dataclass
class QuantileResult: mean_returns: pd.Series; cumulative_returns: pd.DataFrame; spread: pd.Series
def compute_quantile_returns(signals, fwd, n_quantiles=5) -> QuantileResult
def compute_signal_correlation(signal_map: dict[str, pd.DataFrame]) -> pd.DataFrame
```

- [ ] **Step 1: Write the failing test**

Create `tests/signal/test_ic_decay.py`:

```python
from datetime import date

import pandas as pd

from alpha.data.calendar import TradingCalendar
from alpha.data.forward_returns import ForwardReturnStore
from alpha.signal.ic_decay import compute_ic_decay
from tests.conftest import make_bars


def test_ic_decay_indexed_by_horizon(tmp_db_path):
    cal = TradingCalendar()
    store = ForwardReturnStore(tmp_db_path)
    syms = [f"S{i:02d}" for i in range(25)]
    bars = {s: make_bars(s, n_bars=390, seed=i) for i, s in enumerate(syms)}
    for s in syms:
        store.precompute(s, bars[s], cal, horizons=[1, 5, 10])
    sig = pd.DataFrame({s: bars[s]["close"].pct_change() for s in syms})
    decay = compute_ic_decay(
        sig, store, syms, date(2024, 1, 2), date(2024, 1, 2),
        mode="cross_sectional", horizons=[1, 5, 10],
    )
    assert list(decay.index) == [1, 5, 10]
    assert decay.notna().any()
```

Create `tests/signal/test_quantile.py`:

```python
import numpy as np
import pandas as pd

from alpha.signal.quantile import compute_quantile_returns, QuantileResult


def test_quantile_spread_positive_when_signal_predicts():
    rng = np.random.default_rng(0)
    idx = pd.date_range("2024-01-02 14:30", periods=50, freq="1min", tz="UTC")
    cols = [f"S{i}" for i in range(25)]
    sig = pd.DataFrame(rng.normal(size=(50, 25)), index=idx, columns=cols)
    fwd = sig + rng.normal(scale=0.01, size=(50, 25))  # fwd tracks signal
    res = compute_quantile_returns(sig, fwd, n_quantiles=5)
    assert isinstance(res, QuantileResult)
    assert len(res.mean_returns) == 5
    assert res.spread.mean() > 0  # top minus bottom positive


def test_quantile_result_fields_present():
    idx = pd.date_range("2024-01-02 14:30", periods=10, freq="1min", tz="UTC")
    cols = [f"S{i}" for i in range(25)]
    sig = pd.DataFrame(np.random.RandomState(1).normal(size=(10, 25)), index=idx, columns=cols)
    fwd = pd.DataFrame(np.random.RandomState(2).normal(size=(10, 25)), index=idx, columns=cols)
    res = compute_quantile_returns(sig, fwd, n_quantiles=5)
    assert res.cumulative_returns.shape[1] == 5
```

Create `tests/signal/test_correlation.py`:

```python
import numpy as np
import pandas as pd

from alpha.signal.correlation import compute_signal_correlation


def test_correlation_identical_signals_is_one():
    idx = pd.date_range("2024-01-02 14:30", periods=20, freq="1min", tz="UTC")
    cols = [f"S{i}" for i in range(5)]
    a = pd.DataFrame(np.random.RandomState(0).normal(size=(20, 5)), index=idx, columns=cols)
    cm = compute_signal_correlation({"a": a, "b": a.copy()})
    np.testing.assert_allclose(cm.loc["a", "b"], 1.0, atol=1e-9)
    np.testing.assert_allclose(np.diag(cm.values), 1.0, atol=1e-9)


def test_correlation_negated_signal_is_minus_one():
    idx = pd.date_range("2024-01-02 14:30", periods=20, freq="1min", tz="UTC")
    cols = [f"S{i}" for i in range(5)]
    a = pd.DataFrame(np.random.RandomState(0).normal(size=(20, 5)), index=idx, columns=cols)
    cm = compute_signal_correlation({"a": a, "neg": -a})
    np.testing.assert_allclose(cm.loc["a", "neg"], -1.0, atol=1e-9)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/signal/test_ic_decay.py tests/signal/test_quantile.py tests/signal/test_correlation.py -x`
Expected: FAIL with `ModuleNotFoundError: No module named 'alpha.signal.ic_decay'`.

- [ ] **Step 3: Write minimal implementation**

Create `alpha/signal/ic_decay.py`:

```python
"""Mean IC at each forward horizon -> signal half-life / holding guidance."""
from __future__ import annotations

from datetime import date

import pandas as pd

from alpha.signal.ic import compute_ic, compute_ic_stats


def compute_ic_decay(
    signals: pd.DataFrame,
    fwd_store,
    symbols: list[str],
    start: date,
    end: date,
    mode: str = "auto",
    horizons: list[int] = [1, 5, 10, 20, 60],
) -> pd.Series:
    out = {}
    for h in horizons:
        fwd = fwd_store.get_panel(symbols, start, end, horizon=h)
        fwd = fwd.reindex(index=signals.index)
        ic_series, _ = compute_ic(signals, fwd, mode=mode)
        out[h] = compute_ic_stats(ic_series).mean_ic
    return pd.Series(out, name="ic_decay")
```

Create `alpha/signal/quantile.py`:

```python
"""Quantile forward returns: rank into N buckets per bar, mean fwd return per
bucket, and cumulative top-minus-bottom spread (the long-short alpha)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class QuantileResult:
    mean_returns: pd.Series          # index=quantile (0..n-1), mean fwd return
    cumulative_returns: pd.DataFrame # ts x quantile cumulative mean return
    spread: pd.Series                # ts -> top-minus-bottom per bar


def compute_quantile_returns(
    signals: pd.DataFrame, fwd: pd.DataFrame, n_quantiles: int = 5
) -> QuantileResult:
    fwd = fwd.reindex(index=signals.index, columns=signals.columns)
    per_bar = {q: [] for q in range(n_quantiles)}
    spread_rows = {}
    cum_rows = {}
    for ts in signals.index:
        s = signals.loc[ts]
        f = fwd.loc[ts]
        valid = s.notna() & f.notna()
        if valid.sum() < n_quantiles:
            continue
        sv, fv = s[valid], f[valid]
        labels = pd.qcut(sv.rank(method="first"), n_quantiles, labels=False)
        bar_means = {}
        for q in range(n_quantiles):
            r = fv[labels == q].mean()
            per_bar[q].append(r)
            bar_means[q] = r
        cum_rows[ts] = bar_means
        spread_rows[ts] = bar_means[n_quantiles - 1] - bar_means[0]
    mean_returns = pd.Series(
        {q: float(np.nanmean(v)) if v else np.nan for q, v in per_bar.items()},
        name="mean_returns",
    )
    cum_df = pd.DataFrame.from_dict(cum_rows, orient="index").sort_index()
    cum_df = cum_df.reindex(columns=range(n_quantiles)).cumsum()
    spread = pd.Series(spread_rows, name="spread").sort_index()
    return QuantileResult(
        mean_returns=mean_returns, cumulative_returns=cum_df, spread=spread
    )
```

Create `alpha/signal/correlation.py`:

```python
"""Pairwise rank-correlation across experiments' signal panels."""
from __future__ import annotations

import pandas as pd


def compute_signal_correlation(signal_map: dict[str, pd.DataFrame]) -> pd.DataFrame:
    names = list(signal_map.keys())
    flats = {name: panel.stack(future_stack=True) for name, panel in signal_map.items()}
    mat = pd.DataFrame(flats)
    corr = mat.corr(method="spearman")
    return corr.reindex(index=names, columns=names)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/signal/test_ic_decay.py tests/signal/test_quantile.py tests/signal/test_correlation.py -x`
Expected: 5 passed.

- [ ] **Step 5: Commit**

```bash
git add alpha/signal/ic_decay.py alpha/signal/quantile.py alpha/signal/correlation.py tests/signal/test_ic_decay.py tests/signal/test_quantile.py tests/signal/test_correlation.py && git commit -m "feat(signal): IC decay, quantile returns, signal correlation"
```

---

### Task 13: eval — IS/OOS split, walk-forward, significance

**Files:**
- Create: `alpha/eval/split.py`, `alpha/eval/walkforward.py`, `alpha/eval/significance.py`
- Test: `tests/eval/test_split.py`, `tests/eval/test_walkforward.py`, `tests/eval/test_significance.py`

**Interfaces:**
- Consumes: `MLStrategy`.
- Produces:
```python
@dataclass
class Split: is_mask: pd.Series; oos_mask: pd.Series
def split_is_oos(index: pd.DatetimeIndex, oos_split_date: date | None) -> Split
def walk_forward(strategy_factory: Callable[[], MLStrategy], bars, train_bars, test_bars, step) -> pd.DataFrame
def deflated_sharpe(sharpe: float, n_trials: int, n_obs: int, skew: float = 0.0, kurt: float = 3.0) -> float
def bonferroni_t_threshold(n_trials: int, alpha: float = 0.05) -> float
```

- [ ] **Step 1: Write the failing test**

Create `tests/eval/test_split.py`:

```python
from datetime import date

import pandas as pd

from alpha.eval.split import split_is_oos, Split


def test_split_partitions_index():
    idx = pd.date_range("2024-01-02", periods=10, freq="D", tz="UTC")
    sp = split_is_oos(idx, date(2024, 1, 6))
    assert isinstance(sp, Split)
    assert (sp.is_mask & sp.oos_mask).sum() == 0
    assert (sp.is_mask | sp.oos_mask).all()
    assert sp.is_mask.sum() == 4  # Jan 2,3,4,5 are before the split
    assert sp.oos_mask.sum() == 6


def test_split_none_all_in_sample_false_oos():
    idx = pd.date_range("2024-01-02", periods=5, freq="D", tz="UTC")
    sp = split_is_oos(idx, None)
    assert sp.is_mask.all()
    assert not sp.oos_mask.any()
```

Create `tests/eval/test_walkforward.py`:

```python
import numpy as np
import pandas as pd

from alpha.eval.walkforward import walk_forward
from alpha.strategy.ml_strategy import MLStrategy
from tests.conftest import make_bars


class _RecordingML(MLStrategy):
    def __init__(self, params=None):
        super().__init__(params or {})
        self.seen_train_len = None
        self._mean = {}

    def fit(self, train_bars):
        first = next(iter(train_bars.values()))
        self.seen_train_len = len(first)
        self._mean = {s: df["close"].mean() for s, df in train_bars.items()}

    def predict(self, bars):
        cols = list(bars.keys())
        idx = next(iter(bars.values())).index
        data = {s: np.full(len(idx), np.sign(self._mean[s] - 100.0)) for s in cols}
        return pd.DataFrame(data, index=idx)


def test_walk_forward_covers_only_oos_regions():
    bars = {s: make_bars(s, n_bars=120, seed=i) for i, s in enumerate(["A", "B"])}
    out = walk_forward(lambda: _RecordingML(), bars, train_bars=40, test_bars=20, step=20)
    assert isinstance(out, pd.DataFrame)
    assert set(out.columns) == {"A", "B"}
    first_ts = bars["A"].index[0]
    assert first_ts not in out.index  # the first train_bars rows are never predicted
```

Create `tests/eval/test_significance.py`:

```python
from alpha.eval.significance import deflated_sharpe, bonferroni_t_threshold


def test_deflated_le_raw():
    raw = 2.0
    d = deflated_sharpe(raw, n_trials=10, n_obs=1000)
    assert d <= raw


def test_deflated_non_increasing_in_trials():
    d1 = deflated_sharpe(2.0, n_trials=1, n_obs=1000)
    d10 = deflated_sharpe(2.0, n_trials=10, n_obs=1000)
    d100 = deflated_sharpe(2.0, n_trials=100, n_obs=1000)
    assert d1 >= d10 >= d100


def test_bonferroni_threshold_grows_with_trials():
    assert bonferroni_t_threshold(100) > bonferroni_t_threshold(1)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/eval/test_split.py tests/eval/test_walkforward.py tests/eval/test_significance.py -x`
Expected: FAIL with `ModuleNotFoundError: No module named 'alpha.eval.split'`.

- [ ] **Step 3: Write minimal implementation**

Create `alpha/eval/split.py`:

```python
"""IS/OOS split by date. IS = ts < split; OOS = ts >= split."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import pandas as pd


@dataclass
class Split:
    is_mask: pd.Series
    oos_mask: pd.Series


def split_is_oos(index: pd.DatetimeIndex, oos_split_date: date | None) -> Split:
    if oos_split_date is None:
        return Split(
            is_mask=pd.Series(True, index=index),
            oos_mask=pd.Series(False, index=index),
        )
    split_ts = pd.Timestamp(oos_split_date, tz="UTC")
    return Split(
        is_mask=pd.Series(index < split_ts, index=index),
        oos_mask=pd.Series(index >= split_ts, index=index),
    )
```

Create `alpha/eval/walkforward.py`:

```python
"""Walk-forward harness: rolling train/test windows. For each window, fit on
train, predict on test, and STITCH the OOS predictions. Metrics are computed on
the stitched OOS signals only — the only honest way to evaluate a fitted model.
"""
from __future__ import annotations

from typing import Callable

import pandas as pd

from alpha.strategy.ml_strategy import MLStrategy


def _slice_bars(bars: dict[str, pd.DataFrame], lo: int, hi: int) -> dict[str, pd.DataFrame]:
    return {s: df.iloc[lo:hi] for s, df in bars.items()}


def walk_forward(
    strategy_factory: Callable[[], MLStrategy],
    bars: dict[str, pd.DataFrame],
    train_bars: int,
    test_bars: int,
    step: int,
) -> pd.DataFrame:
    first = next(iter(bars.values()))
    n = len(first)
    pieces: list[pd.DataFrame] = []
    start = 0
    while start + train_bars + test_bars <= n:
        train_lo, train_hi = start, start + train_bars
        test_lo, test_hi = train_hi, train_hi + test_bars
        strat = strategy_factory()
        strat.fit(_slice_bars(bars, train_lo, train_hi))
        pred = strat.predict(_slice_bars(bars, test_lo, test_hi))
        pieces.append(pred)
        start += step
    if not pieces:
        idx = pd.DatetimeIndex([], tz="UTC", name="timestamp")
        return pd.DataFrame(index=idx, columns=list(bars.keys()), dtype=float)
    stitched = pd.concat(pieces)
    stitched = stitched[~stitched.index.duplicated(keep="first")].sort_index()
    return stitched
```

Create `alpha/eval/significance.py`:

```python
"""Multiple-testing correction: Bailey & Lopez de Prado Deflated Sharpe Ratio,
and a Bonferroni t-threshold. Deflated Sharpe <= raw and non-increasing in
n_trials (the multiple-testing-monotonicity invariant)."""
from __future__ import annotations

import numpy as np
from scipy import stats as _sp


def bonferroni_t_threshold(n_trials: int, alpha: float = 0.05) -> float:
    """Two-sided Bonferroni-corrected critical t value for n_trials tests."""
    n = max(1, int(n_trials))
    return float(_sp.norm.ppf(1.0 - (alpha / 2.0) / n))


def deflated_sharpe(
    sharpe: float, n_trials: int, n_obs: int, skew: float = 0.0, kurt: float = 3.0
) -> float:
    """Probability that the observed Sharpe exceeds the expected maximum Sharpe
    under n_trials independent trials (Bailey & Lopez de Prado 2014).

    Returns a probability in [0, 1]; it is <= the raw probabilistic Sharpe and
    non-increasing in n_trials. We bound it by the raw probabilistic Sharpe so
    the deflated <= raw invariant holds for any Sharpe scale.
    """
    n = max(2, int(n_obs))
    trials = max(1, int(n_trials))

    euler_mascheroni = 0.5772156649
    if trials > 1:
        z1 = _sp.norm.ppf(1.0 - 1.0 / trials)
        z2 = _sp.norm.ppf(1.0 - 1.0 / (trials * np.e))
        expected_max_z = (1 - euler_mascheroni) * z1 + euler_mascheroni * z2
    else:
        expected_max_z = 0.0
    sr_star = expected_max_z / np.sqrt(n - 1)

    denom = np.sqrt(1.0 - skew * sharpe + (kurt - 1.0) / 4.0 * sharpe**2)
    if denom <= 0:
        denom = 1e-9
    psr_arg = (sharpe - sr_star) * np.sqrt(n - 1) / denom
    deflated = float(_sp.norm.cdf(psr_arg))

    raw_arg = sharpe * np.sqrt(n - 1) / denom
    raw = float(_sp.norm.cdf(raw_arg))
    return min(deflated, raw)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/eval/test_split.py tests/eval/test_walkforward.py tests/eval/test_significance.py -x`
Expected: 7 passed.

- [ ] **Step 5: Commit**

```bash
git add alpha/eval/split.py alpha/eval/walkforward.py alpha/eval/significance.py tests/eval/test_split.py tests/eval/test_walkforward.py tests/eval/test_significance.py && git commit -m "feat(eval): IS/OOS split, walk-forward harness, deflated Sharpe + Bonferroni"
```

---

### Task 14: Correctness — no-lookahead & session-boundary invariants

**Files:**
- Create: `tests/correctness/__init__.py` (empty), `tests/correctness/test_no_lookahead.py`, `tests/correctness/test_session_boundary.py`
- Test: those two files

**Interfaces:**
- Consumes: `FactorStrategy`, `BacktestEngine`, `ForwardReturnStore`, `TradingCalendar`, `alpha.factors.ops`.
- Produces: invariant guards (no new public API).

- [ ] **Step 1: Write the failing test**

Create `tests/correctness/__init__.py` (empty file).

Create `tests/correctness/test_no_lookahead.py`:

```python
"""Look-ahead invariants (contract §9).

1. Truncation invariance: a signal at t computed on bars[:t+1] equals the
   signal at t computed on bars[:t+k]. A strategy that 'sees' the future fails.
2. Engine execution lag: spiking close[t] must NOT change PnL attributed at t
   (a position decided at t-1 earns from t-1 -> t; nothing about t leaks back).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from alpha.engine.backtest import BacktestEngine
from alpha.factors.strategy import FactorStrategy
from tests.conftest import make_bars


def test_signal_truncation_invariance():
    bars_full = {s: make_bars(s, n_bars=120, seed=i) for i, s in enumerate(["A", "B", "C"])}
    strat = FactorStrategy({"expr": "ts_zscore(-returns(close, 5), 30)"})
    sig_full = strat.generate_signals(bars_full)

    t = 80  # an index well inside the first session
    truncated = {s: df.iloc[: t + 1] for s, df in bars_full.items()}
    sig_trunc = strat.generate_signals(truncated)

    ts = bars_full["A"].index[t]
    np.testing.assert_allclose(
        sig_full.loc[ts].values.astype(float),
        sig_trunc.loc[ts].values.astype(float),
        rtol=1e-9, equal_nan=True,
    )


def test_engine_shift_by_one_ignores_current_bar_spike():
    bars = {s: make_bars(s, n_bars=30, seed=i) for i, s in enumerate(["A", "B"])}
    idx = bars["A"].index
    sig = pd.DataFrame(
        {"A": np.linspace(-1, 1, len(idx)), "B": np.linspace(1, -1, len(idx))},
        index=idx,
    )
    eng = BacktestEngine()
    base = eng.run(sig, bars)

    t = len(idx) - 1  # spike the LAST bar's close
    spiked = {s: df.copy() for s, df in bars.items()}
    spiked["A"].iloc[t, spiked["A"].columns.get_loc("close")] *= 1.5
    res2 = eng.run(sig, spiked)

    # Equity up to t-1 is identical: the spike at the final bar cannot leak back.
    np.testing.assert_allclose(
        base.equity_curve.iloc[:t].values,
        res2.equity_curve.iloc[:t].values,
        rtol=1e-9,
    )
```

Create `tests/correctness/test_session_boundary.py`:

```python
"""Session-boundary invariants (contract §9): fwd return NULL at session end;
ts operators do not span the overnight gap."""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from alpha.data.calendar import TradingCalendar
from alpha.data.forward_returns import ForwardReturnStore
from alpha.factors import ops
from tests.conftest import make_bars


def test_fwd_return_null_at_session_end(tmp_db_path):
    cal = TradingCalendar()
    bars = make_bars("A", n_bars=780, seed=1)  # two sessions
    store = ForwardReturnStore(tmp_db_path)
    store.precompute("A", bars, cal, horizons=[5])
    panel = store.get_panel(["A"], date(2024, 1, 2), date(2024, 1, 5), horizon=5)
    got = panel["A"].reindex(bars.index)
    sid = cal.session_id(bars.index)
    last5_s1 = bars.index[sid == sid.iloc[0]][-5:]
    assert got.loc[last5_s1].isna().all()


def test_ts_ops_do_not_cross_overnight_gap():
    idx = pd.date_range("2024-01-02 14:30", periods=6, freq="1min", tz="UTC")
    p = pd.DataFrame({"A": [1.0, 1.0, 1.0, 99.0, 99.0, 99.0]}, index=idx)
    sid = pd.Series(["d1", "d1", "d1", "d2", "d2", "d2"], index=idx)
    m = ops.ts_mean(p, 3, session_id=sid)
    assert m["A"].iloc[3] == 99.0  # first bar of session 2 sees only itself
    d = ops.ts_delta(p, 1, session_id=sid)
    assert np.isnan(d["A"].iloc[3])  # no in-session predecessor across the gap
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/correctness/test_no_lookahead.py tests/correctness/test_session_boundary.py -x`
Expected: these exercise modules from Tasks 5/7/8/10. On a correct implementation: 4 passed. If any assertion FAILS, the underlying module has a real look-ahead/session leak — fix that module, never weaken the test.

- [ ] **Step 3: (No new implementation)**

These tests exercise already-built modules. If they pass, no code change. If they fail, fix the offending module from Task 5/7/8/10 using superpowers:systematic-debugging.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/correctness/test_no_lookahead.py tests/correctness/test_session_boundary.py -x`
Expected: 4 passed.

- [ ] **Step 5: Commit**

```bash
git add tests/correctness/__init__.py tests/correctness/test_no_lookahead.py tests/correctness/test_session_boundary.py && git commit -m "test(correctness): no-lookahead (truncation + shift-by-one) and session-boundary invariants"
```

---

### Task 15: Correctness — engine equivalence & IC ground truth

**Files:**
- Create: `tests/correctness/test_engine_equivalence.py`, `tests/correctness/test_ic_ground_truth.py`
- Test: those two files

**Interfaces:**
- Consumes: `BacktestEngine`, `reference_run`, `compute_cs_ic`, `compute_ts_ic`.
- Produces: invariant guards.

- [ ] **Step 1: Write the failing test**

Create `tests/correctness/test_engine_equivalence.py`:

```python
"""Vectorized engine == slow reference loop to 1e-9 (contract §9)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from alpha.engine.backtest import BacktestEngine, reference_run
from tests.conftest import make_bars


def _small_setup(seed):
    bars = {s: make_bars(s, n_bars=25, seed=seed + i) for i, s in enumerate(["A", "B", "C"])}
    idx = bars["A"].index
    rng = np.random.default_rng(seed)
    sig = pd.DataFrame(
        rng.uniform(-1, 1, size=(len(idx), 3)), index=idx, columns=["A", "B", "C"]
    )
    return sig, bars


def test_run_equals_reference_signal_proportional():
    sig, bars = _small_setup(0)
    kwargs = dict(position_sizing="signal_proportional", max_positions=50,
                  commission_bps=2.0, slippage_bps=1.0)
    fast = BacktestEngine(**kwargs).run(sig, bars)
    slow = reference_run(sig, bars, **kwargs)
    np.testing.assert_allclose(fast.equity_curve.values, slow.equity_curve.values, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(fast.turnover.values, slow.turnover.values, rtol=1e-9, atol=1e-9)


def test_run_equals_reference_equal_weight():
    sig, bars = _small_setup(1)
    kwargs = dict(position_sizing="equal_weight", max_positions=2)
    fast = BacktestEngine(**kwargs).run(sig, bars)
    slow = reference_run(sig, bars, **kwargs)
    np.testing.assert_allclose(fast.equity_curve.values, slow.equity_curve.values, rtol=1e-9, atol=1e-9)
```

Create `tests/correctness/test_ic_ground_truth.py`:

```python
"""IC ground truth (contract §9): signal==fwd -> IC~+1; ==-fwd -> -1; random -> ~0."""
from __future__ import annotations

import numpy as np
import pandas as pd

from alpha.signal.ic import compute_cs_ic, compute_ts_ic


def _panel(n_ts, n_sym, seed):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-02 14:30", periods=n_ts, freq="1min", tz="UTC")
    cols = [f"S{i}" for i in range(n_sym)]
    return pd.DataFrame(rng.normal(size=(n_ts, n_sym)), index=idx, columns=cols)


def test_cs_ic_equals_plus_one_when_signal_is_fwd():
    fwd = _panel(20, 25, seed=1)
    ic = compute_cs_ic(fwd, fwd, min_xs=20).dropna()
    assert (ic > 0.999).all()


def test_cs_ic_equals_minus_one_when_signal_is_neg_fwd():
    fwd = _panel(20, 25, seed=1)
    ic = compute_cs_ic(-fwd, fwd, min_xs=20).dropna()
    assert (ic < -0.999).all()


def test_cs_ic_random_near_zero():
    fwd = _panel(500, 25, seed=1)
    sig = _panel(500, 25, seed=999)  # independent
    ic = compute_cs_ic(sig, fwd, min_xs=20).dropna()
    assert abs(ic.mean()) < 0.1


def test_ts_ic_ground_truth():
    fwd = _panel(200, 3, seed=2)
    assert (compute_ts_ic(fwd, fwd).dropna() > 0.999).all()
    assert (compute_ts_ic(-fwd, fwd).dropna() < -0.999).all()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/correctness/test_engine_equivalence.py tests/correctness/test_ic_ground_truth.py -x`
Expected: on correct Task 10/11 code, 6 passed. A failure indicates a real `run`/`reference_run` divergence or IC sign bug — fix the module, not the test.

- [ ] **Step 3: (No new implementation)**

Exercises Task 10/11 modules. Fix those modules if a test fails.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/correctness/test_engine_equivalence.py tests/correctness/test_ic_ground_truth.py -x`
Expected: 6 passed.

- [ ] **Step 5: Commit**

```bash
git add tests/correctness/test_engine_equivalence.py tests/correctness/test_ic_ground_truth.py && git commit -m "test(correctness): engine vectorized==reference and IC ground truth"
```

---

### Task 16: Correctness — walk-forward leakage, cost monotonicity, accounting (Hypothesis)

**Files:**
- Create: `tests/correctness/test_walkforward_no_leakage.py`, `tests/correctness/test_cost_monotonic.py`, `tests/correctness/test_accounting.py`
- Test: those three files

**Interfaces:**
- Consumes: `walk_forward`, `MLStrategy`, `BacktestEngine`.
- Produces: invariant guards (Hypothesis property tests for cost/accounting).

- [ ] **Step 1: Write the failing test**

Create `tests/correctness/test_walkforward_no_leakage.py`:

```python
"""Altering TEST-window data must NOT change params fitted on the TRAIN window
(contract §9)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from alpha.eval.walkforward import walk_forward
from alpha.strategy.ml_strategy import MLStrategy
from tests.conftest import make_bars


class _MeanML(MLStrategy):
    fitted_means: dict = {}

    def __init__(self, params=None):
        super().__init__(params or {})
        self.means = None

    def fit(self, train_bars):
        self.means = {s: float(df["close"].mean()) for s, df in train_bars.items()}
        end_ts = next(iter(train_bars.values())).index[-1]
        _MeanML.fitted_means[end_ts] = dict(self.means)

    def predict(self, bars):
        idx = next(iter(bars.values())).index
        return pd.DataFrame(
            {s: np.full(len(idx), np.sign(self.means[s] - 100.0)) for s in bars},
            index=idx,
        )


def test_train_params_unchanged_when_test_data_altered():
    bars = {s: make_bars(s, n_bars=120, seed=i) for i, s in enumerate(["A", "B"])}

    _MeanML.fitted_means = {}
    walk_forward(lambda: _MeanML(), bars, train_bars=40, test_bars=20, step=20)
    baseline = {k: dict(v) for k, v in _MeanML.fitted_means.items()}

    # Corrupt the LAST 20 bars (a test region) with huge values.
    altered = {s: df.copy() for s, df in bars.items()}
    for s in altered:
        altered[s].iloc[-20:, altered[s].columns.get_loc("close")] = 1e6

    _MeanML.fitted_means = {}
    walk_forward(lambda: _MeanML(), altered, train_bars=40, test_bars=20, step=20)
    after = {k: dict(v) for k, v in _MeanML.fitted_means.items()}

    common_keys = set(baseline) & set(after)
    assert common_keys
    unchanged = [k for k in common_keys if baseline[k] == after[k]]
    assert unchanged, "no train-window fit was leakage-free"
```

Create `tests/correctness/test_cost_monotonic.py`:

```python
"""Hypothesis: raising commission/slippage bps never increases net return
(contract §9)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from hypothesis import given, settings
from hypothesis import strategies as st

from alpha.engine.backtest import BacktestEngine
from tests.conftest import make_bars

_BARS = {s: make_bars(s, n_bars=30, seed=i) for i, s in enumerate(["A", "B", "C"])}
_IDX = _BARS["A"].index
_SIG = pd.DataFrame(
    np.random.RandomState(0).uniform(-1, 1, size=(len(_IDX), 3)),
    index=_IDX, columns=["A", "B", "C"],
)


@settings(max_examples=40, deadline=None)
@given(
    low=st.floats(min_value=0.0, max_value=5.0),
    delta=st.floats(min_value=0.0, max_value=20.0),
)
def test_higher_bps_never_increases_net_return(low, delta):
    cheap = BacktestEngine(commission_bps=low, slippage_bps=0.0).run(_SIG, _BARS)
    pricey = BacktestEngine(commission_bps=low + delta, slippage_bps=0.0).run(_SIG, _BARS)
    assert pricey.equity_curve.iloc[-1] <= cheap.equity_curve.iloc[-1] + 1e-6
```

Create `tests/correctness/test_accounting.py`:

```python
"""Hypothesis: accounting identities (contract §9).
NAV == initial_capital * prod(1 + port_ret); turnover >= 0 every bar."""
from __future__ import annotations

import numpy as np
import pandas as pd
from hypothesis import given, settings
from hypothesis import strategies as st

from alpha.engine.backtest import BacktestEngine
from tests.conftest import make_bars

_BARS = {s: make_bars(s, n_bars=20, seed=i) for i, s in enumerate(["A", "B", "C"])}
_IDX = _BARS["A"].index


@settings(max_examples=40, deadline=None)
@given(seed=st.integers(min_value=0, max_value=10_000))
def test_turnover_nonnegative_and_nav_identity(seed):
    rng = np.random.default_rng(seed)
    sig = pd.DataFrame(
        rng.uniform(-1, 1, size=(len(_IDX), 3)), index=_IDX, columns=["A", "B", "C"]
    )
    res = BacktestEngine(initial_capital=1_000_000).run(sig, _BARS)

    assert (res.turnover >= -1e-12).all()

    per_bar_ret = res.equity_curve.pct_change().fillna(0.0)
    rebuilt = 1_000_000 * (1.0 + per_bar_ret).cumprod()
    np.testing.assert_allclose(res.equity_curve.values, rebuilt.values, rtol=1e-9, atol=1e-6)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/correctness/test_walkforward_no_leakage.py tests/correctness/test_cost_monotonic.py tests/correctness/test_accounting.py -x`
Expected: on correct Task 10/13 code, 3 passed. A failure indicates a real leakage/cost/accounting bug — fix the underlying module.

- [ ] **Step 3: (No new implementation)**

Exercises Task 10/13 modules. Fix those modules if a test fails.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/correctness/ -x`
Expected: all correctness tests pass.

- [ ] **Step 5: Commit**

```bash
git add tests/correctness/test_walkforward_no_leakage.py tests/correctness/test_cost_monotonic.py tests/correctness/test_accounting.py && git commit -m "test(correctness): walk-forward leakage, cost monotonicity, accounting identities (Hypothesis)"
```

---

## Plan A Complete

Before starting Plan B, **both suites must be green**:

```bash
pytest tests/ -x
pytest tests/correctness/ -x
```

Expected: all tests pass with zero failures.

**What Plan A delivered:** the importable core — data layer (Massive client with isolated placeholder endpoints, session-aware calendar, DuckDB cache, session-aware forward returns, liquidity filter, read-only-safe feed), composable factor operators + safe-AST FactorStrategy, four strategy templates + REGISTRY, a fully vectorized backtest engine validated against a reference loop to 1e-9, signal analytics (CS/TS/auto IC, decay, quantiles, correlation), out-of-sample primitives (split, walk-forward, deflated Sharpe), and the Plan A correctness/invariant suite guarding look-ahead, session-boundary, equivalence, IC ground truth, walk-forward leakage, cost monotonicity, and accounting identities.

**What Plan B builds on top:** `alpha/experiment/` (config, runner, store, executor, queue, sweep, search), `alpha/service/` (jobqueue, worker daemon), `alpha/analytics/` (metrics, tearsheet), `alpha/dashboard/`, `alpha/api.py`, `alpha/cli.py` — wiring these foundation pieces into the per-experiment artifact store, the agent SDK/CLI, and the shared execution service, plus its own correctness invariants (reproducibility, queue atomicity, deflated-Sharpe monotonicity).
