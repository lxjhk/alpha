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


def test_liquidity_filter_honors_lookback_days():
    # 3 trading sessions (3 unique calendar days): the first two are highly
    # liquid, the most recent day is illiquid. A short lookback that sees only
    # the recent illiquid day should DROP the symbol; a long lookback that
    # averages in the liquid history should KEEP it.
    df = make_bars("SYM", n_bars=390 * 3, seed=1)
    df["close"] = 100.0
    days = df.index.normalize()
    last_day = days.unique().max()
    df.loc[days == last_day, "volume"] = 1.0  # recent day ~ $100/bar
    df.loc[days != last_day, "volume"] = 1_000_000.0  # earlier days $100M/bar

    lf = LiquidityFilter()
    # Only the last (illiquid) day in the window -> fails.
    assert lf.filter(["SYM"], {"SYM": df}, min_adv_usd=10_000_000, lookback_days=1) == []
    # Full history -> the two liquid days dominate the average -> passes.
    assert lf.filter(["SYM"], {"SYM": df}, min_adv_usd=10_000_000, lookback_days=20) == [
        "SYM"
    ]
