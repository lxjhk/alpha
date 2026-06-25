"""Alpha platform CLI — user-facing + agent entry point.

Contract §4.9: Click group ``cli`` with every command supporting ``--json``.

Environment variables
---------------------
ALPHA_DATA_DB      Path to DuckDB data file (default: data/data.duckdb)
ALPHA_RESULTS_DIR  Directory for experiment results (default: results)
MASSIVE_API_KEY    API key for the Massive data provider
MASSIVE_API_URL    Base URL for the Massive API
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import click

# ---------------------------------------------------------------------------
# .env auto-loader (no external dependencies)
# ---------------------------------------------------------------------------


def _load_dotenv(env_path: Path | None = None) -> None:
    """Load KEY=VALUE lines from a .env file into os.environ.

    - Does NOT override variables that are already set in the environment.
    - Silently does nothing if the file does not exist.
    - Never logs or prints the values loaded (credentials safety).
    """
    if env_path is None:
        # Repo root: directory containing this file's package → two levels up.
        env_path = Path(__file__).parent.parent / ".env"
    try:
        text = env_path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return
    for raw_line in text.splitlines():
        line = raw_line.strip()
        # Skip blanks and comments
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip()
        # Strip surrounding quotes (single or double)
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ('"', "'"):
            value = value[1:-1]
        # Do NOT override a pre-set env var
        if key and key not in os.environ:
            os.environ[key] = value


# Load .env at module import time so every CLI command picks up credentials.
_load_dotenv()

import alpha.api as api
from alpha.experiment.config import ExperimentConfig
from alpha.experiment.executor import LocalExecutor
from alpha.experiment.queue import ExperimentQueue
from alpha.experiment.runner import ExperimentRunner
from alpha.experiment.search import generate as search_generate
from alpha.experiment.search import rank as search_rank
from alpha.experiment.store import ResultStore
from alpha.experiment.sweep import ParameterSweep
from alpha.service.worker import run_worker


# ---------------------------------------------------------------------------
# Env helpers
# ---------------------------------------------------------------------------


def _results_dir() -> Path:
    return Path(os.environ.get("ALPHA_RESULTS_DIR", "results"))


def _data_db() -> Path:
    return Path(os.environ.get("ALPHA_DATA_DB", "data/data.duckdb"))


def _emit(obj, as_json: bool) -> None:
    """Print *obj* as JSON (--json mode) or human-readable (rich/str) otherwise."""
    if as_json:
        click.echo(json.dumps(obj, default=str))
    else:
        click.echo(obj)


def _build_feed(read_only: bool):
    """Construct a DataFeed from env-configured paths and credentials."""
    from alpha.data.cache import DataCache
    from alpha.data.calendar import TradingCalendar
    from alpha.data.feed import DataFeed
    from alpha.data.forward_returns import ForwardReturnStore

    client = None
    if not read_only:
        from alpha.data.client import MassiveAPIClient

        client = MassiveAPIClient(
            api_key=os.environ.get("MASSIVE_API_KEY", ""),
            base_url=os.environ.get(
                "MASSIVE_API_URL", "https://api.massiveapi.com/v1"
            ),
        )
    db = _data_db()
    cache = DataCache(db, read_only=read_only)
    fwd = ForwardReturnStore(db, read_only=read_only)
    return DataFeed(client, cache, fwd, TradingCalendar(), read_only=read_only)


# ---------------------------------------------------------------------------
# Root group
# ---------------------------------------------------------------------------


@click.group()
def cli() -> None:
    """Alpha research platform CLI."""


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------


@cli.group()
def data() -> None:
    """Data fetch / precompute commands."""


@data.command("fetch")
@click.option("--universe-file", type=click.Path(), default=None)
@click.option("--start", required=True, help="Start date ISO-8601")
@click.option("--end", required=True, help="End date ISO-8601")
@click.option("--json", "as_json", is_flag=True)
def data_fetch(universe_file, start, end, as_json):
    """Prefetch OHLCV bars into data.duckdb (writer mode)."""
    from datetime import date as _date

    symbols: list[str] = []
    if universe_file:
        from alpha.data.universe import load_universe_file

        symbols = load_universe_file(Path(universe_file))

    feed = _build_feed(read_only=False)
    feed.ensure_present(symbols, _date.fromisoformat(start), _date.fromisoformat(end))
    _emit({"fetched": symbols, "start": start, "end": end}, as_json)


@data.command("precompute-returns")
@click.option("--universe-file", type=click.Path(), default=None)
@click.option("--start", required=True)
@click.option("--end", required=True)
@click.option(
    "--horizons",
    multiple=True,
    type=int,
    default=(1, 5, 10, 20, 60),
    help="Forward-return horizons (bars). Repeatable.",
)
@click.option("--json", "as_json", is_flag=True)
def data_precompute(universe_file, start, end, horizons, as_json):
    """Recompute FORWARD RETURNS for a universe/range from already-cached bars.

    Distinct from ``data fetch`` (which gets bars): this reads bars that are
    already in the cache and (re)computes forward returns at the requested
    horizons.  Lets a user add new horizons without re-fetching bars.
    """
    from datetime import date as _date

    symbols: list[str] = []
    if universe_file:
        from alpha.data.universe import load_universe_file

        symbols = load_universe_file(Path(universe_file))

    horizons_list = list(horizons)
    feed = _build_feed(read_only=False)
    start_d, end_d = _date.fromisoformat(start), _date.fromisoformat(end)

    precomputed: list[str] = []
    missing: list[str] = []
    for sym in symbols:
        bars = feed.cache.get(sym, start_d, end_d)
        if bars is None or bars.empty:
            missing.append(sym)
            continue
        feed.fwd_store.precompute(sym, bars, feed.calendar, horizons=horizons_list)
        precomputed.append(sym)

    if missing and not as_json:
        click.echo(
            f"Bars not cached for {missing}; run `alpha data fetch` first."
        )
    _emit(
        {
            "precomputed": precomputed,
            "missing": missing,
            "horizons": horizons_list,
            "start": start,
            "end": end,
        },
        as_json,
    )


# ---------------------------------------------------------------------------
# signal
# ---------------------------------------------------------------------------


@cli.command("signal")
@click.argument("config_path", type=click.Path(exists=True))
@click.option("--json", "as_json", is_flag=True)
def signal_cmd(config_path, as_json):
    """Compute IS+OOS IC / quantile stats (no backtest, fast)."""
    from alpha.factors.strategy import FactorStrategy
    from alpha.signal.ic import compute_ic, compute_ic_stats

    cfg = ExperimentConfig.from_yaml(Path(config_path))
    feed = _build_feed(read_only=True)
    symbols = cfg.resolved_universe()
    bars = feed.get_universe(
        symbols,
        cfg.experiment.start_date,
        cfg.experiment.end_date,
        cfg.universe_filter.min_adv_usd,
    )
    cls_name = cfg.strategy.class_name
    if cls_name == "FactorStrategy":
        strat = FactorStrategy(params=cfg.strategy.params)
    else:
        from alpha.strategy import REGISTRY

        strat = REGISTRY[cls_name](params=cfg.strategy.params)

    signals = strat.generate_signals(bars)
    horizon = cfg.eval.horizons[0]
    fwd = feed.fwd_store.get_panel(
        list(bars),
        cfg.experiment.start_date,
        cfg.experiment.end_date,
        horizon,
    )
    fwd = fwd.reindex(index=signals.index, columns=signals.columns)
    ic, mode = compute_ic(signals, fwd, mode=cfg.eval.ic_mode)
    stats = compute_ic_stats(ic)
    out = {
        "ic_mean": stats.mean_ic,
        "ic_ir": stats.ir,
        "ic_tstat": stats.t_stat,
        "ic_mode_used": mode,
    }
    _emit(out, as_json)


# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------


@cli.command("run")
@click.argument("config_paths", nargs=-1, type=click.Path(exists=True), required=True)
@click.option("--workers", type=int, default=None)
@click.option("--json", "as_json", is_flag=True)
def run_cmd(config_paths, workers, as_json):
    """Run one or more experiment configs.

    Single config: blocking inline run (fast).
    Multiple configs: fan-out as ONE batch via LocalExecutor (correct n_trials).
    """
    results_dir = _results_dir()
    store = ResultStore(results_dir)

    if len(config_paths) == 1:
        # Blocking single run — simplest path, avoids process-spawn overhead.
        cfg = ExperimentConfig.from_yaml(Path(config_paths[0]))
        runner = ExperimentRunner(_build_feed(read_only=True), results_dir)
        eid = runner.run(cfg)
        _emit({"id": eid, "status": store.get_meta(eid)["status"]}, as_json)
    else:
        # Multi-config: submit as ONE batch so n_trials = batch size for
        # correct deflation (contract §7, Task 7 note).
        cfgs = [ExperimentConfig.from_yaml(Path(p)) for p in config_paths]
        q = ExperimentQueue(
            store=store,
            executor=LocalExecutor(n_workers=workers),
            data_db_path=_data_db(),
        )
        ids = q.submit(cfgs)
        q.wait()
        _emit({"ids": ids}, as_json)


# ---------------------------------------------------------------------------
# sweep
# ---------------------------------------------------------------------------


@cli.command("sweep")
@click.argument("config_path", type=click.Path(exists=True))
@click.option("--workers", type=int, default=None)
@click.option("--json", "as_json", is_flag=True)
def sweep_cmd(config_path, workers, as_json):
    """Run a parameter sweep from a sweep YAML (one batch for correct deflation)."""
    import yaml

    raw = yaml.safe_load(Path(config_path).read_text())
    base = ExperimentConfig.model_validate(raw["base"])
    sweep = ParameterSweep(base, raw["sweep"], seed=base.experiment.seed)
    cfgs = sweep.generate_configs()

    store = ResultStore(_results_dir())
    q = ExperimentQueue(
        store=store,
        executor=LocalExecutor(n_workers=workers),
        data_db_path=_data_db(),
    )
    # All configs submitted as ONE batch — sweep_id shared across all.
    ids = q.submit(cfgs, sweep_id=sweep.sweep_id)
    q.wait()
    _emit(
        {"sweep_id": sweep.sweep_id, "ids": ids, "n_trials": sweep.n_trials},
        as_json,
    )


# ---------------------------------------------------------------------------
# search
# ---------------------------------------------------------------------------


@cli.command("search")
@click.argument("config_path", type=click.Path(exists=True))
@click.option("--workers", type=int, default=None)
@click.option("--json", "as_json", is_flag=True)
def search_cmd(config_path, workers, as_json):
    """Alpha search: generate → run (one batch) → rank (deflated/corr) → survivors."""
    import yaml

    space = yaml.safe_load(Path(config_path).read_text())
    cfgs = search_generate(space, seed=space.get("seed", 42))

    store = ResultStore(_results_dir())
    q = ExperimentQueue(
        store=store,
        executor=LocalExecutor(n_workers=workers),
        data_db_path=_data_db(),
    )
    # Submit ALL configs as ONE batch for correct n_trials in deflated Sharpe.
    ids = q.submit(cfgs)
    q.wait()

    # Rank ONLY this search's own batch — pre-existing experiments in the
    # results dir must not pollute the ranking. n_trials stays len(cfgs).
    df = store.get_all()
    if not df.empty and "id" in df.columns:
        df = df[df["id"].isin(ids)]
    ranked = search_rank(df, by=space.get("rank_by", "ic_ir_oos"), n_trials=len(cfgs))
    top = ranked["id"].tolist() if not ranked.empty else []
    _emit({"ids": ids, "ranked": top}, as_json)


# ---------------------------------------------------------------------------
# worker
# ---------------------------------------------------------------------------


@cli.command("worker")
@click.option("--workers", type=int, default=None)
@click.option("--poll-interval", type=float, default=1.0)
@click.option("--drain", is_flag=True, default=False, help="Drain queue then exit.")
def worker_cmd(workers, poll_interval, drain):
    """Start worker daemon(s) to process the job queue."""
    click.echo(
        f"Starting worker (workers={workers or 'cpu-1'}, drain={drain}). Ctrl-C to stop."
    )
    run_worker(
        _results_dir(),
        _data_db(),
        n_workers=workers,
        poll_interval=poll_interval,
        drain=drain,
    )


# ---------------------------------------------------------------------------
# submit / status / evaluate / promote / library (api layer)
# ---------------------------------------------------------------------------


@cli.command("submit")
@click.argument("config_path", type=click.Path(exists=True))
@click.option("--json", "as_json", is_flag=True)
def submit_cmd(config_path, as_json):
    """Submit an experiment config to the job queue (non-blocking)."""
    out = api.submit(Path(config_path))
    _emit(out, as_json)


@cli.command("status")
@click.argument("experiment_id")
@click.option("--json", "as_json", is_flag=True)
def status_cmd(experiment_id, as_json):
    """Show the status of an experiment."""
    _emit(api.status(experiment_id), as_json)


@cli.command("evaluate")
@click.argument("experiment_id")
@click.option("--json", "as_json", is_flag=True)
def evaluate_cmd(experiment_id, as_json):
    """Evaluate a completed experiment (IC, Sharpe, decay, correlation)."""
    _emit(api.evaluate(experiment_id), as_json)


@cli.command("promote")
@click.argument("experiment_id")
@click.option("--json", "as_json", is_flag=True)
def promote_cmd(experiment_id, as_json):
    """Promote a completed experiment into the alpha library."""
    api.promote(experiment_id)
    _emit({"id": experiment_id, "promoted": True}, as_json)


@cli.command("library")
@click.option("--json", "as_json", is_flag=True)
def library_cmd(as_json):
    """List all promoted alphas in the library."""
    _emit(api.library(), as_json)


# ---------------------------------------------------------------------------
# serve
# ---------------------------------------------------------------------------


@cli.command("serve")
@click.option("--port", type=int, default=8050)
def serve_cmd(port):
    """Start the Dash research dashboard."""
    from alpha.dashboard.app import main as dash_main

    dash_main(port=port)


# ---------------------------------------------------------------------------
# results list / show
# ---------------------------------------------------------------------------


@cli.group()
def results() -> None:
    """Inspect experiment results."""


@results.command("list")
@click.option("--sort", "sort_by", default="ic_ir_oos", help="Metric to sort by.")
@click.option("--limit", type=int, default=20)
@click.option("--json", "as_json", is_flag=True)
def results_list(sort_by, limit, as_json):
    """List experiments, sorted by a metric."""
    rows = api.results()
    # Guard on ANY row having the metric (not just the first) so a non-empty
    # result set whose first row lacks it (e.g. a pending experiment) still
    # sorts the rest. Rows missing the metric sort LAST.
    if rows and any(sort_by in r for r in rows):
        rows = sorted(
            rows,
            # is-not-None first puts present values ahead of None under
            # reverse=True (False < True → present rank lower → reversed front);
            # value 0.0 keeps a stable secondary key for the None bucket.
            key=lambda r: (r.get(sort_by) is not None, r.get(sort_by) or 0.0),
            reverse=True,
        )
    rows = rows[:limit]
    _emit(rows, as_json)


@results.command("show")
@click.argument("experiment_id")
@click.option("--json", "as_json", is_flag=True)
def results_show(experiment_id, as_json):
    """Show detailed results for one experiment."""
    store = ResultStore(_results_dir())
    out = {
        "meta": store.get_meta(experiment_id),
        "metrics": store.get_metrics(experiment_id),
    }
    _emit(out, as_json)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    cli()


if __name__ == "__main__":
    main()
