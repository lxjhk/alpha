"""ExperimentQueue — fan-out experiments across processes via Executor.

Picklability discipline
-----------------------
``_run_one`` is a **module-level** function so that ``ProcessPoolExecutor``
(via ``LocalExecutor``) can pickle it across the process boundary.  The
payload it receives is a plain JSON-serializable ``dict`` — no live
``DataFeed``, no database connection, no lambda, no closure.  The feed is
**rebuilt inside the worker** via ``DataFeed.from_paths(data_db_path)`` so
each child gets its own read-only connection.
"""
from __future__ import annotations

import logging
from pathlib import Path

from alpha.data.feed import DataFeed
from alpha.experiment.config import ExperimentConfig
from alpha.experiment.executor import Executor
from alpha.experiment.runner import ExperimentRunner
from alpha.experiment.store import ResultStore

logger = logging.getLogger(__name__)


def _run_one(payload: dict) -> str:
    """MODULE-LEVEL picklable worker entry point.

    Receives a JSON-serializable payload dict, re-validates the config,
    builds a fresh read-only feed, runs the experiment, and returns the id.

    payload shape::

        {
            "config_json": str,       # ExperimentConfig.model_dump_json()
            "id": str,                # pre-created experiment id
            "n_trials": int,          # total configs in this sweep
            "results_dir": str,       # str(store.results_dir)
            "data_db_path": str,      # str(self.data_db_path)
        }
    """
    config = ExperimentConfig.model_validate_json(payload["config_json"])
    feed = DataFeed.from_paths(Path(payload["data_db_path"]))
    runner = ExperimentRunner(feed, Path(payload["results_dir"]))
    return runner.run(
        config,
        experiment_id=payload["id"],
        n_trials=payload["n_trials"],
    )


class ExperimentQueue:
    """Fan out a batch of experiments across an Executor.

    Usage::

        q = ExperimentQueue(store=store, executor=LocalExecutor(4), data_db_path=db)
        ids = q.submit(configs, sweep_id="sweep_001")
        # ids are available immediately; dirs are pending
        q.wait()
        # all experiments have run (or failed) now

    Parameters
    ----------
    store:
        ``ResultStore`` used to create pending experiment dirs (parent side).
    executor:
        Any ``Executor`` — typically ``LocalExecutor`` (ProcessPoolExecutor)
        in production, or a serial in-process stub in tests.
    data_db_path:
        Path to the DuckDB data file.  Workers rebuild their own read-only
        ``DataFeed`` from this path so no live connection crosses the process
        boundary.
    """

    def __init__(self, store: ResultStore, executor: Executor, data_db_path: Path) -> None:
        self.store = store
        self.executor = executor
        self.data_db_path = Path(data_db_path)
        self._payloads: list[dict] = []

    def submit(
        self,
        configs: list[ExperimentConfig],
        sweep_id: str | None = None,
    ) -> list[str]:
        """Register configs for execution; create pending dirs; return ids immediately.

        Does NOT block.  Call :meth:`wait` to block until all experiments finish.

        Parameters
        ----------
        configs:
            Batch of experiment configs to run.
        sweep_id:
            Optional sweep identifier written into each experiment's meta.

        Returns
        -------
        list[str]
            Experiment ids in the same order as ``configs``.
        """
        n_trials = len(configs)
        ids: list[str] = []
        for cfg in configs:
            # Parent writes initial pending meta + config.json; workers only
            # flip running → completed/failed.
            eid = self.store.init_experiment(cfg, sweep_id=sweep_id)
            ids.append(eid)
            self._payloads.append(
                {
                    "config_json": cfg.model_dump_json(),
                    "id": eid,
                    "n_trials": n_trials,
                    "results_dir": str(self.store.results_dir),
                    "data_db_path": str(self.data_db_path),
                }
            )
        return ids

    def submit_files(self, paths: list[Path]) -> list[str]:
        """Load YAML experiment configs from ``paths`` and submit them.

        Parameters
        ----------
        paths:
            Paths to YAML experiment config files.

        Returns
        -------
        list[str]
            Experiment ids in the same order as ``paths``.
        """
        configs = [ExperimentConfig.from_yaml(Path(p)) for p in paths]
        return self.submit(configs)

    def wait(self) -> None:
        """Block until all submitted experiments finish (or fail).

        Uses ``self.executor.map(_run_one, payloads)``.  The executor captures
        per-item exceptions as ``Exception`` objects in the returned list so a
        single failure never aborts the batch.  Failed experiments have already
        had their meta.json stamped ``status="failed"`` by the runner's
        crash-safe handler.  This method logs which ids failed.
        """
        if not self._payloads:
            return

        payloads = self._payloads
        self._payloads = []

        results = self.executor.map(_run_one, payloads)

        for payload, result in zip(payloads, results):
            if isinstance(result, Exception):
                logger.error(
                    "Experiment %s failed: %s: %s",
                    payload["id"],
                    type(result).__name__,
                    result,
                )
