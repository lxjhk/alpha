"""Worker daemon: pool of N worker PROCESSES draining the JobQueue.

Public API:
    run_worker(results_dir, data_db_path, n_workers, poll_interval, drain)
    _drain_once(queue, runner)   — testable unit of one claim→run→complete cycle

drain=False  — daemon: poll forever, sleeping poll_interval when queue is empty.
drain=True   — batch: claim+dispatch until queue empty, then exit (used by
               `alpha run --workers N` and integration tests).
"""
from __future__ import annotations

import multiprocessing as mp
import os
import time
from pathlib import Path

from alpha.experiment.runner import ExperimentRunner
from alpha.service.jobqueue import JobQueue


# ---------------------------------------------------------------------------
# In-process helper — claim one job, run it, mark complete.
# ---------------------------------------------------------------------------

def _drain_once(queue: JobQueue, runner: ExperimentRunner) -> bool:
    """Claim one job, run it, complete it. Return True if a job was processed."""
    claimed = queue.claim()
    if claimed is None:
        return False
    eid, config = claimed
    try:
        runner.run(config, experiment_id=eid)
    finally:
        queue.complete(eid)
    return True


# ---------------------------------------------------------------------------
# Child-process body — runs in a spawned process.
# ---------------------------------------------------------------------------

def _worker_loop(results_dir: str, data_db_path: str, poll_interval: float, drain: bool) -> None:
    """Body of one worker PROCESS.

    Builds its OWN read-only DataFeed via DataFeed.from_paths so it never
    shares a live object with the parent or siblings. Loops until the queue is
    empty (drain=True) or forever (drain=False).
    """
    from alpha.data.feed import DataFeed

    rd = Path(results_dir)
    queue = JobQueue(rd)
    feed = DataFeed.from_paths(Path(data_db_path), read_only=True)
    runner = ExperimentRunner(feed, rd)

    while True:
        did = _drain_once(queue, runner)
        if not did:
            if drain:
                return  # queue empty → this process exits
            time.sleep(poll_interval)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def run_worker(
    results_dir: Path,
    data_db_path: Path,
    n_workers: int | None = None,
    poll_interval: float = 1.0,
    drain: bool = False,
) -> None:
    """Drain the JobQueue with a pool of N worker PROCESSES.

    Global concurrency = n_workers (default max(1, cpu_count()-1)).

    drain=False — loop forever; call requeue_stale() periodically to recover
                  crashed jobs.
    drain=True  — claim+dispatch until the queue is empty across all workers,
                  then return.  This is the mode used by `alpha run --workers N`
                  and the integration smoke test.
    """
    n = n_workers if n_workers is not None else max((os.cpu_count() or 2) - 1, 1)
    ctx = mp.get_context("spawn")
    procs = [
        ctx.Process(
            target=_worker_loop,
            args=(str(results_dir), str(data_db_path), poll_interval, drain),
            daemon=False,
        )
        for _ in range(n)
    ]
    for p in procs:
        p.start()
    try:
        for p in procs:
            p.join()
    except KeyboardInterrupt:
        for p in procs:
            p.terminate()
        for p in procs:
            p.join(timeout=2.0)
