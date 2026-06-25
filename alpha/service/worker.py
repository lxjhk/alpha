"""Worker daemon: pool of N worker PROCESSES draining the JobQueue.

Public API:
    run_worker(results_dir, data_db_path, n_workers, poll_interval, drain)
    _drain_once(queue, runner)   — testable unit of one claim→run→complete cycle

drain=False  — daemon: poll forever, sleeping poll_interval when queue is empty,
               and calling requeue_stale() on each idle cycle to recover jobs
               whose worker hard-crashed (contract §4.6).
drain=True   — batch: claim+dispatch until queue empty, then exit (used by
               `alpha run --workers N` and integration tests).
"""
from __future__ import annotations

import logging
import multiprocessing as mp
import os
import threading
import time
from pathlib import Path

from alpha.experiment.runner import ExperimentRunner
from alpha.service.jobqueue import JobQueue

logger = logging.getLogger(__name__)

# Default age after which a job stuck in running/ is presumed crashed and
# requeued by the daemon. Matches JobQueue.requeue_stale's default.
_STALE_TIMEOUT_S = 1800.0

# Safety net for drain teardown: the longest we will block on a single worker's
# join before treating it as wedged and terminating it. Generous so it never
# fires during a legitimate in-flight backtest; it only prevents drain from
# hanging forever on a livelocked / unreapable child.
_DRAIN_JOIN_TIMEOUT_S = 1800.0


# ---------------------------------------------------------------------------
# In-process helper — claim one job, run it, mark complete.
# ---------------------------------------------------------------------------

def _heartbeat_thread(
    queue: JobQueue,
    experiment_id: str,
    stop_event: threading.Event,
    interval_s: float = 60.0,
) -> None:
    """Background thread: touch the running marker every *interval_s* seconds.

    Keeps the mtime fresh so requeue_stale() does not mistake a legitimately
    long-running backtest (scale target: large universe × multi-year 1-min)
    for a crashed worker.  Stops when stop_event is set.
    """
    while not stop_event.wait(interval_s):
        queue.heartbeat(experiment_id)


def _drain_once(
    queue: JobQueue,
    runner: ExperimentRunner,
    heartbeat_interval_s: float = 60.0,
) -> bool:
    """Claim one job, run it, complete it. Return True if a job was processed.

    Crash safety (contract §4.3): ExperimentRunner.run RE-RAISES on failure
    (after stamping meta status="failed"). We swallow that exception here so a
    single bad config does NOT kill the worker process / drain loop. The running
    marker is still removed (a deterministic failure must not be requeued
    forever); the failure is recorded in meta.json and logged.

    Heartbeat (contract §4.6): a daemon thread touches the running marker's mtime
    each heartbeat_interval_s while the job executes, so requeue_stale() only
    fires for genuinely dead workers (no heartbeat within timeout_s).
    """
    claimed = queue.claim()
    if claimed is None:
        return False
    eid, config = claimed
    stop_event = threading.Event()
    hb = threading.Thread(
        target=_heartbeat_thread,
        args=(queue, eid, stop_event, heartbeat_interval_s),
        daemon=True,
    )
    hb.start()
    try:
        runner.run(config, experiment_id=eid)
    except Exception:
        # The runner already stamped meta status="failed". Log and continue.
        logger.exception("experiment %s failed", eid)
    finally:
        stop_event.set()
        hb.join(timeout=2.0)
        # Remove the running marker either way — do NOT requeue a deterministic
        # failure; requeue_stale only recovers HARD crashes (no meta=failed).
        queue.complete(eid)
    return True


# ---------------------------------------------------------------------------
# Child-process body — runs in a spawned process.
# ---------------------------------------------------------------------------

def _worker_loop(
    results_dir: str,
    data_db_path: str,
    poll_interval: float,
    drain: bool,
    max_idle_cycles: int | None = None,
    stale_timeout_s: float = _STALE_TIMEOUT_S,
) -> None:
    """Body of one worker PROCESS.

    Builds its OWN read-only DataFeed via DataFeed.from_paths so it never
    shares a live object with the parent or siblings. Loops until the queue is
    empty (drain=True) or forever (drain=False).

    In daemon mode (drain=False) each idle cycle (claim returned None) calls
    queue.requeue_stale() so a hard-crashed sibling's job is recovered, then
    sleeps poll_interval before polling again.

    max_idle_cycles bounds the number of idle cycles in daemon mode (None =
    unbounded, the production default). It exists only so tests can exercise
    the daemon idle/requeue path without looping forever.
    """
    from alpha.data.feed import DataFeed

    rd = Path(results_dir)
    queue = JobQueue(rd)
    feed = DataFeed.from_paths(Path(data_db_path), read_only=True)
    runner = ExperimentRunner(feed, rd)

    idle_cycles = 0
    while True:
        did = _drain_once(queue, runner)
        if did:
            continue  # keep draining while jobs remain
        if drain:
            return  # queue empty → this process exits
        # Daemon idle branch: recover crashed jobs, then poll again.
        queue.requeue_stale(timeout_s=stale_timeout_s)
        idle_cycles += 1
        if max_idle_cycles is not None and idle_cycles >= max_idle_cycles:
            return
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

    drain=False — loop forever; each worker calls requeue_stale() on idle cycles
                  to recover crashed jobs (contract §4.6).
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
        if drain:
            # Drain: every worker should exit once the queue empties. Use a
            # bounded join with a per-process timeout and terminate any straggler
            # that wedged (e.g. a hung/SIGKILLed child) so drain can always
            # return instead of blocking forever.
            for p in procs:
                p.join(timeout=_DRAIN_JOIN_TIMEOUT_S)
            for p in procs:
                if p.is_alive():
                    logger.warning("worker %s did not exit on drain; terminating", p.pid)
                    p.terminate()
            for p in procs:
                p.join(timeout=2.0)
        else:
            # Daemon: run until interrupted.
            for p in procs:
                p.join()
    except KeyboardInterrupt:
        for p in procs:
            p.terminate()
        for p in procs:
            p.join(timeout=2.0)
