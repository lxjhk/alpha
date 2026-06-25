"""Tests for alpha.service.jobqueue.JobQueue.

Covers:
- enqueue writes to pending/
- claim moves pending -> running (round-trips config)
- claim on empty queue returns None
- complete removes running marker
- requeue_stale moves aged running jobs back to pending
- CONCURRENCY: N threads all racing to claim M jobs → every job claimed
  exactly once (no duplicates, no losses) — the atomic os.rename guarantee.
"""

from __future__ import annotations

import json
import os
import threading
import time
from datetime import date
from pathlib import Path

import pytest

from alpha.experiment.config import ExperimentConfig
from alpha.service.jobqueue import JobQueue


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _cfg(name: str = "j") -> ExperimentConfig:
    return ExperimentConfig.model_validate({
        "experiment": {
            "name": name,
            "universe": ["AAPL"],
            "start_date": date(2024, 1, 2),
            "end_date": date(2024, 1, 31),
        },
        "strategy": {"class": "MomentumStrategy"},
    })


# ---------------------------------------------------------------------------
# Basic functional tests
# ---------------------------------------------------------------------------

def test_enqueue_writes_pending(tmp_results_dir: Path):
    q = JobQueue(tmp_results_dir)
    q.enqueue("e1", _cfg())
    assert (tmp_results_dir / "_queue" / "pending" / "e1.json").exists()


def test_claim_moves_pending_to_running(tmp_results_dir: Path):
    q = JobQueue(tmp_results_dir)
    q.enqueue("e1", _cfg())
    claimed = q.claim()
    assert claimed is not None
    eid, cfg = claimed
    assert eid == "e1"
    assert isinstance(cfg, ExperimentConfig)
    assert (tmp_results_dir / "_queue" / "running" / "e1.json").exists()
    assert not (tmp_results_dir / "_queue" / "pending" / "e1.json").exists()


def test_claim_returns_none_when_empty(tmp_results_dir: Path):
    assert JobQueue(tmp_results_dir).claim() is None


def test_complete_removes_running_marker(tmp_results_dir: Path):
    q = JobQueue(tmp_results_dir)
    q.enqueue("e1", _cfg())
    q.claim()
    q.complete("e1")
    assert not (tmp_results_dir / "_queue" / "running" / "e1.json").exists()


def test_requeue_stale_returns_old_running_to_pending(tmp_results_dir: Path):
    q = JobQueue(tmp_results_dir)
    q.enqueue("e1", _cfg())
    q.claim()
    running = tmp_results_dir / "_queue" / "running" / "e1.json"
    old = time.time() - 10_000
    os.utime(running, (old, old))
    n = q.requeue_stale(timeout_s=1800)
    assert n == 1
    assert (tmp_results_dir / "_queue" / "pending" / "e1.json").exists()
    assert not running.exists()


def test_enqueue_claim_roundtrips_config(tmp_results_dir: Path):
    """The deserialized config must match the original field-for-field."""
    original = _cfg("roundtrip")
    q = JobQueue(tmp_results_dir)
    q.enqueue("rt1", original)
    _, recovered = q.claim()
    assert recovered.experiment.name == original.experiment.name
    assert recovered.experiment.universe == original.experiment.universe
    assert recovered.experiment.start_date == original.experiment.start_date
    assert recovered.experiment.end_date == original.experiment.end_date
    assert recovered.strategy.class_name == original.strategy.class_name


def test_complete_is_idempotent(tmp_results_dir: Path):
    """complete() on an already-completed job must not raise."""
    q = JobQueue(tmp_results_dir)
    q.enqueue("e1", _cfg())
    q.claim()
    q.complete("e1")
    q.complete("e1")  # second call: file already gone


def test_requeue_stale_fresh_job_not_requeued(tmp_results_dir: Path):
    """A recently-claimed (fresh) running job must NOT be requeued."""
    q = JobQueue(tmp_results_dir)
    q.enqueue("fresh", _cfg())
    q.claim()
    n = q.requeue_stale(timeout_s=1800)
    assert n == 0
    assert (tmp_results_dir / "_queue" / "running" / "fresh.json").exists()


def test_requeue_stale_count_multiple(tmp_results_dir: Path):
    """requeue_stale should count correctly when multiple jobs are stale."""
    q = JobQueue(tmp_results_dir)
    for i in range(3):
        q.enqueue(f"e{i}", _cfg(f"j{i}"))
        q.claim()
    # Age all three running files
    for i in range(3):
        running = tmp_results_dir / "_queue" / "running" / f"e{i}.json"
        old = time.time() - 10_000
        os.utime(running, (old, old))
    assert q.requeue_stale(timeout_s=1800) == 3


# ---------------------------------------------------------------------------
# Concurrency test — the whole point of the atomic rename
# ---------------------------------------------------------------------------

def test_concurrent_claim_no_duplicates_no_losses(tmp_results_dir: Path):
    """Exactly-once claim guarantee under concurrent workers.

    N_WORKERS threads all hammer claim() against N_JOBS pending jobs.
    After all threads finish:
      - Every job_id appears in claimed results exactly once.
      - No job_id is missing (all N_JOBS are accounted for).
      - No job_id appears more than once (the rename was truly atomic).
    """
    N_JOBS = 40
    N_WORKERS = 8

    q = JobQueue(tmp_results_dir)

    # Enqueue all jobs first (single-threaded, deterministic order).
    job_ids = [f"job-{i:04d}" for i in range(N_JOBS)]
    for jid in job_ids:
        q.enqueue(jid, _cfg(jid))

    claimed_results: list[str] = []
    lock = threading.Lock()
    barrier = threading.Barrier(N_WORKERS)

    def worker():
        # All workers start claiming at the same time to maximise contention.
        barrier.wait()
        while True:
            result = q.claim()
            if result is None:
                break
            eid, _ = result
            with lock:
                claimed_results.append(eid)

    threads = [threading.Thread(target=worker) for _ in range(N_WORKERS)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    # Every job must appear exactly once.
    assert sorted(claimed_results) == sorted(job_ids), (
        f"Claimed {len(claimed_results)} jobs, expected {N_JOBS}. "
        f"Duplicates: {[x for x in claimed_results if claimed_results.count(x) > 1]}"
    )
    assert len(claimed_results) == N_JOBS, (
        f"Expected {N_JOBS} claims, got {len(claimed_results)}"
    )
    # No running files should be left unclaimed (all were claimed by threads).
    running_left = list((tmp_results_dir / "_queue" / "running").glob("*.json"))
    assert len(running_left) == N_JOBS, (
        f"Expected {N_JOBS} running markers, found {len(running_left)}"
    )
