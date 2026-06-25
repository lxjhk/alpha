"""Correctness invariant: queue atomicity — every enqueued job is claimed by
EXACTLY ONE caller, with NO losses and NO double-claims.

This is the canonical, strongest version of the queue atomicity test (contract
§9, §7).  It lives in tests/correctness/ as a first-class invariant rather than
a service unit test.

Why this test has teeth
-----------------------
JobQueue.claim() uses ``os.rename(pending/<id>.json, running/<id>.json)``.
POSIX rename(2) is atomic: if two workers race for the same source path,
exactly one rename succeeds and the other receives ERRNO=ENOENT (the source
has already been moved).  This means the loser will skip that job and try the
next one — impossible for two callers to both "win" the same file.

A NON-atomic implementation such as::

    if pending_file.exists():          # check
        pending_file.rename(running/)  # act  ← race window here

would let two threads each see the file present (check), then the first rename
succeeds while the second may receive a FileNotFoundError or — worse — on
some filesystems silently move a different file that appeared at the same name.
In the classic check-then-act pattern on a non-atomic claim the same job id
could appear in *two* workers' collected results.  This test would then fail
on the ``assert len(all_claimed) == len(set(all_claimed))`` (duplicate
detection) or on the count assertion.

Test variants
-------------
1. ``test_concurrent_claims_never_double_claim`` — primary invariant:
   200 jobs, 16 threads, barrier-synchronized start, checks no duplicates
   and no losses.

2. ``test_concurrent_claims_stress`` — stress variant:
   50 jobs, 32 threads (>= typical CPU count), repeated 5 times, to maximise
   the probability of exposing any remaining race window in the OS/filesystem
   layer.  Each run reuses a fresh tmp_path sub-directory.
"""

from __future__ import annotations

import threading
from collections import Counter
from datetime import date
from pathlib import Path

import pytest

from alpha.experiment.config import ExperimentConfig
from alpha.service.jobqueue import JobQueue


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _cfg(name: str) -> ExperimentConfig:
    return ExperimentConfig.model_validate({
        "experiment": {
            "name": name,
            "universe": ["AAPL"],
            "start_date": date(2024, 1, 2),
            "end_date": date(2024, 1, 31),
        },
        "strategy": {"class": "MomentumStrategy"},
    })


def _run_concurrent_claim(results_dir: Path, n_jobs: int, n_workers: int) -> list[str]:
    """Enqueue *n_jobs*, spin up *n_workers* threads behind a Barrier, return
    the flat list of all (experiment_id,) strings that were claimed."""
    q = JobQueue(results_dir)
    job_ids = [f"job{i:03d}" for i in range(n_jobs)]
    for jid in job_ids:
        q.enqueue(jid, _cfg(jid))

    claimed_ids: list[str] = []
    lock = threading.Lock()
    barrier = threading.Barrier(n_workers)

    def worker() -> None:
        # All workers release at the same instant to maximise rename contention.
        barrier.wait()
        local = JobQueue(results_dir)
        while True:
            result = local.claim()
            if result is None:
                return
            eid, _cfg_obj = result
            with lock:
                claimed_ids.append(eid)

    threads = [threading.Thread(target=worker, daemon=True) for _ in range(n_workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    return claimed_ids


# ---------------------------------------------------------------------------
# Primary invariant test
# ---------------------------------------------------------------------------


def test_concurrent_claims_never_double_claim(tmp_results_dir: Path) -> None:
    """INVARIANT: every enqueued job is claimed by exactly one worker.

    N_JOBS=200, N_WORKERS=16 threads all held behind a Barrier so they
    contest the *same* pending files simultaneously.

    Asserts:
    - total claims == N_JOBS          (no losses)
    - no duplicate job_id             (no double-claim)
    - the set of claimed ids matches the set of enqueued ids exactly
    """
    N_JOBS = 200
    N_WORKERS = 16

    all_claimed = _run_concurrent_claim(tmp_results_dir, N_JOBS, N_WORKERS)

    enqueued_ids = {f"job{i:03d}" for i in range(N_JOBS)}
    counts = Counter(all_claimed)
    duplicates = [k for k, c in counts.items() if c > 1]

    assert len(all_claimed) == N_JOBS, (
        f"Loss detected: claimed {len(all_claimed)} of {N_JOBS} jobs. "
        f"Missing: {enqueued_ids - set(all_claimed)}"
    )
    assert not duplicates, (
        f"Double-claim detected (atomicity violated): {duplicates}"
    )
    assert set(all_claimed) == enqueued_ids, (
        f"Claimed set mismatch.  "
        f"Extra: {set(all_claimed) - enqueued_ids}  "
        f"Missing: {enqueued_ids - set(all_claimed)}"
    )


# ---------------------------------------------------------------------------
# Stress variant — more workers than typical CPU count, repeated runs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("run_idx", range(5))
def test_concurrent_claims_stress(
    tmp_path: Path, run_idx: int
) -> None:
    """Stress variant: 50 jobs × 32 workers, repeated 5 times independently.

    Using more workers than typical CPU count maximises context-switch
    interleavings.  Each repetition gets its own isolated directory so state
    does not bleed between runs.
    """
    N_JOBS = 50
    N_WORKERS = 32

    results_dir = tmp_path / f"run{run_idx}"
    results_dir.mkdir(parents=True, exist_ok=True)

    all_claimed = _run_concurrent_claim(results_dir, N_JOBS, N_WORKERS)

    enqueued_ids = {f"job{i:03d}" for i in range(N_JOBS)}
    counts = Counter(all_claimed)
    duplicates = [k for k, c in counts.items() if c > 1]

    assert len(all_claimed) == N_JOBS, (
        f"[run {run_idx}] Loss: claimed {len(all_claimed)} of {N_JOBS}. "
        f"Missing: {enqueued_ids - set(all_claimed)}"
    )
    assert not duplicates, (
        f"[run {run_idx}] Double-claim (atomicity violated): {duplicates}"
    )
    assert set(all_claimed) == enqueued_ids, (
        f"[run {run_idx}] Claimed set mismatch."
    )
