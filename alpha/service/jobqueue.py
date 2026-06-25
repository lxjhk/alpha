"""Filesystem-backed job queue with atomic os.rename claim semantics.

Layout under results_dir:
    results/_queue/pending/<id>.json   – waiting to be claimed
    results/_queue/running/<id>.json   – currently being executed

The atomic claim relies on POSIX rename(2): exactly one concurrent caller wins
each job because the rename is atomic – if two workers race on the same pending
file, one succeeds and the other gets FileNotFoundError (source gone).  No lock
or coordinator is needed.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

from alpha.experiment.config import ExperimentConfig


class JobQueue:
    def __init__(self, results_dir: Path):
        self.results_dir = Path(results_dir)
        self.pending = self.results_dir / "_queue" / "pending"
        self.running = self.results_dir / "_queue" / "running"
        self.pending.mkdir(parents=True, exist_ok=True)
        self.running.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def enqueue(self, experiment_id: str, config: ExperimentConfig) -> None:
        """Write a job to the pending directory."""
        payload = {"id": experiment_id, "config": config.model_dump(mode="json")}
        (self.pending / f"{experiment_id}.json").write_text(
            json.dumps(payload, indent=2)
        )

    def claim(self) -> tuple[str, ExperimentConfig] | None:
        """Atomically claim the next pending job.

        Uses os.rename (POSIX atomic) to move pending/<id>.json to
        running/<id>.json.  If two workers race for the same file, exactly one
        rename succeeds; the loser gets FileNotFoundError and tries the next
        file.  Returns (experiment_id, config) or None when no jobs remain.
        """
        for p in sorted(self.pending.glob("*.json")):
            eid = p.stem
            dst = self.running / f"{eid}.json"
            try:
                os.rename(p, dst)
            except (FileNotFoundError, OSError):
                # Another worker claimed this file first – try the next one.
                continue
            payload = json.loads(dst.read_text())
            return eid, ExperimentConfig.model_validate(payload["config"])
        return None

    def complete(self, experiment_id: str) -> None:
        """Remove the running marker once a job is finished."""
        marker = self.running / f"{experiment_id}.json"
        try:
            marker.unlink()
        except FileNotFoundError:
            pass  # already removed; idempotent

    def heartbeat(self, experiment_id: str) -> None:
        """Touch a running marker's mtime so requeue_stale does not treat it as stale.

        Called periodically while a job is actively executing so that long-running
        backtests (scale target: large universe × multi-year 1-min) are not
        incorrectly requeued by a sibling worker's daemon idle cycle.
        """
        marker = self.running / f"{experiment_id}.json"
        try:
            os.utime(marker, None)  # set mtime to now
        except FileNotFoundError:
            pass  # job already completed/removed; silently ignore

    def requeue_stale(self, timeout_s: float = 1800) -> int:
        """Move stale running jobs back to pending for retry.

        A running job is considered stale if its mtime is older than
        timeout_s seconds (i.e. the worker that claimed it has crashed).
        Returns the number of jobs requeued.
        """
        now = time.time()
        n = 0
        for p in sorted(self.running.glob("*.json")):
            try:
                mtime = p.stat().st_mtime
            except FileNotFoundError:
                continue  # already gone
            if now - mtime > timeout_s:
                eid = p.stem
                try:
                    os.rename(p, self.pending / f"{eid}.json")
                    n += 1
                except (FileNotFoundError, OSError):
                    pass  # lost a race; that's fine
        return n
