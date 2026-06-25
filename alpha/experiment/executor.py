"""Executor abstraction — the parallelism seam for the alpha platform.

The ``Executor`` ABC defines a single method, ``map``, that fans out work
across a collection of items and returns results in the **same order** as
the input list.  A failed item never crashes the batch; its slot in the
returned list holds the ``Exception`` object instead.

Picklability requirement
------------------------
``LocalExecutor`` uses ``ProcessPoolExecutor`` (real OS processes).  Both
the callable ``fn`` *and* every element of ``items`` **must be picklable**:

* Use **module-level functions** (e.g. ``_run_one`` in ``queue.py``), never
  lambdas or closures that capture a live ``DataFeed``, database connection,
  or any non-picklable object.
* Use **JSON-serializable payload dicts** as items, not live objects.

The ``Executor`` itself does *not* enforce picklability; unpicklable arguments
will raise during ``map`` and the corresponding slots will contain the
resulting ``Exception``.
"""
from __future__ import annotations

import os
from abc import ABC, abstractmethod
from concurrent.futures import ProcessPoolExecutor
from typing import Callable


class Executor(ABC):
    """Abstract base for all executor implementations."""

    @abstractmethod
    def map(self, fn: Callable, items: list) -> list:
        """Run ``fn(item)`` for every item and return results in input order.

        If ``fn(item)`` raises, the corresponding slot in the returned list
        contains the ``Exception`` object — the call itself never raises due
        to a worker error.

        Parameters
        ----------
        fn:
            A picklable callable (module-level function).
        items:
            A list of picklable arguments to pass to ``fn`` one at a time.

        Returns
        -------
        list
            One entry per input item: the return value of ``fn(item)``, or
            the ``Exception`` raised by that call.
        """
        ...


class LocalExecutor(Executor):
    """Executor that fans out work across local OS processes.

    Uses :class:`concurrent.futures.ProcessPoolExecutor` so CPU-bound work
    scales past the GIL.

    Parameters
    ----------
    n_workers:
        Number of worker processes.  ``None`` (default) resolves to
        ``max(1, os.cpu_count() - 1)``.  Pass ``1`` to run in a single
        worker process (useful for debugging, though still spawns a child).
        A value ``< 1`` raises ``ValueError`` at construction.
    """

    def __init__(self, n_workers: int | None = None) -> None:
        if n_workers is not None:
            if n_workers < 1:
                raise ValueError(f"n_workers must be >= 1, got {n_workers}")
            self.n_workers = n_workers
        else:
            self.n_workers = max((os.cpu_count() or 2) - 1, 1)

    def map(self, fn: Callable, items: list) -> list:
        """Fan ``fn`` out over ``items`` using a ``ProcessPoolExecutor``.

        Results are returned in the same order as ``items``.  If ``fn(item)``
        raises, that slot holds the ``Exception`` object; other items are
        unaffected.

        Both ``fn`` and every element of ``items`` must be picklable — see
        the module docstring for details.
        """
        if not items:
            return []

        results: list = [None] * len(items)
        with ProcessPoolExecutor(max_workers=self.n_workers) as pool:
            # Submit all futures and track their original index so we can
            # write results back in input order regardless of completion order.
            futures = {pool.submit(fn, item): i for i, item in enumerate(items)}
            for fut, i in futures.items():
                try:
                    results[i] = fut.result()
                except Exception as exc:  # noqa: BLE001 — per-item capture
                    results[i] = exc

        return results
