# Final Review Fixes — Plan B Alpha Research Platform

Applied 2026-06-24 on branch `build/platform`.

## Fix 1 (Important): `api.evaluate` `max_corr_to_library` was structurally dead

**Root cause:** `evaluate()` built `signal_map = {id: pd.Series}` and passed it to
`compute_signal_correlation(signal_map)`, which calls `panel.stack(...)`. A `pd.Series`
has no `.stack()` → `AttributeError` → fell through to `max_corr = 0.0` always.

**Fix (`alpha/api.py`):** Replaced the `compute_signal_correlation` call with direct
Spearman correlation on the ic_series: align target vs each library member on common
timestamps via `pd.concat(...).dropna()`, compute `.corr(method="spearman")`, take
`max(abs(rho))`. Kept 0.0 fallback for empty library / no overlap. Kept warning log on
exception.

**Test added (`tests/test_api.py`):**
- `test_evaluate_max_corr_to_library_non_zero_for_correlated_entry`: promotes a near-
  identical ic_series and an uncorrelated one; asserts `max_corr > 0.9`. Fails against
  old always-0.0 behavior.
- `test_evaluate_max_corr_to_library_zero_for_empty_library`: asserts 0.0 with no
  promoted library.

## Fix 2 (Important): `requeue_stale` could double-run a long experiment

**Root cause:** The running-marker mtime was set at claim time and never refreshed. A
backtest exceeding the stale timeout (1800s) would be requeued by a sibling worker's
daemon idle cycle while still executing → two processes write the same results dir.

**Fix (`alpha/service/jobqueue.py`, `alpha/service/worker.py`):**
- Added `JobQueue.heartbeat(eid)`: calls `os.utime(running/<id>.json, None)` to refresh
  mtime to now. Silently ignores `FileNotFoundError` (already completed).
- `_drain_once()` now spawns a daemon background thread (`_heartbeat_thread`) before
  calling `runner.run()`. The thread calls `queue.heartbeat(eid)` every 60s (default).
  Thread is stopped via `threading.Event` in the `finally` block. `requeue_stale`
  remains unchanged — it correctly skips freshly-heartbeated markers.

**Test added (`tests/service/test_worker.py`):**
- `test_heartbeated_running_marker_is_not_requeued`: ages a marker to look stale, calls
  `heartbeat()`, then `requeue_stale(timeout_s=1.0)` → asserts 0 requeues.
- `test_stale_running_marker_without_heartbeat_is_requeued`: confirms the stale path
  still works (paired sanity check).

## Fix 3 (Minor): `search.rank` hardcoded `n_obs=5000`

**Root cause:** `rank()` used `df["n_obs"]` with a fallback of `pd.Series(5000, ...)`.
The runner writes `ic_nobs_oos` / `ic_nobs_full`, never bare `n_obs` → the fallback
always fired → `deflated_sharpe` was always computed with n_obs=5000 regardless of
actual observation count.

**Fix (`alpha/experiment/search.py`):** Priority order: `ic_nobs_oos` → `ic_nobs_full`
→ `n_obs` (legacy) → 5000 (documented default). Updated docstring to reflect correct
column names.

**Tests added (`tests/experiment/test_search.py`):**
- `test_rank_uses_ic_nobs_oos_for_deflated_sharpe`: two rows with `ic_nobs_oos=[50,5000]`
  and same `sharpe_oos`; asserts `deflated_sharpe` differs (many_obs > few_obs).
- `test_rank_falls_back_to_ic_nobs_full_when_oos_absent`: verifies `ic_nobs_full=200`
  produces deflated_sharpe matching `ds_fn(1.5, n_trials=1, n_obs=200)`.

## Fix 4 (Minor): `api.results` silent no-op on absent filter columns

**Root cause:** `min_<col>` / `max_<col>` / equality filters silently returned the full
unfiltered set when the column wasn't present — making misconfigured evaluator filters
invisible.

**Fix (`alpha/api.py`):** Added `logger.warning(...)` for each absent-column case (both
`min_`/`max_` prefixed and bare equality). No crash; unfiltered result still returned.

**Test added (`tests/test_api.py`):**
- `test_results_filter_warns_on_absent_column`: passes `{"min_nonexistent_column": 99.0}`;
  asserts rows are returned AND `caplog` contains a warning mentioning the column name.

## Test results

```
311 passed, 0 warnings in 20.37s
```

All 36 tests in the three target files pass. Full suite green and pristine.
