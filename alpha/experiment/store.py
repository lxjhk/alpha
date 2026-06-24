"""ResultStore — reader/indexer over per-experiment artifact directories.

Design: NO shared writable DB, NO write locks.
Reads use DuckDB-over-glob (read_json_auto, read_parquet) so the dashboard
can read while workers write to their own isolated result dirs.
"""
from __future__ import annotations

import json
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import pandas as pd

from alpha.experiment.config import ExperimentConfig


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class ResultStore:
    """Reader/indexer over results/<id>/ artifact dirs. No shared writable DB."""

    def __init__(self, results_dir: Path):
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)

    # ---- glob-query reads (no locks) ----------------------------------------

    def get_all(self) -> pd.DataFrame:
        """Return one row per experiment (meta + metrics left-joined). No locks.

        Uses DuckDB read_json_auto over glob patterns so the dashboard can call
        this while workers are writing to their own dirs.  The 'promoted' subdir
        is excluded by design (those are copies; they'd double-count).
        """
        # Collect only top-level experiment dirs (exclude promoted/)
        meta_paths = [
            p for p in self.results_dir.glob("*/meta.json")
            if "promoted" not in p.parts
        ]
        if not meta_paths:
            return pd.DataFrame()

        # Build explicit glob that DuckDB can use — avoids promoted/ matching
        # We use individual file list via read_json_auto with a list of paths.
        meta_files = [str(p) for p in sorted(meta_paths)]
        metrics_files = [
            str(p.parent / "metrics.json")
            for p in sorted(meta_paths)
            if (p.parent / "metrics.json").exists()
        ]

        con = duckdb.connect()
        try:
            if metrics_files:
                df = con.execute(
                    """
                    SELECT m.*, x.* EXCLUDE (id)
                    FROM read_json_auto($1, union_by_name=true) m
                    LEFT JOIN (
                        SELECT
                            regexp_extract(filename, '.*/([^/]+)/metrics\\.json$', 1) AS id,
                            * EXCLUDE (filename)
                        FROM read_json_auto($2, filename=true, union_by_name=true)
                    ) x
                    ON m.id = x.id
                    """,
                    [meta_files, metrics_files],
                ).df()
            else:
                df = con.execute(
                    "SELECT * FROM read_json_auto($1, union_by_name=true)",
                    [meta_files],
                ).df()
            # Drop any accidental duplicate columns
            df = df.loc[:, ~df.columns.duplicated()]
            return df
        finally:
            con.close()

    def get_meta(self, id: str) -> dict:
        return json.loads((self.results_dir / id / "meta.json").read_text())

    def get_metrics(self, id: str) -> dict:
        return json.loads((self.results_dir / id / "metrics.json").read_text())

    def get_equity(self, id: str) -> pd.Series:
        p = self.results_dir / id / "equity.parquet"
        if not p.exists():
            return pd.Series([], dtype=float, name="nav")
        df = pd.read_parquet(p)
        return pd.Series(df["nav"].values, index=pd.DatetimeIndex(df["ts"]), name="nav")

    def get_trades(self, id: str) -> pd.DataFrame:
        p = self.results_dir / id / "trades.parquet"
        if not p.exists():
            return pd.DataFrame()
        return pd.read_parquet(p)

    def get_ic_series(self, id: str) -> pd.Series:
        p = self.results_dir / id / "ic_series.parquet"
        if not p.exists():
            return pd.Series([], dtype=float, name="ic")
        df = pd.read_parquet(p)
        return pd.Series(df["ic"].values, index=pd.DatetimeIndex(df["ts"]), name="ic")

    def list_running(self) -> list[dict]:
        out = []
        for meta_path in sorted(self.results_dir.glob("*/meta.json")):
            # skip promoted subdir
            if "promoted" in meta_path.parts:
                continue
            meta = json.loads(meta_path.read_text())
            if meta.get("status") == "running":
                out.append(meta)
        return out

    # ---- verdicts -----------------------------------------------------------

    def get_verdict(self, id: str) -> dict | None:
        p = self.results_dir / id / "verdict.json"
        return json.loads(p.read_text()) if p.exists() else None

    def write_verdict(self, id: str, verdict: dict) -> None:
        (self.results_dir / id / "verdict.json").write_text(json.dumps(verdict, indent=2))

    # ---- promotion / library ------------------------------------------------

    def promote(self, id: str) -> None:
        src = self.results_dir / id
        dst = self.results_dir / "promoted" / id
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst)

    def library(self) -> list[dict]:
        promoted = self.results_dir / "promoted"
        if not promoted.exists():
            return []
        out = []
        for meta_path in sorted(promoted.glob("*/meta.json")):
            out.append(json.loads(meta_path.read_text()))
        return out

    # ---- creation (parent-side; runner sets status=running later) -----------

    def init_experiment(
        self,
        config: ExperimentConfig,
        experiment_id: str | None = None,
        sweep_id: str | None = None,
        search_id: str | None = None,
    ) -> str:
        """Create results/<id>/ with meta.json (status=pending) and config.json.

        Returns the experiment id (full 32-char uuid hex if not supplied).
        The runner will later update meta.json to running/completed/failed and
        write metrics.json + parquet artifacts into the same directory.

        Refuses to clobber an existing experiment: if `experiment_id` is
        caller-supplied and results/<id>/meta.json already exists, raises
        FileExistsError (protects in-progress state). Auto-generated ids are
        collision-free and always proceed.
        """
        eid = experiment_id or uuid.uuid4().hex
        d = self.results_dir / eid
        if experiment_id is not None and (d / "meta.json").exists():
            raise FileExistsError(
                f"experiment {eid!r} already exists at {d}; refusing to "
                "overwrite (would clobber in-progress state)"
            )
        d.mkdir(parents=True, exist_ok=True)
        meta = {
            "id": eid,
            "name": config.experiment.name,
            "status": "pending",
            "created_at": _now(),
            "started_at": None,
            "completed_at": None,
            "sweep_id": sweep_id,
            "search_id": search_id,
            "seed": config.experiment.seed,
            "code_version": "unknown",
            "data_hash": "",
            "n_trials": 1,
            "error": None,
        }
        (d / "meta.json").write_text(json.dumps(meta, indent=2))
        (d / "config.json").write_text(json.dumps(config.model_dump(mode="json"), indent=2))
        return eid
