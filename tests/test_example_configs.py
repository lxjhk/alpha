"""Verify that the example input files for the agent campaign round-trip
through their intended parse paths without error.

Tasks 1-4 of Plan C: Agent Campaign.
"""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

# ---------------------------------------------------------------------------
# Paths (relative to repo root, resolved from this file's location)
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).parent.parent
UNIVERSES_DIR = REPO_ROOT / "universes"
EXPERIMENTS_DIR = REPO_ROOT / "experiments"


# ---------------------------------------------------------------------------
# Task 1: universes/example.txt
# ---------------------------------------------------------------------------


def test_universe_example_loads():
    """universes/example.txt: loads via load_universe_file, ≥25 tickers."""
    from alpha.data.universe import load_universe_file

    path = UNIVERSES_DIR / "example.txt"
    assert path.exists(), f"Missing: {path}"
    tickers = load_universe_file(path)
    assert len(tickers) >= 25, f"Expected ≥25 tickers, got {len(tickers)}"


# ---------------------------------------------------------------------------
# Task 2: experiments/example_factor.yaml
# ---------------------------------------------------------------------------


def test_example_factor_yaml_loads():
    """example_factor.yaml: parses via ExperimentConfig.from_yaml with correct fields."""
    from alpha.experiment.config import ExperimentConfig

    path = EXPERIMENTS_DIR / "example_factor.yaml"
    assert path.exists(), f"Missing: {path}"
    cfg = ExperimentConfig.from_yaml(path)

    assert cfg.strategy.class_name == "FactorStrategy", cfg.strategy.class_name
    assert "expr" in cfg.strategy.params, "strategy.params must contain 'expr'"
    assert cfg.experiment.oos_split_date is not None, "oos_split_date must be set"
    assert cfg.eval.ic_mode == "auto", cfg.eval.ic_mode
    assert len(cfg.resolved_universe()) >= 25, (
        f"resolved_universe() returned {len(cfg.resolved_universe())} tickers"
    )


# ---------------------------------------------------------------------------
# Task 3: experiments/example_sweep.yaml
# ---------------------------------------------------------------------------


def test_example_sweep_yaml_loads():
    """example_sweep.yaml: base config parses + ParameterSweep generates 6 configs (3×2 grid)."""
    from alpha.experiment.config import ExperimentConfig
    from alpha.experiment.sweep import ParameterSweep

    path = EXPERIMENTS_DIR / "example_sweep.yaml"
    assert path.exists(), f"Missing: {path}"

    raw = yaml.safe_load(path.read_text())
    assert "base" in raw, "sweep YAML must have a 'base' key"
    assert "sweep" in raw, "sweep YAML must have a 'sweep' key"

    base = ExperimentConfig.model_validate(raw["base"])
    sweep = ParameterSweep(base, raw["sweep"], seed=base.experiment.seed)
    configs = sweep.generate_configs()

    assert len(configs) == 6, f"Expected 6 configs (3 exprs × 2 max_positions), got {len(configs)}"
    assert all(c.experiment.name for c in configs), "All generated configs must have a name"


# ---------------------------------------------------------------------------
# Task 4: experiments/example_search.yaml
# ---------------------------------------------------------------------------


def test_example_search_yaml_loads():
    """example_search.yaml: base parses + search.generate yields ≥1 config."""
    from alpha.experiment import search
    from alpha.experiment.config import ExperimentConfig

    path = EXPERIMENTS_DIR / "example_search.yaml"
    assert path.exists(), f"Missing: {path}"

    space = yaml.safe_load(path.read_text())
    assert "base" in space, "search YAML must have a 'base' key"
    assert "params" in space, "search YAML must have a 'params' key"

    # Base config must parse cleanly on its own.
    base = ExperimentConfig.model_validate(space["base"])
    assert base.experiment.name, "base experiment must have a name"

    # generate() must produce at least one config.
    configs = search.generate(space, seed=space.get("seed", 42))
    assert len(configs) >= 1, f"Expected ≥1 config from search.generate, got {len(configs)}"
