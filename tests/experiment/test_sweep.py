from datetime import date

import pytest

from alpha.experiment.config import ExperimentConfig
from alpha.experiment.sweep import ParameterSweep


def _base() -> ExperimentConfig:
    return ExperimentConfig.model_validate({
        "experiment": {"name": "base", "universe": ["AAPL"],
                       "start_date": date(2024, 1, 2), "end_date": date(2024, 1, 31)},
        "strategy": {"class": "FactorStrategy", "params": {"expr": "returns(close,5)"}},
        "portfolio": {"max_positions": 50},
    })


def test_grid_sweep_cartesian_product():
    sweep = ParameterSweep(
        _base(),
        {"method": "grid",
         "params": {"strategy.params.expr": ["returns(close,5)", "returns(close,10)"],
                    "portfolio.max_positions": [10, 50]}},
    )
    cfgs = sweep.generate_configs()
    assert len(cfgs) == 4  # 2 x 2
    exprs = {c.strategy.params["expr"] for c in cfgs}
    assert exprs == {"returns(close,5)", "returns(close,10)"}
    mp = {c.portfolio.max_positions for c in cfgs}
    assert mp == {10, 50}
    assert sweep.sweep_id  # shared id stamped
    assert sweep.n_trials == 4


def test_random_sweep_is_seeded_and_reproducible():
    import random

    spec = {"method": "random", "n_samples": 3,
            "params": {"portfolio.max_positions": [5, 10, 20, 50, 100]}}
    a = ParameterSweep(_base(), spec, seed=99).generate_configs()
    # Pollute/advance the GLOBAL random state between the two same-seed sweeps.
    # A global-RNG implementation would draw `b` from this polluted state and
    # diverge from `a`; the local-RNG impl is immune.
    random.seed(1)
    [random.random() for _ in range(50)]
    b = ParameterSweep(_base(), spec, seed=99).generate_configs()
    assert [c.portfolio.max_positions for c in a] == [c.portfolio.max_positions for c in b]
    assert len(a) == 3


def test_random_sweep_does_not_mutate_global_random_state():
    import random

    spec = {"method": "random", "n_samples": 4,
            "params": {"portfolio.max_positions": [5, 10, 20, 50, 100]}}
    st = random.getstate()
    ParameterSweep(_base(), spec, seed=7).generate_configs()
    assert random.getstate() == st  # no global pollution


def test_random_sweep_different_seed_differs():
    spec = {"method": "random", "n_samples": 5,
            "params": {"portfolio.max_positions": [5, 10, 20, 50, 100, 200, 300]}}
    a = ParameterSweep(_base(), spec, seed=1).generate_configs()
    b = ParameterSweep(_base(), spec, seed=2).generate_configs()
    assert [c.portfolio.max_positions for c in a] != [c.portfolio.max_positions for c in b]


# Additional tests per task requirements


def test_grid_larger_product():
    """3 params with 4×3 values → 12 configs."""
    sweep = ParameterSweep(
        _base(),
        {"method": "grid",
         "params": {
             "portfolio.max_positions": [5, 10, 20, 50],
             "costs.commission_bps": [0.0, 0.5, 1.0],
         }},
    )
    cfgs = sweep.generate_configs()
    assert len(cfgs) == 12  # 4 × 3
    assert sweep.n_trials == 12


def test_all_combinations_distinct_names():
    """Every generated config must have a unique experiment name."""
    sweep = ParameterSweep(
        _base(),
        {"method": "grid",
         "params": {"portfolio.max_positions": [10, 20, 30]}},
    )
    cfgs = sweep.generate_configs()
    names = [c.experiment.name for c in cfgs]
    assert len(names) == len(set(names)), "config names must be unique"


def test_overridden_param_actually_set_nested():
    """The swept params must be visible at the correct nested path."""
    sweep = ParameterSweep(
        _base(),
        {"method": "grid",
         "params": {"strategy.params.expr": ["returns(close,99)"]}},
    )
    cfgs = sweep.generate_configs()
    assert len(cfgs) == 1
    assert cfgs[0].strategy.params["expr"] == "returns(close,99)"


def test_each_config_is_valid_experiment_config():
    """Each generated config must be a proper ExperimentConfig (Pydantic-validated)."""
    sweep = ParameterSweep(
        _base(),
        {"method": "random", "n_samples": 5,
         "params": {"portfolio.max_positions": [5, 10, 20, 50, 100]}},
        seed=42,
    )
    cfgs = sweep.generate_configs()
    for cfg in cfgs:
        assert isinstance(cfg, ExperimentConfig)


def test_n_trials_equals_len_generated():
    """n_trials attribute must equal len(generate_configs())."""
    sweep = ParameterSweep(
        _base(),
        {"method": "random", "n_samples": 7,
         "params": {"portfolio.max_positions": [5, 10, 20]}},
        seed=0,
    )
    cfgs = sweep.generate_configs()
    assert sweep.n_trials == len(cfgs) == 7


def test_base_config_not_mutated():
    """The base config must not be modified by generate_configs()."""
    base = _base()
    original_name = base.experiment.name
    original_max_positions = base.portfolio.max_positions

    sweep = ParameterSweep(
        base,
        {"method": "grid",
         "params": {"portfolio.max_positions": [1, 2, 3]}},
    )
    sweep.generate_configs()

    assert base.experiment.name == original_name
    assert base.portfolio.max_positions == original_max_positions


def test_sweep_id_is_shared_across_all_configs_call():
    """sweep_id is stamped on the ParameterSweep object (same object → same id on repeat call)."""
    sweep = ParameterSweep(
        _base(),
        {"method": "grid", "params": {"portfolio.max_positions": [10, 20]}},
    )
    sweep_id_before = sweep.sweep_id
    sweep.generate_configs()
    assert sweep.sweep_id == sweep_id_before  # sweep_id is stable across calls


def test_invalid_method_raises():
    sweep = ParameterSweep(
        _base(),
        {"method": "bayesian", "params": {"portfolio.max_positions": [10]}},
    )
    with pytest.raises(ValueError, match="unknown sweep method"):
        sweep.generate_configs()
