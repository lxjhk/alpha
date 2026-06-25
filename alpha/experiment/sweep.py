"""ParameterSweep: expand a base ExperimentConfig + sweep spec into a list of ExperimentConfigs.

Supports two methods:
  - grid:   cartesian product of all param value lists → one config per combination.
  - random: draw n_samples combinations by independently sampling each param's value list,
            using a seeded random.Random(seed) for reproducibility (same seed+spec → same configs).
            No global random state is mutated.

NOTE: all generated configs must be submitted to ExperimentQueue as ONE batch (via a single
queue.submit(configs, sweep_id=self.sweep_id) call) so that n_trials = len(configs) is correct
for multiple-testing deflation (deflated_sharpe). Submitting configs piecemeal across separate
calls would under-count n_trials and inflate significance estimates.
"""
from __future__ import annotations

import copy
import itertools
import random
import uuid

from alpha.experiment.config import ExperimentConfig


def _set_path(data: dict, dotted: str, value) -> None:
    """Set a value in a nested dict using a dotted key path.

    For strategy.params.X the path descends into the 'params' dict (which is a plain dict,
    not a sub-model), so the same traversal logic handles it correctly.
    """
    keys = dotted.split(".")
    node = data
    for k in keys[:-1]:
        node = node.setdefault(k, {})
    node[keys[-1]] = value


class ParameterSweep:
    """Expand a base ExperimentConfig + sweep spec into many ExperimentConfigs.

    Parameters
    ----------
    base_config:
        The template config; never mutated.
    sweep_config:
        {
          "method": "grid" | "random",
          "n_samples": int,          # required for method="random"
          "params": {                # dotted paths → list of candidate values
              "strategy.params.lookback": [5, 10, 20],
              "portfolio.max_positions": [10, 50],
              ...
          }
        }
    seed:
        Used only for method="random". Passed to random.Random for reproducibility.
    """

    def __init__(self, base_config: ExperimentConfig, sweep_config: dict, seed: int = 42) -> None:
        self.base_config = base_config
        self.sweep_config = sweep_config
        self.seed = seed
        self.sweep_id: str = uuid.uuid4().hex[:12]
        self.n_trials: int = 0

    def generate_configs(self) -> list[ExperimentConfig]:
        """Generate and return the list of ExperimentConfigs for this sweep.

        Sets self.n_trials = len(result) after generation.
        """
        method = self.sweep_config.get("method", "grid")
        params: dict[str, list] = self.sweep_config["params"]

        keys = list(params.keys())

        if method == "grid":
            combos: list[dict] = [
                dict(zip(keys, vals))
                for vals in itertools.product(*[params[k] for k in keys])
            ]
        elif method == "random":
            n = self.sweep_config["n_samples"]
            rng = random.Random(self.seed)
            combos = [
                {k: rng.choice(params[k]) for k in keys}
                for _ in range(n)
            ]
        else:
            raise ValueError(f"unknown sweep method: {method!r}; expected 'grid' or 'random'")

        # Serialise the base config to a plain dict once; deep-copy per combo.
        base_dict = self.base_config.model_dump(mode="json", by_alias=True)
        base_name: str = self.base_config.experiment.name

        configs: list[ExperimentConfig] = []
        for idx, combo in enumerate(combos):
            d = copy.deepcopy(base_dict)

            # Build a short suffix from param values for a human-readable unique name.
            suffix_parts = [
                f"{k.split('.')[-1]}={v}" for k, v in combo.items()
            ]
            suffix = "__".join(suffix_parts)
            unique_name = f"{base_name}__{self.sweep_id[:6]}__{idx}__{suffix}"

            # Override params at their dotted paths.
            for dotted, value in combo.items():
                _set_path(d, dotted, value)

            # Stamp the unique experiment name.
            d["experiment"]["name"] = unique_name

            configs.append(ExperimentConfig.model_validate(d))

        self.n_trials = len(configs)
        return configs
