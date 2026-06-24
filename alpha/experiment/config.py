from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator


class ExperimentBlock(BaseModel):
    name: str
    universe: list[str] | None = None
    universe_file: str | None = None
    start_date: date
    end_date: date
    benchmark: str = "SPY"
    oos_split_date: date | None = None
    seed: int = 42


class StrategyBlock(BaseModel):
    class_name: str = Field(alias="class")
    params: dict = Field(default_factory=dict)
    model_config = {"populate_by_name": True}


class WalkForwardBlock(BaseModel):
    train_bars: int
    test_bars: int
    step: int


class EvalBlock(BaseModel):
    ic_mode: str = "auto"
    horizons: list[int] = Field(default_factory=lambda: [1, 5, 10, 20])
    walk_forward: WalkForwardBlock | None = None

    @field_validator("ic_mode")
    @classmethod
    def _validate_ic_mode(cls, v: str) -> str:
        allowed = {"auto", "cross_sectional", "time_series"}
        if v not in allowed:
            raise ValueError(f"ic_mode must be one of {allowed!r}, got {v!r}")
        return v


class UniverseFilterBlock(BaseModel):
    min_adv_usd: float = 10_000_000


class PortfolioBlock(BaseModel):
    initial_capital: float = 1_000_000
    position_sizing: str = "signal_proportional"
    max_positions: int = 50
    rebalance_freq: str = "on_signal"

    @field_validator("position_sizing")
    @classmethod
    def _validate_position_sizing(cls, v: str) -> str:
        allowed = {"equal_weight", "signal_proportional"}
        if v not in allowed:
            raise ValueError(f"position_sizing must be one of {allowed!r}, got {v!r}")
        return v

    @field_validator("rebalance_freq")
    @classmethod
    def _validate_rebalance_freq(cls, v: str) -> str:
        allowed = {"on_signal", "daily"}
        if v not in allowed:
            raise ValueError(f"rebalance_freq must be one of {allowed!r}, got {v!r}")
        return v


class CostsBlock(BaseModel):
    commission_bps: float = 0.0
    slippage_bps: float = 0.0


class ExperimentConfig(BaseModel):
    experiment: ExperimentBlock
    strategy: StrategyBlock
    eval: EvalBlock = Field(default_factory=EvalBlock)
    universe_filter: UniverseFilterBlock = Field(default_factory=UniverseFilterBlock)
    portfolio: PortfolioBlock = Field(default_factory=PortfolioBlock)
    costs: CostsBlock = Field(default_factory=CostsBlock)

    @classmethod
    def from_yaml(cls, path: Path) -> "ExperimentConfig":
        raw = yaml.safe_load(Path(path).read_text())
        return cls.model_validate(raw)

    def resolved_universe(self, base_dir: Path = Path("universes")) -> list[str]:
        if self.experiment.universe is not None:
            return list(self.experiment.universe)
        if self.experiment.universe_file is not None:
            text = (Path(base_dir) / self.experiment.universe_file).read_text()
            return [
                line.strip()
                for line in text.splitlines()
                if line.strip() and not line.strip().startswith("#")
            ]
        raise ValueError(
            "ExperimentBlock requires either 'universe' (inline list) or "
            "'universe_file' (path relative to base_dir); neither was provided."
        )

    def config_hash(self) -> str:
        payload = json.dumps(self.model_dump(mode="json"), sort_keys=True)
        return hashlib.md5(payload.encode()).hexdigest()
