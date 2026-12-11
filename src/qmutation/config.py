"""Load and check the TOML settings of a run."""

import tomllib
from dataclasses import dataclass, fields
from pathlib import Path

from qmutation.benchmarks import list_benchmarks


@dataclass(frozen=True)
class Config:
    """Settings of one run. They are not repeated in each results row."""

    master_seed: int
    tol: float
    alpha: float
    power: float
    runs: int
    grid_lo: int
    grid_hi: int
    grid_per_decade: int
    circuits: tuple[str, ...]


def load_config(path: Path) -> Config:
    """Read a TOML file. Raise ValueError for a missing, unknown or bad key."""
    with open(path, "rb") as f:
        raw = tomllib.load(f)
    names = {f.name: f.type for f in fields(Config)}
    unknown = sorted(set(raw) - set(names))
    if unknown:
        raise ValueError(f"unknown config key: {', '.join(unknown)}")
    missing = sorted(set(names) - set(raw))
    if missing:
        raise ValueError(f"missing config key: {', '.join(missing)}")
    values = {name: _convert(name, raw[name], kind) for name, kind in names.items()}
    config = Config(**values)
    _check(config)
    return config


def _convert(name: str, value: object, kind: type) -> object:
    """Check the type of one value. An int is fine where a float is asked."""
    if kind == tuple[str, ...]:
        if isinstance(value, list) and all(isinstance(v, str) for v in value):
            return tuple(value)
    elif isinstance(value, bool):
        pass
    elif kind is float and isinstance(value, int | float):
        return float(value)
    elif isinstance(value, kind):
        return value
    raise ValueError(f"config key {name} has the wrong type")


def _check(c: Config) -> None:
    """Raise ValueError if a value is out of range."""
    if c.master_seed < 0:
        raise ValueError("master_seed must be at least 0")
    if c.tol <= 0:
        raise ValueError("tol must be above 0")
    if not 0 < c.alpha < 1:
        raise ValueError("alpha must lie between 0 and 1")
    if not 0 < c.power < 1:
        raise ValueError("power must lie between 0 and 1")
    if c.runs < 1:
        raise ValueError("runs must be at least 1")
    if c.grid_lo < 1 or c.grid_hi <= c.grid_lo:
        raise ValueError("grid needs 1 <= grid_lo < grid_hi")
    if c.grid_per_decade < 1:
        raise ValueError("grid_per_decade must be at least 1")
    if not c.circuits:
        raise ValueError("circuits must not be empty")
    unknown = sorted(set(c.circuits) - set(list_benchmarks()))
    if unknown:
        raise ValueError(f"unknown circuit: {', '.join(unknown)}")
