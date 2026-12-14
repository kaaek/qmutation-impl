from pathlib import Path

import pytest

from qmutation.config import load_config

DEFAULT = Path(__file__).parents[2] / "configs" / "default.toml"
GOOD = """
master_seed = 1
tol = 1e-9
alpha = 0.05
power = 0.95
runs = 10
grid_lo = 10
grid_hi = 100
grid_per_decade = 5
circuits = ["bell"]
"""


def write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "c.toml"
    path.write_text(text)
    return path


def test_default_config_loads() -> None:
    config = load_config(DEFAULT)
    assert config.runs == 200
    assert len(config.circuits) == 10


def test_values(tmp_path: Path) -> None:
    config = load_config(write(tmp_path, GOOD))
    assert config.circuits == ("bell",)
    assert config.grid_hi == 100


def test_int_accepted_as_float(tmp_path: Path) -> None:
    config = load_config(write(tmp_path, GOOD.replace("tol = 1e-9", "tol = 1")))
    assert config.tol == 1.0 and isinstance(config.tol, float)


def test_unknown_key(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unknown config key: extra"):
        load_config(write(tmp_path, GOOD + "extra = 1\n"))


def test_missing_key(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="missing config key: runs"):
        load_config(write(tmp_path, GOOD.replace("runs = 10\n", "")))


@pytest.mark.parametrize("old, new", [
    ("runs = 10", 'runs = "ten"'),
    ("runs = 10", "runs = true"),
    ("runs = 10", "runs = 0"),
    ("alpha = 0.05", "alpha = 1.5"),
    ("power = 0.95", "power = 0"),
    ("tol = 1e-9", "tol = 0"),
    ("master_seed = 1", "master_seed = -1"),
    ("grid_hi = 100", "grid_hi = 10"),
    ("grid_per_decade = 5", "grid_per_decade = 0"),
    ('circuits = ["bell"]', "circuits = []"),
    ('circuits = ["bell"]', 'circuits = ["nope"]'),
    ('circuits = ["bell"]', "circuits = [1]"),
])
def test_bad_value(tmp_path: Path, old: str, new: str) -> None:
    with pytest.raises(ValueError):
        load_config(write(tmp_path, GOOD.replace(old, new)))
