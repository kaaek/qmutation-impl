"""Integration tests: a small full run on Bell and GHZ-3."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from qmutation import __main__ as cli
from qmutation import store

CONFIG = """
master_seed = 7
tol = 1e-9
alpha = 0.05
power = 0.95
runs = 20
grid_lo = 10
grid_hi = 1000
grid_per_decade = 3
circuits = ["bell", "ghz3"]
"""


def run_in(tmp_path: Path, name: str, config: Path) -> pd.DataFrame:
    """Run the pipeline into tmp_path/name and return its results table."""
    cli.RUNS_DIR = tmp_path / name / "runs"
    cli.FIGURES_DIR = tmp_path / name / "figures"
    run_id = cli.run(config)
    return store.read_results(cli.RUNS_DIR / run_id)


@pytest.fixture
def config(tmp_path: Path) -> Path:
    path = tmp_path / "small.toml"
    path.write_text(CONFIG)
    return path


@pytest.fixture(autouse=True)
def restore_dirs():
    runs, figures = cli.RUNS_DIR, cli.FIGURES_DIR
    yield
    cli.RUNS_DIR, cli.FIGURES_DIR = runs, figures


def test_full_run_schema_and_rows(tmp_path: Path, config: Path) -> None:
    results = run_in(tmp_path, "a", config)
    assert list(results.columns) == store.SCHEMA
    assert set(results["circuit"]) == {"bell", "ghz3"}
    assert (results.groupby("mutant_id").size() == 3).all()
    assert (results.groupby("mutant_id")["basis"].apply(set) == {"Z", "X", "Y"}).all()
    assert (results["mutant_id"].str.split("/").str[0] == results["circuit"]).all()


def test_no_missing_n_hat_for_killable_basis(tmp_path: Path, config: Path) -> None:
    results = run_in(tmp_path, "a", config)
    live = results[results["label"] != "equivalent"]
    killable = live[live["delta"] > 1e-9]
    assert not killable.empty
    assert killable["n_hat"].notna().all() and np.isfinite(killable["n_hat"]).all()
    assert killable["n_star"].notna().all()
    assert killable["seed_entropy"].notna().all()
    blind = live[live["delta"] <= 1e-9]
    assert np.isinf(blind["n_hat"]).all() and np.isinf(blind["n_star"]).all()
    assert blind["censor"].isna().all()
    equivalent = results[results["label"] == "equivalent"]
    assert equivalent["n_hat"].isna().all() and equivalent["n_star"].isna().all()


def test_run_folder_is_complete(tmp_path: Path, config: Path) -> None:
    run_in(tmp_path, "a", config)
    (run_dir,) = (tmp_path / "a" / "runs").iterdir()
    for name in ("config.toml", "manifest.json", "results.csv", "kill_rates.csv"):
        assert (run_dir / name).is_file()
    for circuit in ("bell", "ghz3"):
        assert (run_dir / "counts" / f"{circuit}.npz").is_file()
    figures = tmp_path / "a" / "figures" / run_dir.name
    assert len(list((figures / "titled").glob("*.pdf"))) == 5
    assert len(list((figures / "untitled").glob("*.png"))) == 5


def test_rerun_gives_identical_results(tmp_path: Path, config: Path) -> None:
    first = run_in(tmp_path, "a", config)
    second = run_in(tmp_path, "b", config)
    pd.testing.assert_frame_equal(
        first.drop(columns="run_id"), second.drop(columns="run_id"), rtol=1e-12, atol=0
    )
