"""Integration tests: a small full run on Bell and GHZ-3."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from qmutation import __main__ as cli
from qmutation import store
from qmutation.circuits import all_settings, is_mixed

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
    run_id = cli.run(config)
    return store.read_results(cli.RUNS_DIR / run_id)


@pytest.fixture
def config(tmp_path: Path) -> Path:
    path = tmp_path / "small.toml"
    path.write_text(CONFIG)
    return path


@pytest.fixture(autouse=True)
def restore_dirs():
    runs = cli.RUNS_DIR
    yield
    cli.RUNS_DIR = runs


def test_full_run_schema_and_rows(tmp_path: Path, config: Path) -> None:
    results = run_in(tmp_path, "a", config)
    assert list(results.columns) == store.SCHEMA
    assert set(results["circuit"]) == {"bell", "ghz3"}
    # Every mutant has one row for each of the 3^n settings of its circuit.
    for circuit, n_qubits in (("bell", 2), ("ghz3", 3)):
        part = results[results["circuit"] == circuit]
        assert (part.groupby("mutant_id").size() == 3**n_qubits).all()
        assert (part.groupby("mutant_id")["basis"].apply(tuple)
                == all_settings(n_qubits)).all()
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
    for name in ("config.toml", "manifest.json", "results.csv", store.KILL_RATES_FILE):
        assert (run_dir / name).is_file()
    for circuit in ("bell", "ghz3"):
        assert (run_dir / "counts" / f"{circuit}.npz").is_file()
        # Raw counts are kept for the Z, X and Y settings only.
        keys = store.read_counts(run_dir, circuit)
        assert keys and not any(is_mixed(k.split("|")[1]) for k in keys)
    figures = run_dir / "figures"
    assert len(list((figures / "titled").glob("*.pdf"))) == 6
    assert len(list((figures / "untitled").glob("*.png"))) == 6
    assert (figures / "tables" / "f4_mutant_classes.csv").is_file()
    assets = run_dir / "report_assets"
    assert len(list((assets / "figures").glob("*.pdf"))) == 6
    assert len(list((assets / "slides").glob("*.png"))) == 6
    assert (assets / "tables" / "table_v_budget.tex").is_file()
    assert (assets / "numbers.csv").is_file()
    assert not (tmp_path / "a" / "figures").exists()


def test_mixed_settings_are_sampled_and_kill_rates_cover_them(tmp_path: Path,
                                                              config: Path) -> None:
    results = run_in(tmp_path, "a", config)
    (run_dir,) = (tmp_path / "a" / "runs").iterdir()
    mixed = results[results["basis"].map(is_mixed)]
    sampled = mixed[np.isfinite(mixed["n_hat"])]
    assert not sampled.empty and sampled["n_star"].notna().all()
    rates = store.read_kill_rates(run_dir)
    cells = set(zip(rates["mutant_id"], rates["basis"]))
    assert set(zip(sampled["mutant_id"], sampled["basis"])) <= cells
    # The same-letter settings keep their one-letter keys and seeds.
    same = results[~results["basis"].map(is_mixed) & results["seed_entropy"].notna()]
    assert set(same["basis"]) == {"Z", "X", "Y"}


def test_rerun_gives_identical_results(tmp_path: Path, config: Path) -> None:
    first = run_in(tmp_path, "a", config)
    second = run_in(tmp_path, "b", config)
    pd.testing.assert_frame_equal(
        first.drop(columns="run_id"), second.drop(columns="run_id"), rtol=1e-12, atol=0
    )
