import json
import math
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from qmutation import store
from qmutation.config import load_config

DEFAULT = Path(__file__).parents[2] / "configs" / "default.toml"


def make_rows() -> pd.DataFrame:
    """Three rows: a killed cell, a basis that cannot see the mutant, an equivalent one."""
    return pd.DataFrame({
        "run_id": ["r1"] * 3,
        "circuit": ["bell"] * 3,
        "n_qubits": pd.array([2, 2, 2], dtype="int64"),
        "mutant_id": ["bell/insert/after1-q0/S"] * 2 + ["bell/delete/g1"],
        "operator": ["insert", "insert", "delete"],
        "family": ["phase", "phase", "muskit"],
        "basis": ["X", "Z", "Z"],
        "label": ["z_blind", "z_blind", "equivalent"],
        "infidelity": [0.1 + 0.2, 0.5, 0.0],
        "delta": [2 / 3, 0.0, 0.0],
        "nu": pd.array([3, pd.NA, pd.NA], dtype="Int64"),
        "n_hat": [25.75, math.inf, math.nan],
        "regime": pd.array(["regular", None, None], dtype="str"),
        "n_star": [19.0, math.inf, math.nan],
        "censor": pd.array(["none", None, None], dtype="str"),
        "kill_rate_at_n_star": [0.955, math.nan, math.nan],
        "seed_entropy": pd.array(["1,2,3", None, None], dtype="str"),
        "counts_key": ["bell/insert/after1-q0/S|X", "bell/insert/after1-q0/S|Z",
                       "bell/delete/g1|Z"],
    })


def test_results_round_trip(tmp_path: Path) -> None:
    rows = make_rows()
    store.write_results(tmp_path / "r1", rows)
    pd.testing.assert_frame_equal(store.read_results(tmp_path / "r1"), rows)


def test_never_and_empty_in_csv(tmp_path: Path) -> None:
    store.write_results(tmp_path / "r1", make_rows())
    lines = (tmp_path / "r1" / "results.csv").read_text().splitlines()
    assert ",25.75," in lines[1] and ",19," in lines[1]
    assert ",never," in lines[2]
    assert ",none," in lines[1]
    assert ",,," in lines[3]


def test_missing_column(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="missing column: delta"):
        store.write_results(tmp_path / "r1", make_rows().drop(columns="delta"))
    assert not (tmp_path / "r1").exists()


def test_unexpected_column(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unexpected column: extra"):
        store.write_results(tmp_path / "r1", make_rows().assign(extra=1))


@pytest.mark.parametrize("name, value", [
    ("n_qubits", 2.5), ("delta", "high"), ("basis", 1), ("n_hat", "never"),
])
def test_bad_type(tmp_path: Path, name: str, value: object) -> None:
    rows = make_rows()
    rows[name] = value
    with pytest.raises(ValueError):
        store.write_results(tmp_path / "r1", rows)


def test_existing_run_folder(tmp_path: Path) -> None:
    (tmp_path / "r1").mkdir()
    with pytest.raises(FileExistsError):
        store.write_results(tmp_path / "r1", make_rows())


def test_read_results_missing_column(tmp_path: Path) -> None:
    store.write_results(tmp_path / "r1", make_rows())
    path = tmp_path / "r1" / "results.csv"
    pd.read_csv(path).drop(columns="label").to_csv(path, index=False)
    with pytest.raises(ValueError, match="missing column: label"):
        store.read_results(tmp_path / "r1")


def test_kill_rates_round_trip(tmp_path: Path) -> None:
    (tmp_path / "r1").mkdir()
    rows = pd.DataFrame({"circuit": ["bell", "bell"], "mutant_id": ["m", "m"],
                         "basis": ["Z", "Z"], "n": [10, 13], "kill_rate": [0.1, 0.96]})
    store.write_kill_rates(tmp_path / "r1", rows)
    pd.testing.assert_frame_equal(store.read_kill_rates(tmp_path / "r1"), rows)
    with pytest.raises(ValueError):
        store.write_kill_rates(tmp_path / "r1", rows.drop(columns="n"))


def test_kill_rates_are_gzipped_and_repeatable(tmp_path: Path) -> None:
    rows = pd.DataFrame({"circuit": ["bell"] * 2, "mutant_id": ["m"] * 2,
                         "basis": ["XY", "XY"], "n": [10, 13], "kill_rate": [0.5, 1.0]})
    for name in ("a", "b"):
        (tmp_path / name).mkdir()
        store.write_kill_rates(tmp_path / name, rows)
    first = (tmp_path / "a" / store.KILL_RATES_FILE).read_bytes()
    assert first[:2] == b"\x1f\x8b"  # the gzip magic number
    assert first == (tmp_path / "b" / store.KILL_RATES_FILE).read_bytes()
    assert not (tmp_path / "a" / "kill_rates.csv").exists()


def test_reads_the_plain_kill_rates_of_an_older_run(tmp_path: Path) -> None:
    rows = pd.DataFrame({"circuit": ["bell"], "mutant_id": ["m"], "basis": ["X"],
                         "n": [10], "kill_rate": [0.5]})
    rows.to_csv(tmp_path / "kill_rates.csv", index=False)
    assert store.kill_rates_path(tmp_path) == tmp_path / "kill_rates.csv"
    pd.testing.assert_frame_equal(store.read_kill_rates(tmp_path), rows)


def test_counts_round_trip(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    counts = {
        "bell/insert/after1-q0/S|X": rng.integers(0, 50, (4, 2, 5, 4)).astype(np.uint32),
        "bell/replace/g1/Z|Z": rng.integers(0, 50, (4, 2, 5, 4)).astype(np.uint32),
    }
    store.write_counts(tmp_path, "bell", counts)
    back = store.read_counts(tmp_path, "bell")
    assert back.keys() == counts.keys()
    for key in counts:
        np.testing.assert_array_equal(back[key], counts[key])
        assert back[key].dtype == np.uint32


def test_counts_must_be_uint32(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="uint32"):
        store.write_counts(tmp_path, "bell", {"k|Z": np.zeros((1, 2, 3, 4))})


def test_config_copy_and_manifest(tmp_path: Path) -> None:
    config = load_config(DEFAULT)
    start = datetime(2026, 12, 15, 9, 30, tzinfo=UTC)
    store.copy_config(tmp_path, DEFAULT)
    store.write_manifest(tmp_path, config, start, start)
    assert (tmp_path / "config.toml").read_text() == DEFAULT.read_text()
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert set(manifest["packages"]) == {"pennylane", "numpy", "scipy", "pandas",
                                         "matplotlib"}
    assert manifest["started"] == "2026-12-15T09:30:00+00:00"
    assert manifest["config"]["master_seed"] == 435
    assert {"python", "git_commit", "ended"} <= manifest.keys()
