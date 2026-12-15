"""Read and write the run folder: results, kill rates, raw counts, manifest."""

import json
import platform
import shutil
import subprocess
from dataclasses import asdict
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from qmutation.config import Config

TEXT = ["run_id", "circuit", "mutant_id", "operator", "family", "basis", "label",
        "regime", "censor", "seed_entropy", "counts_key"]
INTS = ["n_qubits"]
FLOATS = ["infidelity", "delta", "kill_rate_at_n_star"]
# n_hat and n_star are floats in memory: inf is "never", NaN is empty.
SHOTS = ["n_hat", "n_star"]
SCHEMA = ["run_id", "circuit", "n_qubits", "mutant_id", "operator", "family", "basis",
          "label", "infidelity", "delta", "nu", "n_hat", "regime", "n_star", "censor",
          "kill_rate_at_n_star", "seed_entropy", "counts_key"]
KILL_RATE_SCHEMA = ["circuit", "mutant_id", "basis", "n", "kill_rate"]
# Kill rates of all 3^n settings are too large for one plain file, so we gzip them.
# A run made before the mixed settings has a plain kill_rates.csv; we still read it.
KILL_RATES_FILE = "kill_rates.csv.gz"
_OLD_KILL_RATES_FILE = "kill_rates.csv"
PACKAGES = ["pennylane", "numpy", "scipy", "pandas", "matplotlib"]


def write_results(run_dir: Path, rows: pd.DataFrame) -> None:
    """Check the schema, create the run folder and write results.csv.

    Raise ValueError on a bad table and FileExistsError if the folder exists.
    """
    _check_columns(rows, SCHEMA)
    for name in INTS + ["nu"]:
        _check_integers(rows, name)
    for name in FLOATS + SHOTS:
        _check_numbers(rows, name)
    for name in TEXT:
        _check_text(rows, name)
    run_dir.mkdir(parents=True)
    out = rows[SCHEMA].copy()
    for name in SHOTS:
        out[name] = out[name].map(_shots_to_text)
    out.to_csv(run_dir / "results.csv", index=False)


def read_results(run_dir: Path) -> pd.DataFrame:
    """Read results.csv back with the dtypes that write_results expects."""
    frame = _read(run_dir / "results.csv", SCHEMA)
    for name in SHOTS:
        frame[name] = frame[name].map(_shots_from_text).astype("float64")
    frame["nu"] = frame["nu"].astype("Int64")
    frame["n_qubits"] = frame["n_qubits"].astype("int64")
    return frame


def write_kill_rates(run_dir: Path, rows: pd.DataFrame) -> None:
    """Write kill_rates.csv.gz into an existing run folder.

    The gzip header holds no time stamp, so the same table gives the same bytes.
    """
    _check_columns(rows, KILL_RATE_SCHEMA)
    rows[KILL_RATE_SCHEMA].to_csv(
        run_dir / KILL_RATES_FILE, index=False, compression={"method": "gzip", "mtime": 0}
    )


def kill_rates_path(run_dir: Path) -> Path:
    """Return the kill-rate file of a run: kill_rates.csv.gz, or the older kill_rates.csv."""
    path = run_dir / KILL_RATES_FILE
    old = run_dir / _OLD_KILL_RATES_FILE
    return old if not path.exists() and old.exists() else path


def read_kill_rates(run_dir: Path) -> pd.DataFrame:
    """Read the kill rates of a run."""
    return _read(kill_rates_path(run_dir), KILL_RATE_SCHEMA)


def write_counts(run_dir: Path, circuit: str, counts: dict[str, np.ndarray]) -> None:
    """Write counts/<circuit>.npz. Each key is `<mutant_id>|<basis>`.

    The run keeps the counts of the Z, X and Y settings only. The counts of all
    3^n settings would fill several gigabytes; each cell's seed is in results.csv.
    """
    for key, array in counts.items():
        if array.dtype != np.uint32:
            raise ValueError(f"counts for {key} must be uint32")
    folder = run_dir / "counts"
    folder.mkdir(exist_ok=True)
    np.savez_compressed(folder / f"{circuit}.npz", **counts)


def read_counts(run_dir: Path, circuit: str) -> dict[str, np.ndarray]:
    """Read counts/<circuit>.npz into a dict."""
    with np.load(run_dir / "counts" / f"{circuit}.npz") as data:
        return {key: data[key] for key in data.files}


def copy_config(run_dir: Path, source: Path) -> None:
    """Copy the settings file we used into the run folder as config.toml."""
    shutil.copyfile(source, run_dir / "config.toml")


def write_manifest(run_dir: Path, config: Config, started: datetime,
                   ended: datetime) -> None:
    """Write manifest.json: versions, git commit, times and the settings."""
    manifest = {
        "python": platform.python_version(),
        "packages": {name: version(name) for name in PACKAGES},
        "git_commit": _git_commit(),
        "started": started.isoformat(),
        "ended": ended.isoformat(),
        "config": asdict(config),
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def _git_commit() -> str | None:
    """Return the current commit, or None outside a git repository."""
    try:
        done = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return done.stdout.strip()


def _read(path: Path, columns: list[str]) -> pd.DataFrame:
    """Read a CSV. Only an empty field is missing, so "none" stays text."""
    frame = pd.read_csv(path, keep_default_na=False, na_values=[""])
    _check_columns(frame, columns)
    return frame[columns]


def _check_columns(rows: pd.DataFrame, columns: list[str]) -> None:
    """Raise ValueError if a column is missing or unexpected."""
    missing = [c for c in columns if c not in rows.columns]
    if missing:
        raise ValueError(f"missing column: {', '.join(missing)}")
    extra = [c for c in rows.columns if c not in columns]
    if extra:
        raise ValueError(f"unexpected column: {', '.join(extra)}")


def _check_integers(rows: pd.DataFrame, name: str) -> None:
    """Raise ValueError unless the column holds whole numbers or gaps."""
    column = rows[name]
    if not pd.api.types.is_numeric_dtype(column) or pd.api.types.is_bool_dtype(column):
        raise ValueError(f"column {name} must be integer")
    values = column.dropna().astype("float64")
    if (values % 1 != 0).any():
        raise ValueError(f"column {name} must be integer")


def _check_numbers(rows: pd.DataFrame, name: str) -> None:
    """Raise ValueError unless the column is numeric."""
    column = rows[name]
    if not pd.api.types.is_numeric_dtype(column) or pd.api.types.is_bool_dtype(column):
        raise ValueError(f"column {name} must be numeric")


def _check_text(rows: pd.DataFrame, name: str) -> None:
    """Raise ValueError unless every non-empty entry is a string."""
    if not rows[name].dropna().map(lambda v: isinstance(v, str)).all():
        raise ValueError(f"column {name} must be text")


def _shots_to_text(value: float) -> str:
    """Write inf as "never", NaN as empty and whole shot counts without ".0"."""
    if pd.isna(value):
        return ""
    if np.isinf(value):
        return "never"
    return str(int(value)) if float(value).is_integer() else repr(float(value))


def _shots_from_text(value: object) -> float:
    """Undo _shots_to_text."""
    if pd.isna(value):
        return float("nan")
    return float("inf") if value == "never" else float(value)
