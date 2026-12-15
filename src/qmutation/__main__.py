"""Command line entry: `python -m qmutation run|analyse`."""

import argparse
import importlib
import math
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from qmutation import store
from qmutation.benchmarks import get_benchmark
from qmutation.circuits import Setting, is_mixed
from qmutation.config import Config, load_config

if TYPE_CHECKING:
    from qmutation.classifier import Classification
    from qmutation.mutants import Mutant
    from qmutation.sampler import SampleResult


def find_project_root(start: Path) -> Path:
    """Return the nearest folder above start holding pyproject.toml, else the cwd."""
    for folder in start.resolve().parents:
        if (folder / "pyproject.toml").is_file():
            return folder
    return Path.cwd()


PROJECT_ROOT = find_project_root(Path(__file__))
RUNS_DIR = PROJECT_ROOT / "data" / "runs"
RUN_STAGES = ["mutants", "classifier", "predictor", "sampler", "seeding", "analysis",
              "figures", "report"]
ANALYSE_STAGES = ["analysis", "figures", "report"]


class StageMissing(RuntimeError):
    """A pipeline stage has not been built yet."""


def load_stages(names: Sequence[str]) -> dict[str, ModuleType]:
    """Import each stage lazily. Raise StageMissing naming the absent ones."""
    modules: dict[str, ModuleType] = {}
    missing: list[str] = []
    for name in names:
        full = f"qmutation.{name}"
        try:
            modules[name] = importlib.import_module(full)
        except ImportError as error:
            if error.name != full:
                raise
            missing.append(full)
    if missing:
        raise StageMissing(f"not available yet: {', '.join(missing)}")
    return modules


def build_parser() -> argparse.ArgumentParser:
    """Build the parser for the run and analyse commands."""
    parser = argparse.ArgumentParser(prog="python -m qmutation")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="run the study from a config file")
    run.add_argument("--config", type=Path, required=True, help="path to a TOML config")
    analyse = commands.add_parser("analyse", help="redo tables and figures of a run")
    analyse.add_argument("--run", required=True, help="run id, for example 20261215T0930Z")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run one command. Return the exit code."""
    args = build_parser().parse_args(argv)
    try:
        if args.command == "run":
            run(args.config)
        else:
            analyse(args.run)
    except (StageMissing, ValueError, FileExistsError, FileNotFoundError) as error:
        print(f"error: {error}")
        return 1
    return 0


def run(config_path: Path) -> str:
    """Run every circuit in the config, store the results and analyse them."""
    config = load_config(config_path)
    stages = load_stages(RUN_STAGES)
    started = datetime.now(UTC)
    run_id = started.strftime("%Y%m%dT%H%MZ")
    run_dir = RUNS_DIR / run_id
    if run_dir.exists():
        raise FileExistsError(f"run folder already exists: {run_dir}")
    rows: list[dict] = []
    kill_rates: dict[str, list] = {name: [] for name in store.KILL_RATE_SCHEMA}
    counts: dict[str, dict[str, np.ndarray]] = {}
    for name in config.circuits:
        counts[name] = _run_circuit(name, run_id, config, stages, rows, kill_rates)
    store.write_results(run_dir, pd.DataFrame(rows).astype({"nu": "Int64"}))
    store.write_kill_rates(run_dir, pd.DataFrame(kill_rates))
    for name, circuit_counts in counts.items():
        store.write_counts(run_dir, name, circuit_counts)
    store.copy_config(run_dir, config_path)
    store.write_manifest(run_dir, config, started, datetime.now(UTC))
    analyse(run_id, stages)
    return run_id


def analyse(run_id: str, stages: dict[str, ModuleType] | None = None) -> None:
    """Print the mutant-count table and save the figures and report assets of a run."""
    stages = stages or load_stages(ANALYSE_STAGES)
    results = store.read_results(RUNS_DIR / run_id)
    print(stages["analysis"].mutant_count_table(results).to_string())
    stages["figures"].save_all(run_id, runs_dir=RUNS_DIR)
    stages["report"].save_report_assets(run_id, runs_dir=RUNS_DIR)


def _run_circuit(name: str, run_id: str, config: Config, stages: dict[str, ModuleType],
                 rows: list[dict], kill_rates: dict[str, list]) -> dict[str, np.ndarray]:
    """Classify, predict and sample every mutant of one circuit in every setting.

    The classifier gives one delta per setting: Z, X and Y, then the mixed settings.
    We keep the raw counts of the Z, X and Y settings only (see store.write_counts).
    """
    original = get_benchmark(name)
    mutants = stages["mutants"].generate_mutants(original)
    classifier = stages["classifier"]
    results = [classifier.classify(original, m.circuit, config.tol) for m in mutants]
    classifier.self_check(results, config.tol)
    grid = stages["sampler"].make_grid(config.grid_lo, config.grid_hi,
                                       config.grid_per_decade)
    counts: dict[str, np.ndarray] = {}
    for mutant, result in zip(mutants, results):
        for setting in result.delta:
            row = _row(run_id, original.n_qubits, mutant, result, setting)
            equivalent = result.label.value == "equivalent"
            if not equivalent:
                sampled = _predict_and_sample(row, result, setting, grid, config, stages)
                if sampled is not None:
                    if not is_mixed(setting):
                        counts[row["counts_key"]] = sampled.counts
                    size = len(sampled.grid)
                    kill_rates["circuit"] += [name] * size
                    kill_rates["mutant_id"] += [mutant.mutant_id] * size
                    kill_rates["basis"] += [setting] * size
                    kill_rates["n"] += [int(n) for n in sampled.grid]
                    kill_rates["kill_rate"] += [float(r) for r in sampled.kill_rate]
            rows.append(row)
    print(f"{name}: {len(mutants)} mutants in {len(results[0].delta) if results else 0}"
          " settings", flush=True)
    return counts


def _row(run_id: str, n_qubits: int, mutant: "Mutant", result: "Classification",
         basis: Setting) -> dict:
    """Start a results row. The prediction and sampling columns stay empty.

    The basis column holds the setting key: "Z", "X" or "Y" when every wire uses that
    letter, else one letter per wire, wire 0 first (for example "XY").
    """
    return {
        "run_id": run_id, "circuit": mutant.parent, "n_qubits": n_qubits,
        "mutant_id": mutant.mutant_id, "operator": mutant.operator,
        "family": mutant.family, "basis": basis, "label": result.label.value,
        "infidelity": result.infidelity, "delta": result.delta[basis],
        "nu": pd.NA, "n_hat": math.nan, "regime": None, "n_star": math.nan,
        "censor": None, "kill_rate_at_n_star": math.nan, "seed_entropy": None,
        "counts_key": f"{mutant.mutant_id}|{basis}",
    }


def _predict_and_sample(row: dict, result: "Classification", basis: Setting,
                        grid: np.ndarray, config: Config,
                        stages: dict[str, ModuleType]) -> "SampleResult | None":
    """Fill the prediction and sampling columns. Return the sample, or None."""
    predictor = stages["predictor"]
    p, q = result.p[basis], result.q[basis]
    row["n_hat"] = predictor.n_hat(p, q, config.tol)
    if math.isinf(row["n_hat"]):
        row["n_star"] = math.inf
        return None
    row["nu"] = predictor.dof(p, q)
    row["regime"] = stages["analysis"].regime(p, q, row["n_hat"])
    seed = stages["seeding"].seed_for(config.master_seed, row["mutant_id"], basis)
    row["seed_entropy"] = ",".join(str(e) for e in np.atleast_1d(seed.entropy))
    sampled = stages["sampler"].run_sampler(p, q, grid, seed, config.runs, config.alpha,
                                            config.power)
    row["censor"] = sampled.censor
    if sampled.n_star is None:
        row["n_star"] = math.inf
    else:
        row["n_star"] = sampled.n_star
        row["kill_rate_at_n_star"] = float(
            sampled.kill_rate[int(np.flatnonzero(sampled.grid == sampled.n_star)[0])])
    return sampled


if __name__ == "__main__":
    raise SystemExit(main())
