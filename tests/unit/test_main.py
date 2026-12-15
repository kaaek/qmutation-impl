import math
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from qmutation import __main__ as cli
from qmutation import store
from qmutation.circuits import Circuit, Gate
from qmutation.simulate import probabilities

STAGES = ["mutants", "classifier", "predictor", "sampler", "seeding", "analysis",
          "figures", "report"]
CONFIG = """
master_seed = 1
tol = 1e-9
alpha = 0.05
power = 0.95
runs = 4
grid_lo = 10
grid_hi = 100
grid_per_decade = 2
circuits = ["bell"]
"""


def test_parser_run() -> None:
    args = cli.build_parser().parse_args(["run", "--config", "configs/default.toml"])
    assert args.command == "run" and args.config == Path("configs/default.toml")


def test_parser_analyse() -> None:
    args = cli.build_parser().parse_args(["analyse", "--run", "20261215T0930Z"])
    assert args.command == "analyse" and args.run == "20261215T0930Z"


@pytest.mark.parametrize("argv", [[], ["run"], ["analyse"], ["other"]])
def test_parser_rejects_bad_input(argv: list[str]) -> None:
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(argv)


def hide(monkeypatch: pytest.MonkeyPatch, names: list[str]) -> None:
    for name in names:
        monkeypatch.setitem(sys.modules, f"qmutation.{name}", None)


def test_run_names_missing_stages(monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
                                  capsys: pytest.CaptureFixture[str]) -> None:
    hide(monkeypatch, ["classifier", "sampler"])
    monkeypatch.setattr(cli, "RUNS_DIR", tmp_path / "runs")
    config = tmp_path / "c.toml"
    config.write_text(CONFIG)
    assert cli.main(["run", "--config", str(config)]) == 1
    out = capsys.readouterr().out
    assert "qmutation.classifier" in out and "qmutation.sampler" in out
    assert "not available yet" in out
    assert not (tmp_path / "runs").exists()


def test_analyse_names_missing_stage(monkeypatch: pytest.MonkeyPatch,
                                     capsys: pytest.CaptureFixture[str]) -> None:
    hide(monkeypatch, ["figures"])
    assert cli.main(["analyse", "--run", "x"]) == 1
    assert "qmutation.figures" in capsys.readouterr().out


def test_bad_config_reports_error(tmp_path: Path,
                                  capsys: pytest.CaptureFixture[str]) -> None:
    config = tmp_path / "c.toml"
    config.write_text(CONFIG + "extra = 1\n")
    assert cli.main(["run", "--config", str(config)]) == 1
    assert "unknown config key" in capsys.readouterr().out


def test_other_import_errors_are_not_hidden(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(name: str) -> ModuleType:
        raise ImportError("inner problem", name="numpy")

    monkeypatch.setattr(cli.importlib, "import_module", fail)
    with pytest.raises(ImportError, match="inner problem"):
        cli.load_stages(["broken"])


def fake_stages(calls: list[str]) -> dict[str, ModuleType]:
    """Small stand-ins built inside the test, only to check the wiring."""
    bell = Circuit("bell", 2, (Gate("H", (0,)), Gate("CNOT", (0, 1))))
    phase = Circuit("bell", 2, (Gate("H", (0,)), Gate("S", (0,)), Gate("CNOT", (0, 1))))
    mutants = [
        SimpleNamespace(mutant_id="bell/insert/after1-q0/S", parent="bell",
                        operator="insert", family="phase", circuit=phase),
        SimpleNamespace(mutant_id="bell/delete/g1", parent="bell", operator="delete",
                        family="muskit", circuit=bell),
    ]

    def classify(original: Circuit, mutant: Circuit, tol: float) -> SimpleNamespace:
        bases = ("Z", "X", "Y", "XY")
        p = {b: probabilities(original, b) for b in bases}
        q = {b: probabilities(mutant, b) for b in bases}
        same = mutant == original
        return SimpleNamespace(
            label=SimpleNamespace(value="equivalent" if same else "z_blind"),
            p=p, q=q, infidelity=0.0 if same else 0.5,
            delta={b: float(np.abs(p[b] - q[b]).sum()) for b in bases})

    def n_hat(p: np.ndarray, q: np.ndarray, tol: float) -> float:
        return math.inf if np.abs(p - q).sum() <= tol else 25.75

    def run_sampler(p, q, grid, seed, runs, alpha, target) -> SimpleNamespace:
        calls.append("sampler")
        return SimpleNamespace(
            grid=grid, kill_rate=np.linspace(0, 1, len(grid)), n_star=int(grid[-1]),
            censor="none", counts=np.zeros((len(grid), 2, runs, len(p)), np.uint32))

    def save_all(run_id: str, **_: object) -> None:
        calls.append(f"save_all {run_id}")

    def save_report_assets(run_id: str, **_: object) -> None:
        calls.append(f"save_report_assets {run_id}")

    def make(name: str, **attrs: object) -> ModuleType:
        module = ModuleType(f"qmutation.{name}")
        module.__dict__.update(attrs)
        return module

    return {
        "mutants": make("mutants", generate_mutants=lambda c: mutants),
        "classifier": make("classifier", classify=classify,
                           self_check=lambda items, tol: calls.append("self_check")),
        "predictor": make("predictor", n_hat=n_hat, dof=lambda p, q: 3),
        "sampler": make("sampler", run_sampler=run_sampler,
                        make_grid=lambda lo, hi, per: np.array([10, 32, 100])),
        "seeding": make("seeding", seed_for=lambda s, m, b: np.random.SeedSequence(
            [s, len(m), len(b)])),
        "analysis": make("analysis", regime=lambda p, q, n: "regular",
                         mutant_count_table=lambda df: pd.DataFrame({"n": [len(df)]})),
        "figures": make("figures", save_all=save_all),
        "report": make("report", save_report_assets=save_report_assets),
    }


def test_run_wires_the_stages_and_stores_results(monkeypatch: pytest.MonkeyPatch,
                                                 tmp_path: Path,
                                                 capsys: pytest.CaptureFixture[str]
                                                 ) -> None:
    calls: list[str] = []
    stages = fake_stages(calls)
    monkeypatch.setattr(cli, "load_stages", lambda names: stages)
    monkeypatch.setattr(cli, "RUNS_DIR", tmp_path / "runs")
    config = tmp_path / "c.toml"
    config.write_text(CONFIG)

    run_id = cli.run(config)

    run_dir = tmp_path / "runs" / run_id
    results = store.read_results(run_dir)
    # Two mutants in four settings each: Z, X, Y and the mixed setting XY.
    assert len(results) == 8
    assert calls.count("sampler") == 3
    assert calls[-2:] == [f"save_all {run_id}", f"save_report_assets {run_id}"]
    cell = results[(results.mutant_id == "bell/insert/after1-q0/S")
                   & (results.basis == "X")].iloc[0]
    assert cell.n_hat == 25.75 and cell.n_star == 100 and cell.regime == "regular"
    assert cell.seed_entropy == "1,23,1" and cell.censor == "none"
    equivalent = results[results.label == "equivalent"]
    assert equivalent.n_hat.isna().all() and equivalent.n_star.isna().all()
    assert len(store.read_kill_rates(run_dir)) == 9
    assert (run_dir / store.KILL_RATES_FILE).is_file()
    mixed = results[(results.mutant_id == "bell/insert/after1-q0/S") & (results.basis == "XY")]
    assert mixed.iloc[0].n_star == 100 and mixed.iloc[0].seed_entropy == "1,23,2"
    # Raw counts are kept for the same-letter settings only.
    assert set(store.read_counts(run_dir, "bell")) == {
        "bell/insert/after1-q0/S|X", "bell/insert/after1-q0/S|Y"}
    blind = results[(results.basis == "Z") & (results.label == "z_blind")].iloc[0]
    assert math.isinf(blind.n_hat) and math.isinf(blind.n_star)
    assert pd.isna(blind.censor) and pd.isna(blind.nu)
    assert (run_dir / "config.toml").exists() and (run_dir / "manifest.json").exists()
    assert "n" in capsys.readouterr().out


def test_default_runs_dir_is_inside_the_project() -> None:
    assert cli.RUNS_DIR.is_absolute()
    assert cli.RUNS_DIR == cli.PROJECT_ROOT / "data" / "runs"
    assert (cli.PROJECT_ROOT / "pyproject.toml").is_file()


def test_find_project_root_walks_up_to_pyproject(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text("")
    module = tmp_path / "src" / "pkg" / "mod.py"
    module.parent.mkdir(parents=True)
    assert cli.find_project_root(module) == tmp_path.resolve()


def test_find_project_root_falls_back_to_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    module = tmp_path / "site" / "pkg" / "mod.py"
    module.parent.mkdir(parents=True)
    if any((p / "pyproject.toml").is_file() for p in module.resolve().parents):
        pytest.skip("an ancestor of tmp_path holds pyproject.toml")
    assert cli.find_project_root(module) == work.resolve()


def test_analyse_passes_only_the_runs_dir(monkeypatch: pytest.MonkeyPatch,
                                          tmp_path: Path) -> None:
    seen: dict = {}
    stages = fake_stages([])
    stages["figures"].save_all = lambda run_id, **kw: seen.update(kw, run_id=run_id)
    run_dir = tmp_path / "runs" / "r1"
    monkeypatch.setattr(cli, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(cli, "store", SimpleNamespace(
        read_results=lambda d: pd.DataFrame({"a": [1]})))
    cli.analyse("r1", stages)
    assert seen == {"run_id": "r1", "runs_dir": tmp_path / "runs"}
    assert run_dir.parent == cli.RUNS_DIR
