from pathlib import Path

import pandas as pd
import pytest
from bell_results import bell_kill_rates, bell_results
from mixed_results import MIXED_ONLY, mixed_kill_rates, mixed_results
from PIL import Image

from qmutation import report

MIXED = mixed_results()
RESULTS = pd.concat([bell_results(), MIXED], ignore_index=True)
RATES = pd.concat([bell_kill_rates(), mixed_kill_rates(MIXED)], ignore_index=True)
CONFIG = "master_seed = 1\ntol = 1e-9\nalpha = 0.05\npower = 0.95\n"


def _make_run(root: Path, run_id: str = "r1") -> Path:
    run = root / run_id
    run.mkdir(parents=True)
    RESULTS.to_csv(run / "results.csv", index=False)
    RATES.to_csv(run / "kill_rates.csv.gz", index=False)
    (run / "config.toml").write_text(CONFIG)
    return run


@pytest.fixture(scope="module")
def assets(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("runs")
    _make_run(root)
    return report.save_report_assets("r1", runs_dir=root)


def test_writes_every_file(assets: Path) -> None:
    assert assets.name == report.ASSETS
    names = {p.relative_to(assets).as_posix() for p in assets.rglob("*") if p.is_file()}
    figures = ["f1_predicted_vs_measured_wide", "f2_error_by_regime_col",
               "f3_budget_sufficiency_col", "f4_mutant_classes_col", "f5_kill_curve_col",
               "f6_setting_grid_col"]
    slides = ["slide_f1_predicted_vs_measured", "slide_f2_error_by_regime",
              "slide_f3_budget_sufficiency", "slide_f4_mutant_classes", "slide_f5_kill_curve",
              "slide_f6_setting_grid"]
    tables = ["table_ii_prediction_error", "table_iii_mutant_classes",
              "table_iv_bell_phase_pair", "table_v_budget", "table_shot_cost",
              "table_false_kill"]
    expected = {f"figures/{n}.{e}" for n in figures for e in ("pdf", "png")}
    expected |= {f"slides/{n}.{e}" for n in slides for e in ("pdf", "png")}
    expected |= {f"tables/{n}.{e}" for n in tables for e in ("tex", "csv")}
    expected |= {"tables/setting_grid_bell_phase.csv", "numbers.csv", "CONTENTS.md"}
    assert names == expected


def test_column_figures_are_column_wide(assets: Path) -> None:
    for name in ("f3_budget_sufficiency_col", "f4_mutant_classes_col", "f6_setting_grid_col"):
        image = Image.open(assets / "figures" / f"{name}.png")
        assert image.size[0] == pytest.approx(3.5 * 300, abs=2)
    wide = Image.open(assets / "figures" / "f1_predicted_vs_measured_wide.png")
    assert wide.size[0] == pytest.approx(7.0 * 300, abs=2)


def test_table_iii_has_both_best_setting_columns(assets: Path) -> None:
    text = (assets / "tables" / "table_iii_mutant_classes.tex").read_text()
    assert "Bell state with $R_z(\\pi/2)$ phase (2 qubits) & 1 & 1 & 1 & 1 & XY (1/1) & ZZ (1) & 4" in text
    # A circuit with no mixed-only mutant shows a dash for the best mixed setting.
    assert "Bell state (2 qubits) & 1 & 2 & 1 & 0 & -- &" in text
    assert "\\textbf{Total}" in text and "\\resizebox" in text
    csv = pd.read_csv(assets / "tables" / "table_iii_mutant_classes.csv", index_col=0)
    assert csv.loc["bell_phase", "best_mixed"] == "XY"


def test_table_v_has_z_x_y_and_one_mixed_row(assets: Path) -> None:
    text = (assets / "tables" / "table_v_budget.tex").read_text()
    rows = [line.split(" & ")[0] for line in text.splitlines() if " & " in line]
    assert rows[-4:] == ["Z", "X", "Y", "Mixed (best of $3^n - 3$)"]
    assert "of 6 killable" in text and "shots per setting" in text
    assert "Best" not in text
    csv = pd.read_csv(assets / "tables" / "table_v_budget.csv")
    assert set(csv["basis"]) == {"Z", "X", "Y", "Mixed"}


def test_table_ii_pools_every_setting(assets: Path) -> None:
    text = (assets / "tables" / "table_ii_prediction_error.tex").read_text()
    assert text.count("all $3^n$") == 3
    csv = pd.read_csv(assets / "tables" / "table_ii_prediction_error.csv")
    sampled = RESULTS[RESULTS["censor"] == "none"]
    assert csv["n_pairs"].sum() == len(sampled)


def test_table_iv_lists_delta_of_the_pair_in_every_setting(assets: Path) -> None:
    csv = pd.read_csv(assets / "tables" / "table_iv_bell_phase_pair.csv")
    assert csv["setting"].tolist() == ["ZZ", "XX", "YY", "XY", "XZ", "YX", "YZ", "ZX", "ZY"]
    by = csv.set_index("setting")["delta"]
    assert by["XY"] == pytest.approx(2.0) and by[["ZZ", "XX", "YY"]].max() <= 1e-9
    assert "XY & 2 & 8.58" in (assets / "tables" / "table_iv_bell_phase_pair.tex").read_text()


def test_false_kill_and_shot_cost_tables(assets: Path) -> None:
    text = (assets / "tables" / "table_false_kill.tex").read_text()
    assert "Z, X, Y & 3 & 14.3\\%" in text and "all $3^2$ & 9 & 37.0\\%" in text
    cost = pd.read_csv(assets / "tables" / "table_shot_cost.csv", index_col=0)
    assert cost.loc["bell_phase", "100"] == 900


def test_numbers_come_from_the_run(assets: Path) -> None:
    numbers = pd.read_csv(assets / "numbers.csv").set_index("id")["value"]
    assert numbers["mutants"] == "8" and numbers["killable"] == "6"
    assert numbers["class[mixed_basis_only]"] == "1"
    assert numbers["mixed_caught_any"] == "1"
    assert numbers["best_mixed[bell_phase]"] == "XY 1/1"
    assert numbers["false_kill[9]"] == "37.0"
    assert float(numbers["pair_delta_XY"]) == pytest.approx(2.0)


def test_contents_names_the_run(assets: Path) -> None:
    text = (assets / "CONTENTS.md").read_text()
    assert "run r1" in text and MIXED_ONLY in text


def test_refuses_an_existing_folder(tmp_path: Path) -> None:
    run = _make_run(tmp_path)
    (run / report.ASSETS).mkdir()
    with pytest.raises(FileExistsError):
        report.save_report_assets("r1", runs_dir=tmp_path)


def test_names() -> None:
    assert report.short_name("ghz4_phase") == "ghz4-phase"
    assert report.long_name("cluster4", 4) == "Cluster state (4 qubits)"
    assert report.tex("Deutsch–Jozsa 5%") == "Deutsch--Jozsa 5\\%"


def test_text_numbers_match_the_hand_counted_fixture(assets: Path) -> None:
    # Fixture: 8 mutants, all inserts; 2 equivalent, 3 Z-killable, 2 Z-blind, 1 mixed-basis-only.
    numbers = pd.read_csv(assets / "numbers.csv").set_index("id")["value"]
    assert int(numbers["operator[insert]"]) == 8
    assert int(numbers["z_miss"]) == 3
    assert float(numbers["z_miss_pct"]) == 50.0
    assert float(numbers["z_blind_pct"]) == 33.3
    assert int(numbers["z_blind[bell]"]) == 1 and int(numbers["z_blind[bell_phase]"]) == 1
    assert int(numbers["mixed_operator[insert]"]) == 1
    assert int(numbers["mixed_insert_other[bell_phase]"]) == 1
    assert int(numbers["mixed_insert_pauli[bell_phase]"]) == 0
    assert float(numbers["lambda_star[1]"]) == 12.99
    assert int(numbers["budget_2n1_min"]) == 8
