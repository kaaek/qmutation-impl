from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from bell_results import bell_kill_rates, bell_results
from matplotlib.colors import to_hex
from matplotlib.figure import Figure
from PIL import Image

from qmutation import figures
from qmutation.analysis import mutant_count_table

RESULTS = bell_results()
REGIMES_INDEX = {"regular": 0, "sparse": 1, "disjoint": 2}
KILL_RATES = bell_kill_rates()
KEYS = ["F1", "F2", "F3", "F4", "F5"]


def _draw(key: str, title: bool, results: pd.DataFrame = RESULTS) -> Figure:
    draw = {
        "F1": figures.fig_predicted_vs_measured,
        "F2": figures.fig_error_by_regime,
        "F3": figures.fig_budget_sufficiency,
        "F4": figures.fig_mutant_classes,
    }
    if key == "F5":
        return figures.fig_kill_curve(results, KILL_RATES, title)
    return draw[key](results, title)


def _colours(fig: Figure) -> set[str]:
    """Every colour used by a line, patch or point set in the figure."""
    found: set[str] = set()
    for ax in fig.axes:
        for artist in [*ax.lines, *ax.patches, *ax.collections]:
            for getter in ("get_color", "get_facecolor", "get_edgecolor"):
                value = getattr(artist, getter, lambda: [])()
                if isinstance(value, str) or len(value) in (3, 4) and np.isscalar(value[0]):
                    value = [value]
                found.update(to_hex(c) for c in value)
    return found


def _content(fig: Figure) -> list:
    """Axes labels, line data, point positions and bar sizes, but not the title."""
    out = []
    for ax in fig.axes:
        out.append((ax.get_xlabel(), ax.get_ylabel(), ax.get_title(), ax.get_xscale(), ax.get_yscale()))
        out.extend(line.get_xydata().tolist() for line in ax.lines)
        out.extend(c.get_offsets().tolist() for c in ax.collections)
        out.extend(p.get_path().vertices.tolist() for p in ax.patches)
        out.extend(t.get_text() for t in ax.texts)
    return out


@pytest.mark.parametrize("key", KEYS)
@pytest.mark.parametrize("title", [True, False])
def test_renders(key: str, title: bool) -> None:
    assert isinstance(_draw(key, title), Figure)


@pytest.mark.parametrize("key", KEYS)
def test_labels_and_title(key: str) -> None:
    fig = _draw(key, True)
    assert fig.get_suptitle() == figures.TITLES[key]
    assert any(ax.get_xlabel() == figures.XLABELS[key] for ax in fig.axes)
    assert any(ax.get_ylabel() == figures.YLABELS[key] for ax in fig.axes)
    assert _draw(key, False).get_suptitle() == ""


@pytest.mark.parametrize("key", KEYS)
def test_titled_and_untitled_differ_only_in_the_title(key: str) -> None:
    assert _content(_draw(key, True)) == _content(_draw(key, False))


def test_fixed_label_text() -> None:
    assert figures.XLABELS["F1"] == "Predicted shots to kill, n̂ (shots per circuit)"
    assert figures.YLABELS["F5"].endswith("α = 0.05)")
    assert figures.TITLES["F3"] == "Share of killable mutants killed within each shot budget"


@pytest.mark.parametrize("key", ["F1", "F2", "F3", "F5"])
def test_basis_colours_are_the_same_in_every_figure(key: str) -> None:
    assert {c.lower() for c in figures.BASIS_COLOURS.values()} <= _colours(_draw(key, False))


def test_basis_colours_are_okabe_ito_and_distinct() -> None:
    assert len(set(figures.BASIS_COLOURS.values())) == 3
    assert not set(figures.BASIS_COLOURS.values()) & set(figures.CLASS_COLOURS.values())


@pytest.mark.parametrize("key", KEYS)
def test_jitter_is_fixed(key: str) -> None:
    assert _content(_draw(key, False)) == _content(_draw(key, False))


def test_f1_has_three_panels_and_a_triangle_on_the_top_edge() -> None:
    fig = figures.fig_predicted_vs_measured(RESULTS, False)
    assert [ax.get_title() for ax in fig.axes] == ["regular", "sparse", "disjoint"]
    top = fig.axes[0].get_ylim()[1]
    disjoint = fig.axes[2]
    assert any(np.isclose(o[1], top) for c in disjoint.collections for o in c.get_offsets())


def test_f1_plots_a_left_censored_pair_at_its_finite_n_star() -> None:
    pairs = figures.prediction_pairs(RESULTS)
    row = pairs[pairs["censor"] == "none"].iloc[0]
    results = RESULTS.copy()
    mask = (results["mutant_id"] == row["mutant_id"]) & (results["basis"] == row["basis"])
    results.loc[mask, "censor"] = "left"
    fig = figures.fig_predicted_vs_measured(results, False)
    ax = fig.axes[REGIMES_INDEX[row["regime"]]]
    top = ax.get_ylim()[1]
    hollow = [c for c in ax.collections if len(c.get_facecolor()) == 0]
    points = [tuple(o) for c in hollow for o in c.get_offsets()]
    assert any(np.isclose(x, row["n_hat"]) and np.isclose(y, row["n_star"]) for x, y in points)
    assert not any(np.isclose(y, top) and np.isclose(x, row["n_hat"]) for x, y in points)


def test_f1_with_no_pairs_still_renders() -> None:
    empty = RESULTS[RESULTS["label"] == "equivalent"]
    assert isinstance(figures.fig_predicted_vs_measured(empty, True), Figure)


def test_f3_bars_match_the_budget_table() -> None:
    fig = figures.fig_budget_sufficiency(bell_results(("bell/insert/after1-q0/S", "bell/replace/g1/Z")), False)
    heights = [round(p.get_height()) for p in fig.axes[0].patches]
    # Bars run budget by budget: 100, 2^(n+1), 1e4, 1e5, each for Z, X, Y.
    assert fig.axes[0].get_ylim() == (0, 100)
    assert sorted(heights) == sorted([50, 100, 100, 0, 0, 0, 50, 100, 100, 50, 100, 100])


def test_f5_marks_only_bases_with_a_prediction() -> None:
    fig = figures.fig_kill_curve(RESULTS, KILL_RATES, False)
    ax = fig.axes[0]
    assert len(ax.lines) == 1 + 3 + 2 + 2  # 0.95 line, three curves, two n-hat lines, two dots


def test_missing_column_raises() -> None:
    bad = RESULTS.drop(columns=["basis"])
    with pytest.raises(ValueError):
        figures.fig_predicted_vs_measured(bad, True)
    with pytest.raises(ValueError):
        figures.fig_kill_curve(RESULTS, KILL_RATES.drop(columns=["n"]), True)
    with pytest.raises(ValueError):
        figures.fig_budget_sufficiency(RESULTS.drop(columns=["n_qubits"]), True)


def _make_run(root: Path, run_id: str = "r1") -> None:
    run = root / "data" / run_id
    run.mkdir(parents=True)
    RESULTS.to_csv(run / "results.csv", index=False)
    KILL_RATES.to_csv(run / "kill_rates.csv", index=False)


def test_save_all_writes_every_file(tmp_path: Path) -> None:
    _make_run(tmp_path)
    figures.save_all("r1", runs_dir=tmp_path / "data")
    out = tmp_path / "data" / "r1" / "figures"
    for sub in ("titled", "untitled"):
        assert len(list((out / sub).glob("*.pdf"))) == 5
        pngs = list((out / sub).glob("*.png"))
        assert len(pngs) == 5
        for png in pngs:
            assert Image.open(png).info["dpi"][0] == pytest.approx(300, abs=0.1)
    assert sorted(p.name for p in out.rglob("*")) == sorted(
        [*(["titled", "untitled", "tables"]),
         *(f"{n}.{e}" for n in figures.FIGURE_NAMES.values() for e in ("pdf", "png") for _ in range(2)),
         "f4_mutant_classes.csv", "f4_mutant_classes.tex"]
    )


def test_save_all_writes_f4_tables(tmp_path: Path) -> None:
    _make_run(tmp_path)
    figures.save_all("r1", runs_dir=tmp_path / "data")
    tables = tmp_path / "data" / "r1" / "figures" / "tables"
    csv = pd.read_csv(tables / "f4_mutant_classes.csv", index_col="circuit")
    pd.testing.assert_frame_equal(csv, mutant_count_table(RESULTS), check_names=False)
    tex = (tables / "f4_mutant_classes.tex").read_text()
    assert "\\begin{tabular}" in tex and "Z-blind" in tex and "bell & 1 & 2 & 1 & 0" in tex


def test_save_all_refuses_an_existing_folder(tmp_path: Path) -> None:
    _make_run(tmp_path)
    (tmp_path / "data" / "r1" / "figures").mkdir()
    with pytest.raises(FileExistsError):
        figures.save_all("r1", runs_dir=tmp_path / "data")


def test_save_all_works_when_only_figures_is_absent(tmp_path: Path) -> None:
    _make_run(tmp_path)
    (tmp_path / "data" / "r1" / "counts").mkdir()
    figures.save_all("r1", runs_dir=tmp_path / "data")
    run = tmp_path / "data" / "r1"
    assert (run / "figures" / "titled").is_dir() and (run / "counts").is_dir()
    assert not (tmp_path / "figures").exists()
