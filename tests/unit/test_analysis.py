import numpy as np
import pandas as pd
import pytest
from bell_results import A, B, D, E, bell_results
from mixed_results import (
    BLIND,
    KILLABLE,
    MIXED_ONLY,
    ORIGINAL,
    STATES,
    distribution,
    mixed_results,
)

from qmutation.analysis import (
    best_mixed_setting,
    best_settings,
    budget_sufficiency,
    false_kill_chance,
    false_kill_table,
    mutant_count_table,
    prediction_accuracy,
    prediction_pairs,
    regime,
    setting_catch_counts,
    shot_cost_table,
)

UNIFORM = np.full(4, 0.25)


def test_regime_disjoint() -> None:
    assert regime(np.array([0.5, 0.5, 0, 0]), np.array([0, 0, 0.5, 0.5]), 1e6) == "disjoint"


def test_regime_regular_when_counts_are_large() -> None:
    assert regime(UNIFORM, np.array([0.3, 0.2, 0.25, 0.25]), 100) == "regular"


def test_regime_sparse_when_a_count_is_small() -> None:
    assert regime(UNIFORM, np.array([0.3, 0.2, 0.25, 0.25]), 20) == "sparse"


def test_regime_ignores_outcomes_with_no_probability() -> None:
    p, q = np.array([0.5, 0.5, 0, 0]), np.array([0.6, 0.4, 0, 0])
    assert regime(p, q, 12) == "regular"


def test_prediction_pairs_marks_censoring() -> None:
    pairs = prediction_pairs(bell_results())
    by_cell = pairs.set_index(["mutant_id", "basis"])
    assert len(pairs) == 7
    assert by_cell.loc[(D, "Z"), "censor"] == "left"
    assert by_cell.loc[(D, "Y"), "censor"] == "right"
    assert np.isnan(by_cell.loc[(D, "Y"), "ratio"])
    assert by_cell.loc[(A, "X"), "ratio"] == pytest.approx(19 / 25.755)


def test_prediction_accuracy_uses_uncensored_pairs() -> None:
    table = prediction_accuracy(bell_results()).set_index("regime")
    sparse = table.loc["sparse"]
    assert sparse["n_pairs"] == 5
    assert sparse["median"] == pytest.approx(19 / 25.755)
    assert sparse["share_in_band"] == 1.0
    assert sparse["spearman"] > 0
    assert table.loc["regular", "n_pairs"] == 0
    assert np.isnan(table.loc["regular", "median"])
    disjoint = table.loc["disjoint"]
    assert (disjoint["n_pairs"], disjoint["n_left_censored"], disjoint["n_right_censored"]) == (0, 1, 1)


def test_budget_sufficiency_counts_killable_mutants() -> None:
    table = budget_sufficiency(bell_results((A, B, E)), {"bell": 2})
    killed = table.pivot(index="basis", columns="budget", values="killed")
    assert killed.loc["Z", ["2^(n+1)", "100", "1e4", "1e5"]].tolist() == [0, 1, 1, 1]
    assert (table["killable"] == 2).all()


def test_budget_sufficiency_needs_qubits_and_known_budgets() -> None:
    with pytest.raises(ValueError, match="qubit"):
        budget_sufficiency(bell_results(), {})
    with pytest.raises(ValueError, match="budget"):
        budget_sufficiency(bell_results(), {"bell": 2}, budgets=("lots",))


def test_mutant_count_table_counts_each_mutant_once() -> None:
    table = mutant_count_table(bell_results())
    assert table.loc["bell"].to_dict() == {
        "equivalent": 1, "z_killable": 2, "z_blind": 1, "mixed_basis_only": 0,
    }


@pytest.mark.parametrize(
    "function", [prediction_accuracy, prediction_pairs, mutant_count_table]
)
def test_missing_column_raises(function) -> None:
    with pytest.raises(ValueError, match="lacks columns"):
        function(pd.DataFrame({"circuit": ["bell"]}))



# Mixed settings: bell-phase mutants in all 9 settings, built with NumPy.
MIXED = mixed_results()


def test_fixture_matches_the_simulator() -> None:
    # The hand-built distributions agree with PennyLane on the bell-phase pair.
    from qmutation.benchmarks import get_benchmark
    from qmutation.mutants import generate_mutants
    from qmutation.simulate import probabilities

    original = get_benchmark("bell_phase")
    mutant = {m.mutant_id: m for m in generate_mutants(original)}[MIXED_ONLY].circuit
    for setting in ("Z", "X", "Y", "XY", "ZY"):
        np.testing.assert_allclose(probabilities(original, setting),
                                   distribution(ORIGINAL, setting), atol=1e-12)
        np.testing.assert_allclose(probabilities(mutant, setting),
                                   distribution(STATES[MIXED_ONLY][1], setting), atol=1e-12)


def test_budget_sufficiency_adds_a_mixed_row_over_a_larger_base() -> None:
    table = budget_sufficiency(MIXED, {"bell_phase": 2})
    assert list(dict.fromkeys(table["basis"])) == ["Z", "X", "Y", "Mixed"]
    # The mixed-basis-only mutant joins the killable base: 3, not 2.
    assert (table["killable"] == 3).all()
    killed = table.pivot(index="basis", columns="budget", values="killed")
    assert killed.loc["Z", "100"] == 1 and killed.loc["X", "100"] == 1
    # The best mixed setting of each mutant (XY at 8.6 shots, XY at 25.8) kills all three.
    assert killed.loc["Mixed", ["2^(n+1)", "100", "1e4", "1e5"]].tolist() == [0, 3, 3, 3]


def test_budget_sufficiency_without_mixed_rows_keeps_the_old_counts() -> None:
    table = budget_sufficiency(bell_results((A, B, E)), {"bell": 2})
    mixed = table[table["basis"] == "Mixed"]
    assert len(mixed) == 4 and (mixed["killed"] == 0).all()


def test_prediction_accuracy_pools_every_setting() -> None:
    table = prediction_accuracy(MIXED).set_index("regime")
    sampled = MIXED[MIXED["regime"].notna()]
    assert table["n_pairs"].sum() == len(sampled) == 8
    assert (sampled["basis"].str.len() == 2).sum() == 5  # XY, YX, XY, XY, YX


def test_setting_catch_counts_of_the_mixed_class() -> None:
    counts = setting_catch_counts(MIXED, "bell_phase", "mixed_basis_only")
    assert list(counts.index) == ["ZZ", "XX", "YY", "XY", "XZ", "YX", "YZ", "ZX", "ZY"]
    assert counts.to_dict() == {"ZZ": 0, "XX": 0, "YY": 0, "XY": 1, "XZ": 0, "YX": 1,
                                "YZ": 0, "ZX": 0, "ZY": 0}
    every = setting_catch_counts(MIXED, "bell_phase")
    assert every["XY"] == 3 and every["XZ"] == 0
    with pytest.raises(ValueError, match="no rows"):
        setting_catch_counts(MIXED, "cluster4")


def test_best_settings_break_ties_in_a_fixed_order() -> None:
    row = best_settings(MIXED).loc["bell_phase"]
    # XY and YX both catch the one mixed-only mutant; XY comes first.
    assert (row["best_mixed"], row["best_mixed_caught"], row["mixed_only"]) == ("XY", 1, 1)
    # Z, X and Y each kill one mutant; Z comes first and is written per wire.
    assert (row["best_same"], row["best_same_killable"]) == ("ZZ", 1)


def test_best_settings_leave_best_mixed_empty_without_mixed_only_mutants() -> None:
    row = best_settings(bell_results()).loc["bell"]
    assert row["best_mixed"] is None and row["mixed_only"] == 0
    assert row["best_same"] in {"ZZ", "XX", "YY"}


def test_best_mixed_setting_per_mutant() -> None:
    assert best_mixed_setting(MIXED, MIXED_ONLY) == "XY"
    assert best_mixed_setting(MIXED, KILLABLE) == "XY"
    assert best_mixed_setting(MIXED, BLIND) == "XY"
    assert best_mixed_setting(bell_results(), A) is None


def test_false_kill_chance() -> None:
    assert false_kill_chance(0.05, 3) == pytest.approx(0.142625)
    assert false_kill_chance(0.05, 81) == pytest.approx(1 - 0.95**81)
    with pytest.raises(ValueError):
        false_kill_chance(0.05, 0)
    table = false_kill_table([2, 4, 4], 0.05)
    assert table["n_tests"].tolist() == [3, 9, 81]
    assert table["chance"].iloc[1] == pytest.approx(1 - 0.95**9)


def test_shot_cost_table_spends_the_budget_on_every_setting() -> None:
    table = shot_cost_table({"cluster4": 4, "bell": 2})
    assert table.loc["cluster4", "settings"] == 81
    assert table.loc["cluster4", "2^(n+1)"] == 81 * 32
    assert table.loc["cluster4", "100"] == 8100
    assert table.loc["bell", "1e5"] == 900_000
