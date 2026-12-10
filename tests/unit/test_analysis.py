import numpy as np
import pandas as pd
import pytest
from bell_results import A, B, D, E, bell_results

from qmutation.analysis import (
    budget_sufficiency,
    mutant_count_table,
    prediction_accuracy,
    prediction_pairs,
    regime,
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
