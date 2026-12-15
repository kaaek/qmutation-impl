"""The stored mixed-basis run keeps every number of the stored same-letter run.

The same-letter settings keep the keys Z, X and Y, so their seeds, and so their
sampled numbers, must not change when the mixed settings join the run.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from qmutation import store
from qmutation.analysis import budget_sufficiency, mutant_count_table
from qmutation.circuits import all_settings, is_mixed

RUNS = Path(__file__).resolve().parents[2] / "data" / "runs"
SAME_LETTER_RUN = "20261214T1628Z"  # Z, X and Y only, master seed 435
MIXED_RUN = "20261215T1307Z"  # all 3^n settings, master seed 435
KEY = ["mutant_id", "basis"]

pytestmark = pytest.mark.skipif(
    not (RUNS / SAME_LETTER_RUN).is_dir() or not (RUNS / MIXED_RUN).is_dir(),
    reason="the stored runs are not in this checkout",
)


@pytest.fixture(scope="module")
def runs() -> tuple[pd.DataFrame, pd.DataFrame]:
    old = store.read_results(RUNS / SAME_LETTER_RUN)
    new = store.read_results(RUNS / MIXED_RUN)
    return old, new


def test_same_letter_rows_are_unchanged(runs: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    old, new = runs
    same = new[~new["basis"].map(is_mixed)]
    old = old.drop(columns="run_id").sort_values(KEY).reset_index(drop=True)
    same = same.drop(columns="run_id").sort_values(KEY).reset_index(drop=True)
    pd.testing.assert_frame_equal(same, old, rtol=1e-12, atol=0)


def test_same_letter_kill_rates_are_unchanged() -> None:
    old = store.read_kill_rates(RUNS / SAME_LETTER_RUN)
    new = store.read_kill_rates(RUNS / MIXED_RUN)
    same = new[~new["basis"].map(is_mixed)]
    order = ["mutant_id", "basis", "n"]
    pd.testing.assert_frame_equal(
        same.sort_values(order).reset_index(drop=True),
        old.sort_values(order).reset_index(drop=True), rtol=1e-12, atol=0,
    )


def test_every_mutant_has_all_its_settings(runs: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    _, new = runs
    for circuit, part in new.groupby("circuit"):
        n_qubits = int(part["n_qubits"].iloc[0])
        settings = part.groupby("mutant_id")["basis"].apply(tuple)
        assert (settings == all_settings(n_qubits)).all(), circuit


def test_class_counts_are_unchanged_and_every_mixed_only_mutant_is_caught(
    runs: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    old, new = runs
    pd.testing.assert_frame_equal(mutant_count_table(new), mutant_count_table(old))
    mixed = new[new["label"] == "mixed_basis_only"]
    caught = mixed.assign(f=np.isfinite(mixed["n_hat"])).groupby("mutant_id")["f"].any()
    assert len(caught) == 122 and caught.all()


def test_budget_rows_keep_their_counts_over_the_larger_base(
    runs: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    old, new = runs
    qubits = new.groupby("circuit")["n_qubits"].first().to_dict()
    before = budget_sufficiency(old, qubits).set_index(["basis", "budget"])
    after = budget_sufficiency(new, qubits).set_index(["basis", "budget"])
    for basis in ("Z", "X", "Y"):
        assert (after.loc[basis, "killed"] == before.loc[basis, "killed"]).all()
    assert (before["killable"] == 1101).all() and (after["killable"] == 1223).all()
