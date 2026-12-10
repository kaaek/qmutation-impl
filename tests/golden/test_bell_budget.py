"""The Bell budget table of the design: Z 0, 1, 1, 1 of 2 and X, Y 0, 2, 2, 2 of 2."""

import pandas as pd

from qmutation.analysis import budget_sufficiency

N_HAT = {
    ("bell/insert/after1-q0/S", "Z"): "never",
    ("bell/insert/after1-q0/S", "X"): 25.75,
    ("bell/insert/after1-q0/S", "Y"): 25.75,
    ("bell/replace/g1/Z", "Z"): 19.49,
    ("bell/replace/g1/Z", "X"): 25.75,
    ("bell/replace/g1/Z", "Y"): 25.75,
}


def test_bell_budget_table_matches_the_design() -> None:
    results = pd.DataFrame(
        [
            {"circuit": "bell", "mutant_id": m, "basis": b, "n_hat": n}
            for (m, b), n in N_HAT.items()
        ]
    )
    table = budget_sufficiency(results, {"bell": 2})
    killed = table.pivot(index="basis", columns="budget", values="killed")
    order = ["2^(n+1)", "100", "1e4", "1e5"]  # 8, 100, 10^4, 10^5 shots
    assert killed.loc["Z", order].tolist() == [0, 1, 1, 1]
    assert killed.loc["X", order].tolist() == [0, 2, 2, 2]
    assert killed.loc["Y", order].tolist() == [0, 2, 2, 2]
    assert (table["killable"] == 2).all()
