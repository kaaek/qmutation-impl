"""Part 6: tables and statistics from the results table. Every function is pure.

The basis column of the results holds a setting key: "Z", "X" or "Y" when every wire
uses that letter, else one letter per wire, wire 0 first (for example "XY").
"""

from collections.abc import Mapping, Sequence
from typing import Literal

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from qmutation.circuits import BASES, full_setting, is_mixed

LABELS = ("equivalent", "z_killable", "z_blind", "mixed_basis_only")
REGIMES = ("regular", "sparse", "disjoint")
MIXED = "Mixed"  # the budget row of the best mixed setting per mutant
SETTING_ROWS = (*BASES, MIXED)
BAND = (0.5, 2.0)
MIN_EXPECTED_COUNT = 5.0
QUBIT_BUDGET = "2^(n+1)"
BUDGETS = ("2^(n+1)", "100", "1e4", "1e5")


def _require(df: pd.DataFrame, columns: Sequence[str]) -> None:
    """Raise ValueError if a needed column is missing."""
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"results table lacks columns: {', '.join(missing)}")


def _numeric(column: pd.Series) -> pd.Series:
    """Read a column that may hold the text "never" as float, with inf for never."""
    return pd.to_numeric(column.replace("never", np.inf))


def regime(
    p: np.ndarray, q: np.ndarray, n: float
) -> Literal["regular", "sparse", "disjoint"]:
    """Say how well the chi-square test fits the pair (p, q) at n shots."""
    if not np.any((p > 0) & (q > 0)):
        return "disjoint"
    pooled = (p + q)[p + q > 0]
    if np.all(n * pooled / 2 >= MIN_EXPECTED_COUNT):
        return "regular"
    return "sparse"


def prediction_pairs(results: pd.DataFrame) -> pd.DataFrame:
    """Return the rows with a finite n_hat and a sampler result.

    n_hat and n_star are floats. n_star is inf if no grid point reached the target.
    The ratio n_star / n_hat is NaN for a censored n_star.
    """
    _require(results, ["circuit", "mutant_id", "basis", "regime", "n_hat", "n_star", "censor"])
    pairs = results.assign(n_hat=_numeric(results["n_hat"]), n_star=_numeric(results["n_star"]))
    pairs = pairs[np.isfinite(pairs["n_hat"]) & pairs["n_star"].notna()].copy()
    pairs["censor"] = pairs["censor"].fillna("none")
    right = ~np.isfinite(pairs["n_star"])
    pairs.loc[right, "censor"] = "right"
    uncensored = pairs["censor"] == "none"
    pairs["ratio"] = np.where(uncensored, pairs["n_star"] / pairs["n_hat"], np.nan)
    return pairs.reset_index(drop=True)


def prediction_accuracy(results: pd.DataFrame) -> pd.DataFrame:
    """Summarise n_star / n_hat by regime.

    The ratio statistics use uncensored pairs only. Censored pairs are counted apart.
    """
    pairs = prediction_pairs(results)
    rows = []
    for name in REGIMES:
        part = pairs[pairs["regime"] == name]
        used = part[part["censor"] == "none"]
        ratio = used["ratio"]
        in_band = ratio.between(*BAND)
        can_rank = len(used) >= 2 and used["n_star"].nunique() > 1 and used["n_hat"].nunique() > 1
        rows.append(
            {
                "regime": name,
                "n_pairs": len(used),
                "median": ratio.median() if len(used) else np.nan,
                "q1": ratio.quantile(0.25) if len(used) else np.nan,
                "q3": ratio.quantile(0.75) if len(used) else np.nan,
                "share_in_band": in_band.mean() if len(used) else np.nan,
                "spearman": spearmanr(used["n_star"], used["n_hat"]).statistic if can_rank else np.nan,
                "n_left_censored": int((part["censor"] == "left").sum()),
                "n_right_censored": int((part["censor"] == "right").sum()),
            }
        )
    return pd.DataFrame(rows)


def _budget_value(budget: str, n_qubits: int) -> float:
    """Turn a budget text into a number of shots."""
    if budget == QUBIT_BUDGET:
        return float(2 ** (n_qubits + 1))
    try:
        return float(budget)
    except ValueError:
        raise ValueError(f"unknown budget: {budget!r}") from None


def _mixed_mask(results: pd.DataFrame) -> pd.Series:
    """Return True for the rows of a mixed setting."""
    return results["basis"].map(is_mixed).astype(bool)


def _killable_rows(results: pd.DataFrame) -> pd.DataFrame:
    """Return the rows of mutants with a finite n_hat in at least one setting."""
    table = results.assign(n_hat=_numeric(results["n_hat"]))
    killable = table.groupby(["circuit", "mutant_id"])["n_hat"].transform(
        lambda col: np.isfinite(col).any()
    )
    return table[killable.astype(bool)]


def budget_sufficiency(
    results: pd.DataFrame,
    qubits: Mapping[str, int],
    budgets: Sequence[str] = BUDGETS,
) -> pd.DataFrame:
    """Count the killable mutants each setting row kills within each budget.

    A budget is a number of shots for each setting. A mutant is killable if n_hat is
    finite in at least one of the 3^n settings. The rows are Z, X and Y (that letter
    on every wire) and Mixed: the best of the 3^n - 3 mixed settings, that is the
    smallest n_hat of each mutant over the mixed settings.
    Returns one row per setting row and budget: basis, budget, killed, killable, share.
    """
    _require(results, ["circuit", "mutant_id", "basis", "n_hat"])
    table = _killable_rows(results)
    unknown = sorted(set(table["circuit"]) - set(qubits))
    if unknown:
        raise ValueError(f"no qubit count for: {', '.join(unknown)}")
    n_killable = table[["circuit", "mutant_id"]].drop_duplicates().shape[0]
    mixed = table[_mixed_mask(table)]
    best_mixed = mixed.groupby(["circuit", "mutant_id"], as_index=False)["n_hat"].min()
    rows = []
    for name in SETTING_ROWS:
        part = best_mixed if name == MIXED else table[table["basis"] == name]
        for budget in budgets:
            shots = part["circuit"].map(lambda c: _budget_value(budget, qubits[c]))
            killed = int((part["n_hat"] <= shots).sum())
            rows.append(
                {
                    "basis": name,
                    "budget": budget,
                    "killed": killed,
                    "killable": n_killable,
                    "share": killed / n_killable if n_killable else np.nan,
                }
            )
    return pd.DataFrame(rows)


def setting_catch_counts(results: pd.DataFrame, circuit: str,
                         label: str | None = None) -> pd.Series:
    """Count, for each setting of one circuit, the mutants it can kill (finite n_hat).

    With `label`, count only the mutants of that class. The index is the setting as
    one letter per wire, in the order of the results table.
    """
    _require(results, ["circuit", "mutant_id", "basis", "label", "n_qubits", "n_hat"])
    part = results[results["circuit"] == circuit]
    if part.empty:
        raise ValueError(f"no rows for circuit {circuit!r}")
    n_qubits = int(part["n_qubits"].iloc[0])
    caught = part.assign(caught=np.isfinite(_numeric(part["n_hat"])))
    if label is not None:
        caught = caught[caught["label"] == label]
    order = list(dict.fromkeys(part["basis"]))
    counts = caught.groupby("basis")["caught"].sum().reindex(order, fill_value=0)
    counts.index = [full_setting(s, n_qubits) for s in counts.index]
    counts.index.name = "setting"
    return counts.astype(int)


def best_settings(results: pd.DataFrame) -> pd.DataFrame:
    """Return the best mixed and the best same-letter setting of each circuit.

    best_mixed is the mixed setting that can kill the most mixed-basis-only mutants
    (finite n_hat). It is empty for a circuit with no such mutant. best_same is the
    Z, X or Y setting that can kill the most mutants. A tie goes to the setting that
    comes first: Z, X, Y for the same-letter ones, A to Z for the mixed ones.
    Settings are written with one letter per wire.
    """
    _require(results, ["circuit", "mutant_id", "basis", "label", "n_qubits", "n_hat"])
    rows = []
    for circuit in sorted(set(results["circuit"])):
        part = results[results["circuit"] == circuit]
        n_qubits = int(part["n_qubits"].iloc[0])
        n_mixed = part.loc[part["label"] == "mixed_basis_only", "mutant_id"].nunique()
        mixed_counts = setting_catch_counts(results, circuit, "mixed_basis_only")
        mixed_counts = mixed_counts[[is_mixed(s) for s in mixed_counts.index]]
        mixed_counts = mixed_counts.sort_index(kind="stable")
        same = setting_catch_counts(results, circuit)
        same = same[[not is_mixed(s) for s in same.index]]
        same = same.reindex([full_setting(b, n_qubits) for b in BASES]).dropna()
        row = {"circuit": circuit, "n_qubits": n_qubits, "mixed_only": n_mixed,
               "best_mixed": None, "best_mixed_caught": 0,
               "best_same": None, "best_same_killable": 0}
        if n_mixed and not mixed_counts.empty:
            row["best_mixed"] = str(mixed_counts.idxmax())
            row["best_mixed_caught"] = int(mixed_counts.max())
        if not same.empty:
            row["best_same"] = str(same.astype(int).idxmax())
            row["best_same_killable"] = int(same.max())
        rows.append(row)
    return pd.DataFrame(rows).set_index("circuit")


def best_mixed_setting(results: pd.DataFrame, mutant_id: str) -> str | None:
    """Return the mixed setting key with the smallest finite n_hat for one mutant.

    A tie goes to the setting that comes first from A to Z. None if no mixed setting
    has a finite n_hat.
    """
    _require(results, ["mutant_id", "basis", "n_hat"])
    part = results[results["mutant_id"] == mutant_id]
    part = part[_mixed_mask(part)].assign(n_hat=lambda d: _numeric(d["n_hat"]))
    part = part[np.isfinite(part["n_hat"])].sort_values(["n_hat", "basis"], kind="stable")
    return None if part.empty else str(part["basis"].iloc[0])


def false_kill_chance(alpha: float, n_tests: int) -> float:
    """Chance that at least one of n independent tests at level alpha falsely kills."""
    if not 0 < alpha < 1 or n_tests < 1:
        raise ValueError("need 0 < alpha < 1 and at least one test")
    return 1.0 - (1.0 - alpha) ** n_tests


def false_kill_table(qubits: Sequence[int], alpha: float) -> pd.DataFrame:
    """Chance of a false kill of an equivalent mutant when every setting is tested.

    One row for the three same-letter settings, then one per qubit count n with 3^n
    settings. The chance assumes independent tests and no correction.
    """
    rows = [{"settings": "Z, X, Y", "n_qubits": pd.NA, "n_tests": 3,
             "chance": false_kill_chance(alpha, 3)}]
    for n in sorted(set(int(q) for q in qubits)):
        rows.append({"settings": f"all 3^{n}", "n_qubits": n, "n_tests": 3 ** n,
                     "chance": false_kill_chance(alpha, 3 ** n)})
    return pd.DataFrame(rows).astype({"n_qubits": "Int64"})


def shot_cost_table(qubits: Mapping[str, int],
                    budgets: Sequence[str] = BUDGETS) -> pd.DataFrame:
    """Total shots per circuit when each of its 3^n settings gets the budget."""
    rows = []
    for circuit, n in sorted(qubits.items()):
        row = {"circuit": circuit, "n_qubits": int(n), "settings": 3 ** int(n)}
        for budget in budgets:
            row[budget] = int(3 ** int(n) * _budget_value(budget, int(n)))
        rows.append(row)
    return pd.DataFrame(rows).set_index("circuit")


def mutant_count_table(results: pd.DataFrame) -> pd.DataFrame:
    """Count mutants per circuit (rows) and label (columns)."""
    _require(results, ["circuit", "mutant_id", "label"])
    mutants = results[["circuit", "mutant_id", "label"]].drop_duplicates()
    counts = pd.crosstab(mutants["circuit"], mutants["label"])
    counts = counts.reindex(columns=list(LABELS), fill_value=0)
    counts.index.name = "circuit"
    counts.columns.name = None
    return counts
