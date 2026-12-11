"""Part 6: tables and statistics from the results table. Every function is pure."""

from collections.abc import Mapping, Sequence
from typing import Literal

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

LABELS = ("equivalent", "z_killable", "z_blind", "mixed_basis_only")
REGIMES = ("regular", "sparse", "disjoint")
BASES = ("Z", "X", "Y")
BAND = (0.5, 2.0)
MIN_EXPECTED_COUNT = 5.0
QUBIT_BUDGET = "2^(n+1)"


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


def budget_sufficiency(
    results: pd.DataFrame,
    qubits: Mapping[str, int],
    budgets: Sequence[str] = ("100", "2^(n+1)", "1e4", "1e5"),
) -> pd.DataFrame:
    """Count the killable mutants each basis kills within each budget.

    A mutant is killable if n_hat is finite in at least one basis.
    Returns one row per basis and budget: basis, budget, killed, killable, share.
    """
    _require(results, ["circuit", "mutant_id", "basis", "n_hat"])
    table = results.assign(n_hat=_numeric(results["n_hat"]))
    killable = table.groupby(["circuit", "mutant_id"])["n_hat"].transform(
        lambda col: np.isfinite(col).any()
    )
    table = table[killable.astype(bool)]
    unknown = sorted(set(table["circuit"]) - set(qubits))
    if unknown:
        raise ValueError(f"no qubit count for: {', '.join(unknown)}")
    n_killable = table[["circuit", "mutant_id"]].drop_duplicates().shape[0]
    rows = []
    for basis in BASES:
        in_basis = table[table["basis"] == basis]
        for budget in budgets:
            shots = in_basis["circuit"].map(lambda c: _budget_value(budget, qubits[c]))
            killed = int((in_basis["n_hat"] <= shots).sum())
            rows.append(
                {
                    "basis": basis,
                    "budget": budget,
                    "killed": killed,
                    "killable": n_killable,
                    "share": killed / n_killable if n_killable else np.nan,
                }
            )
    return pd.DataFrame(rows)


def mutant_count_table(results: pd.DataFrame) -> pd.DataFrame:
    """Count mutants per circuit (rows) and label (columns)."""
    _require(results, ["circuit", "mutant_id", "label"])
    mutants = results[["circuit", "mutant_id", "label"]].drop_duplicates()
    counts = pd.crosstab(mutants["circuit"], mutants["label"])
    counts = counts.reindex(columns=list(LABELS), fill_value=0)
    counts.index.name = "circuit"
    counts.columns.name = None
    return counts
