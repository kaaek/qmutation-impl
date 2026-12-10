"""A small results table of Bell mutants, built from exact distributions by hand."""

import io

import numpy as np
import pandas as pd

LAMBDA = {1: 12.99, 3: 17.17}  # lambda*(nu), from the design
UNIFORM = np.full(4, 0.25)
BELL = {
    "Z": np.array([0.5, 0, 0, 0.5]),
    "X": np.array([0.5, 0, 0, 0.5]),
    "Y": np.array([0, 0.5, 0.5, 0]),
}
A = "bell/insert/after1-q0/S"
B = "bell/replace/g1/Z"
D = "bell/insert/after2-q1/X"
E = "bell/insert/after0-q0/Z"

# mutant id -> label, q per basis, (n_star, censor) per basis. None: sampler did not run.
MUTANTS = {
    A: ("z_blind", {"Z": BELL["Z"], "X": UNIFORM, "Y": UNIFORM},
        {"X": (19, "none"), "Y": (20, "none")}),
    B: ("z_killable", {"Z": np.array([1.0, 0, 0, 0]), "X": UNIFORM, "Y": UNIFORM},
        {"Z": (13, "none"), "X": (19, "none"), "Y": (20, "none")}),
    D: ("z_killable", {"Z": BELL["Y"], "X": BELL["X"], "Y": BELL["Z"]},
        {"Z": (10, "left"), "Y": ("never", "right")}),
    E: ("equivalent", BELL, {}),
}


def _delta(p: np.ndarray, q: np.ndarray) -> float:
    both = p + q > 0
    return float(np.sum((p[both] - q[both]) ** 2 / (p[both] + q[both])))


def _regime(p: np.ndarray, q: np.ndarray, n_hat: float) -> str:
    if not np.any((p > 0) & (q > 0)):
        return "disjoint"
    pooled = (p + q)[p + q > 0]
    return "regular" if np.all(n_hat * pooled / 2 >= 5) else "sparse"


def bell_results(mutants: tuple[str, ...] = (A, B, D, E)) -> pd.DataFrame:
    """Return the table as read back from a results.csv file."""
    rows = []
    for mutant_id in mutants:
        label, q_by_basis, sampled = MUTANTS[mutant_id]
        for basis, p in BELL.items():
            q = q_by_basis[basis]
            d = _delta(p, q)
            row = {
                "run_id": "test", "circuit": "bell", "n_qubits": 2, "mutant_id": mutant_id,
                "operator": "insert", "family": "muskit", "basis": basis, "label": label,
                "infidelity": 0.0 if label == "equivalent" else 0.5,
                "delta": d, "nu": "", "n_hat": "", "regime": "", "n_star": "", "censor": "",
                "kill_rate_at_n_star": "", "seed_entropy": "1", "counts_key": f"{mutant_id}|{basis}",
            }
            if label != "equivalent" and d <= 1e-9:
                row.update(n_hat="never", n_star="never")
            elif label != "equivalent":
                nu = int(np.count_nonzero(p + q > 0)) - 1
                n_hat = LAMBDA[nu] / d
                n_star, censor = sampled[basis]
                row.update(
                    nu=nu, n_hat=n_hat, regime=_regime(p, q, n_hat),
                    n_star=n_star, censor=censor,
                    kill_rate_at_n_star="" if n_star == "never" else 0.96,
                )
            rows.append(row)
    return pd.read_csv(io.StringIO(pd.DataFrame(rows).to_csv(index=False)))


def bell_kill_rates() -> pd.DataFrame:
    """Kill rate curves of Bell mutant A on a log grid, as a logistic in log n."""
    grid = np.unique(np.round(np.logspace(1, 4, 31)).astype(int))
    centre = {"Z": None, "X": 19.0 / 2.42, "Y": 20.0 / 2.42}  # rate is 0.95 at n* = 19 and 20
    rows = []
    for basis, mid in centre.items():
        for n in grid:
            rate = 0.05 if mid is None else 1 / (1 + np.exp(-(np.log(n) - np.log(mid)) / 0.3))
            rows.append({"circuit": "bell", "mutant_id": A, "basis": basis, "n": n, "kill_rate": rate})
    return pd.DataFrame(rows)
