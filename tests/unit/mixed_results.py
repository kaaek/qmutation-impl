"""A small results table of bell-phase mutants in all 9 settings, built with NumPy.

The distributions come from hand-written state vectors and per-wire basis changes,
not from the simulator, so the tests check the analysis against an independent path.
"""

import io
from itertools import product

import numpy as np
import pandas as pd

from qmutation.analysis import regime
from qmutation.circuits import all_settings
from qmutation.predictor import dof, lambda_star

R = 1 / np.sqrt(2)
ORIGINAL = np.array([R, 0, 0, 1j * R])  # (|00> + i|11>)/sqrt2
STATES = {
    "bell_phase/flip_angle/g3": ("mixed_basis_only", np.array([R, 0, 0, -1j * R])),
    "bell_phase/insert/after2-q1/X": ("z_killable", np.array([0, R, 1j * R, 0])),
    "bell_phase/delete/g3": ("z_blind", np.array([R, 0, 0, R])),
    "bell_phase/insert/after3-q0/Z": ("equivalent", np.array([R, 0, 0, 1j * R])),
}
MIXED_ONLY, KILLABLE, BLIND, EQUIVALENT = STATES
H = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
S_DAGGER = np.diag([1, -1j])
CHANGE = {"Z": np.eye(2), "X": H, "Y": H @ S_DAGGER}


def distribution(state: np.ndarray, setting: str) -> np.ndarray:
    """Outcome probabilities of a 2-qubit state; wire 0 is the left factor."""
    letters = setting * 2 if len(setting) == 1 else setting
    turn = np.kron(CHANGE[letters[0]], CHANGE[letters[1]])
    return np.abs(turn @ state) ** 2


def _delta(p: np.ndarray, q: np.ndarray) -> float:
    both = p + q > 0
    return float(np.sum((p[both] - q[both]) ** 2 / (p[both] + q[both])))


def mixed_results() -> pd.DataFrame:
    """Return the table as read back from a results.csv file.

    n_star is the grid point just above n_hat, and is never censored.
    """
    rows = []
    for mutant_id, (label, state) in STATES.items():
        infidelity = 1 - abs(np.vdot(ORIGINAL, state)) ** 2
        for setting in all_settings(2):
            p, q = distribution(ORIGINAL, setting), distribution(state, setting)
            p, q = np.round(p, 12), np.round(q, 12)
            d = _delta(p, q)
            row = {
                "run_id": "test", "circuit": "bell_phase", "n_qubits": 2,
                "mutant_id": mutant_id, "operator": "insert", "family": "phase",
                "basis": setting, "label": label, "infidelity": round(infidelity, 12),
                "delta": d, "nu": "", "n_hat": "", "regime": "", "n_star": "",
                "censor": "", "kill_rate_at_n_star": "", "seed_entropy": "1",
                "counts_key": f"{mutant_id}|{setting}",
            }
            if label != "equivalent" and d <= 1e-9:
                row.update(n_hat="never", n_star="never")
            elif label != "equivalent":
                nu = dof(p, q)
                n_hat = lambda_star(nu) / d
                row.update(nu=nu, n_hat=n_hat, regime=regime(p, q, n_hat),
                           n_star=int(np.ceil(n_hat)), censor="none",
                           kill_rate_at_n_star=0.96)
            rows.append(row)
    return pd.read_csv(io.StringIO(pd.DataFrame(rows).to_csv(index=False)))


def mixed_kill_rates(results: pd.DataFrame) -> pd.DataFrame:
    """A logistic kill-rate curve for every sampled cell, 0.95 at its n_star."""
    grid = np.unique(np.round(np.logspace(1, 4, 31)).astype(int))
    rows = []
    sampled = results[results["regime"].notna()]
    for cell, n in product(sampled.itertuples(), grid):
        mid = float(cell.n_star) / 2.42
        rows.append({"circuit": cell.circuit, "mutant_id": cell.mutant_id,
                     "basis": cell.basis, "n": int(n),
                     "kill_rate": 1 / (1 + np.exp(-(np.log(n) - np.log(mid)) / 0.3))})
    return pd.DataFrame(rows)
