"""Golden tests: Bell n-hat and sampled n* from docs/architecture.md."""

import math

import numpy as np
import pytest

from qmutation.predictor import delta, dof, n_hat
from qmutation.sampler import make_grid, run_sampler
from qmutation.seeding import seed_for

BELL_Z = np.array([0.5, 0, 0, 0.5])
BELL_X = BELL_Z
BELL_Y = np.array([0, 0.5, 0.5, 0])
UNIFORM = np.full(4, 0.25)
B_Z = np.array([1.0, 0, 0, 0])

# (mutant id, basis, p, q, nu, n-hat)
CASES = [
    ("bell/insert/after1-q0/S", "X", BELL_X, UNIFORM, 3, 25.75),
    ("bell/insert/after1-q0/S", "Y", BELL_Y, UNIFORM, 3, 25.75),
    ("bell/replace/g1/Z", "Z", BELL_Z, B_Z, 1, 19.49),
    ("bell/replace/g1/Z", "X", BELL_X, UNIFORM, 3, 25.75),
]


@pytest.mark.parametrize(("_id", "_basis", "p", "q", "nu", "expected"), CASES)
def test_bell_n_hat(_id: str, _basis: str, p: np.ndarray, q: np.ndarray, nu: int, expected: float) -> None:
    assert delta(p, q) == pytest.approx(2 / 3, abs=1e-3)
    assert dof(p, q) == nu
    assert n_hat(p, q) == pytest.approx(expected, abs=0.005)


def test_bell_a_in_z_is_never() -> None:
    assert n_hat(BELL_Z, BELL_Z) == math.inf


@pytest.mark.parametrize(("mutant_id", "basis", "p", "q", "_nu", "_expected"), CASES)
def test_bell_n_star_near_n_hat(
    mutant_id: str, basis: str, p: np.ndarray, q: np.ndarray, _nu: int, _expected: float
) -> None:
    result = run_sampler(p, q, make_grid(1, 1000), seed_for(2026, mutant_id, basis))  # type: ignore[arg-type]
    assert result.n_star is not None
    assert 0.5 <= result.n_star / n_hat(p, q) <= 2
    index = int(np.flatnonzero(result.grid == result.n_star)[0])
    assert result.kill_rate[index] >= 0.95
