import math

import numpy as np
import pytest

from qmutation.predictor import dof, delta, lambda_star, n_hat

UNIFORM = np.full(4, 0.25)


def test_delta_zero_for_equal() -> None:
    assert delta(UNIFORM, UNIFORM) == 0


def test_delta_symmetric_and_bounded() -> None:
    rng = np.random.default_rng(1)
    for _ in range(20):
        p, q = rng.dirichlet(np.ones(5)), rng.dirichlet(np.ones(5))
        assert delta(p, q) == pytest.approx(delta(q, p))
        assert 0 <= delta(p, q) <= 2


def test_delta_two_for_disjoint() -> None:
    assert delta(np.array([1.0, 0, 0]), np.array([0, 0, 1.0])) == pytest.approx(2)


def test_dof_counts_support() -> None:
    assert dof(np.array([0.5, 0, 0, 0.5]), UNIFORM) == 3
    assert dof(np.array([1.0, 0, 0, 0]), np.array([0.5, 0.5, 0, 0])) == 1


@pytest.mark.parametrize(("nu", "expected"), [(1, 12.99), (3, 17.17), (7, 21.84)])
def test_lambda_star(nu: int, expected: float) -> None:
    assert lambda_star(nu) == pytest.approx(expected, abs=0.005)


def test_bad_input() -> None:
    with pytest.raises(ValueError):
        delta(UNIFORM, np.ones(3) / 3)
    with pytest.raises(ValueError):
        delta(np.array([1.5, -0.5]), np.array([0.5, 0.5]))
    with pytest.raises(ValueError):
        lambda_star(0)


def test_n_hat_never_under_tolerance() -> None:
    q = UNIFORM + np.array([5e-11, -5e-11, 0, 0])
    assert n_hat(UNIFORM, UNIFORM) == math.inf
    assert n_hat(UNIFORM, q) == math.inf
    assert math.isfinite(n_hat(UNIFORM, UNIFORM + np.array([1e-4, -1e-4, 0, 0])))
