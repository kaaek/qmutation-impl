"""Part 4: predict the shots a basis needs to kill a mutant."""

import math
from functools import cache

import numpy as np
from scipy.optimize import brentq
from scipy.stats import chi2, ncx2


def _check(p: np.ndarray, q: np.ndarray) -> None:
    """Raise ValueError if p and q differ in length or hold a negative entry."""
    if p.shape != q.shape:
        raise ValueError(f"p and q differ in shape: {p.shape} and {q.shape}")
    if (p < 0).any() or (q < 0).any():
        raise ValueError("p and q must not hold negative entries")


def delta(p: np.ndarray, q: np.ndarray) -> float:
    """Return the sum of (p - q)^2 / (p + q) over outcomes with p + q > 0."""
    _check(p, q)
    total = p + q
    mask = total > 0
    return float(np.sum((p[mask] - q[mask]) ** 2 / total[mask]))


def dof(p: np.ndarray, q: np.ndarray) -> int:
    """Return the number of outcomes with p + q > 0, minus one."""
    _check(p, q)
    return int(np.count_nonzero(p + q > 0)) - 1


@cache
def lambda_star(nu: int, alpha: float = 0.05, power: float = 0.95) -> float:
    """Return the noncentrality at which the chi-square test has the given power."""
    if nu < 1:
        raise ValueError(f"nu must be at least 1, got {nu}")
    critical = chi2.ppf(1 - alpha, nu)

    def gap(lam: float) -> float:
        return float(ncx2.sf(critical, nu, lam)) - power

    high = 10.0
    while gap(high) < 0:
        high *= 2
    return float(brentq(gap, 0.0, high))


def n_hat(p: np.ndarray, q: np.ndarray, tol: float = 1e-9) -> float:
    """Return the predicted shots, or math.inf when delta is at most tol."""
    d = delta(p, q)
    if d <= tol:
        return math.inf
    return lambda_star(dof(p, q)) / d
