"""Part 5: seeded chi-square runs and the measured shots to kill, n*."""

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.stats import chi2


@dataclass(frozen=True)
class SampleResult:
    grid: np.ndarray  # shot counts tried
    kill_rate: np.ndarray  # one rate per grid point
    n_star: int | None  # None: no grid point reached the target
    censor: Literal["none", "left", "right"]
    counts: np.ndarray  # uint32, shape (len(grid), 2, runs, k)


def make_grid(lo: int = 10, hi: int = 10_000, per_decade: int = 10) -> np.ndarray:
    """Return a log-spaced grid of unique integer shot counts from lo to hi."""
    if not 1 <= lo < hi:
        raise ValueError(f"need 1 <= lo < hi, got lo={lo}, hi={hi}")
    if per_decade < 1:
        raise ValueError(f"per_decade must be at least 1, got {per_decade}")
    points = round(np.log10(hi / lo) * per_decade) + 1
    return np.unique(np.rint(np.geomspace(lo, hi, points)).astype(np.int64))


def _check_distribution(name: str, x: np.ndarray) -> None:
    if x.ndim != 1 or (x < 0).any() or not np.isclose(x.sum(), 1.0, atol=1e-9):
        raise ValueError(f"{name} is not a distribution")


def _rejects(a: np.ndarray, b: np.ndarray, alpha: float) -> np.ndarray:
    """Two-sample chi-square test of homogeneity for each run.

    a and b have shape (runs, k). Returns one boolean per run.
    """
    pooled = a + b
    used = pooled > 0
    columns = used.sum(axis=1)
    safe = np.where(used, pooled, 1)
    stat = np.where(used, (a - b) ** 2 / safe, 0.0).sum(axis=1)
    df = np.maximum(columns - 1, 1)
    return (columns >= 2) & (stat > chi2.ppf(1 - alpha, df))


def run_sampler(
    p: np.ndarray,
    q: np.ndarray,
    grid: np.ndarray,
    seed: np.random.SeedSequence,
    runs: int = 200,
    alpha: float = 0.05,
    target: float = 0.95,
) -> SampleResult:
    """Draw counts at each grid point, test them, and find n*."""
    _check_distribution("p", p)
    _check_distribution("q", q)
    if p.shape != q.shape:
        raise ValueError(f"p and q differ in shape: {p.shape} and {q.shape}")
    if grid.ndim != 1 or grid.size == 0 or (np.diff(grid) <= 0).any() or grid[0] < 1:
        raise ValueError("grid must be a non-empty, increasing array of positive integers")

    rng = np.random.default_rng(seed)
    p, q = p / p.sum(), q / q.sum()
    counts = np.empty((grid.size, 2, runs, p.size), dtype=np.uint32)
    kill_rate = np.empty(grid.size)
    for i, n in enumerate(grid):
        counts[i, 0] = rng.multinomial(int(n), p, size=runs)
        counts[i, 1] = rng.multinomial(int(n), q, size=runs)
        a, b = counts[i, 0].astype(np.int64), counts[i, 1].astype(np.int64)
        kill_rate[i] = _rejects(a, b, alpha).mean()

    reached = np.flatnonzero(kill_rate >= target - 1e-12)
    if reached.size == 0:
        return SampleResult(grid, kill_rate, None, "right", counts)
    first = int(reached[0])
    return SampleResult(
        grid, kill_rate, int(grid[first]), "left" if first == 0 else "none", counts
    )
