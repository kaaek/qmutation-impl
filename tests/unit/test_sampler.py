import numpy as np
import pytest

from qmutation.sampler import make_grid, run_sampler

SEED = np.random.SeedSequence(123)
UNIFORM = np.full(4, 0.25)


def test_grid() -> None:
    grid = make_grid()
    assert grid[0] == 10 and grid[-1] == 10_000
    assert (np.diff(grid) > 0).all()
    assert len(grid) == 31


def test_same_seed_same_counts() -> None:
    p, q = np.array([0.5, 0, 0, 0.5]), UNIFORM
    a = run_sampler(p, q, make_grid(10, 100), SEED, runs=20)
    b = run_sampler(p, q, make_grid(10, 100), SEED, runs=20)
    assert a.counts.dtype == np.uint32
    assert a.counts.shape == (len(a.grid), 2, 20, 4)
    assert (a.counts == b.counts).all()
    assert (a.kill_rate == b.kill_rate).all()


def test_different_seeds_differ() -> None:
    p, q = np.array([0.5, 0, 0, 0.5]), UNIFORM
    a = run_sampler(p, q, make_grid(10, 100), np.random.SeedSequence(1), runs=20)
    b = run_sampler(p, q, make_grid(10, 100), np.random.SeedSequence(2), runs=20)
    assert (a.counts != b.counts).any()


def test_equal_distributions_kill_near_alpha() -> None:
    result = run_sampler(UNIFORM, UNIFORM, np.array([200]), SEED, runs=4000)
    assert result.kill_rate[0] == pytest.approx(0.05, abs=0.02)
    assert result.n_star is None and result.censor == "right"


def test_censor_left() -> None:
    p, q = np.array([1.0, 0]), np.array([0, 1.0])
    result = run_sampler(p, q, make_grid(10, 100), SEED, runs=20)
    assert result.n_star == 10 and result.censor == "left"


def test_censor_none() -> None:
    result = run_sampler(np.array([0.5, 0, 0, 0.5]), UNIFORM, make_grid(1, 1000), SEED)
    assert result.censor == "none" and result.n_star is not None


def test_single_column_never_rejects() -> None:
    one = np.array([1.0, 0])
    assert run_sampler(one, one, np.array([50]), SEED, runs=10).kill_rate[0] == 0


def test_bad_input() -> None:
    with pytest.raises(ValueError):
        run_sampler(np.array([0.7, 0.7]), UNIFORM[:2], np.array([10]), SEED)
    with pytest.raises(ValueError):
        run_sampler(UNIFORM, UNIFORM, np.array([10, 10]), SEED)
