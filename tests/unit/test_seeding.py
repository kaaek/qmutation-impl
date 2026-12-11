import numpy as np

from qmutation.seeding import seed_for


def _draw(seed: np.random.SeedSequence) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 2**32, 4)


def test_same_inputs_same_seed() -> None:
    a = seed_for(7, "bell/insert/after1-q0/S", "X")
    b = seed_for(7, "bell/insert/after1-q0/S", "X")
    assert (_draw(a) == _draw(b)).all()


def test_cells_differ() -> None:
    base = _draw(seed_for(7, "bell/insert/after1-q0/S", "X"))
    assert (base != _draw(seed_for(7, "bell/insert/after1-q0/S", "Y"))).any()
    assert (base != _draw(seed_for(7, "bell/replace/g1/Z", "X"))).any()
    assert (base != _draw(seed_for(8, "bell/insert/after1-q0/S", "X"))).any()


def test_entropy_is_stable() -> None:
    # Fixed crc32 values: the entropy never changes between runs.
    assert seed_for(1, "a", "Z").entropy == [1, 3904355907, 1505515367]
