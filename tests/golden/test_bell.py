"""Golden tests: the Bell numbers from docs/architecture.md."""

import numpy as np
import pytest

from qmutation.benchmarks import get_benchmark
from qmutation.circuits import Circuit, Gate
from qmutation.simulate import probabilities

UNIFORM = [0.25, 0.25, 0.25, 0.25]

BELL = get_benchmark("bell")
# Mutant A: insert S on wire 0 after the H.
MUTANT_A = Circuit("bell_a", 2, (Gate("H", (0,)), Gate("S", (0,)), Gate("CNOT", (0, 1))))
# Mutant B: replace the H by a Z.
MUTANT_B = Circuit("bell_b", 2, (Gate("Z", (0,)), Gate("CNOT", (0, 1))))


@pytest.mark.parametrize(
    ("circuit", "basis", "expected"),
    [
        (BELL, "Z", [0.5, 0, 0, 0.5]),
        (BELL, "X", [0.5, 0, 0, 0.5]),
        (BELL, "Y", [0, 0.5, 0.5, 0]),
        (MUTANT_A, "Z", [0.5, 0, 0, 0.5]),
        (MUTANT_A, "X", UNIFORM),
        (MUTANT_A, "Y", UNIFORM),
        (MUTANT_B, "Z", [1, 0, 0, 0]),
        (MUTANT_B, "X", UNIFORM),
        (MUTANT_B, "Y", UNIFORM),
    ],
)
def test_bell_distributions(circuit: Circuit, basis: str, expected: list[float]) -> None:
    np.testing.assert_allclose(probabilities(circuit, basis), expected, atol=1e-9)  # type: ignore[arg-type]
