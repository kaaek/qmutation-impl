import numpy as np
import pytest

from qmutation.circuits import Circuit, Gate
from qmutation.simulate import probabilities, statevector


def _circuit(n: int, *gates: Gate) -> Circuit:
    return Circuit("t", n, gates)


def _gate(name: str, *wires: int) -> Gate:
    return Gate(name, wires)


def test_h_maps_plus_to_zero() -> None:
    plus = _circuit(1, _gate("H", 0))
    np.testing.assert_allclose(probabilities(plus, "X"), [1, 0], atol=1e-12)


def test_y_basis_reads_plus_i_as_zero() -> None:
    plus_i = _circuit(1, _gate("H", 0), _gate("S", 0))
    np.testing.assert_allclose(probabilities(plus_i, "Y"), [1, 0], atol=1e-12)


def test_y_basis_reads_minus_i_as_one() -> None:
    # S applied three times is S-dagger, so H then S^3 gives |-i>.
    minus_i = _circuit(1, _gate("H", 0), *[_gate("S", 0)] * 3)
    np.testing.assert_allclose(probabilities(minus_i, "Y"), [0, 1], atol=1e-12)


def test_h_then_s_dagger_is_not_a_y_measurement() -> None:
    # Wrong order: H first, S-dagger second. It must not map |+i> to |0>.
    wrong = _circuit(
        1, _gate("H", 0), _gate("S", 0), _gate("H", 0), *[_gate("S", 0)] * 3
    )
    np.testing.assert_allclose(probabilities(wrong, "Z"), [0.5, 0.5], atol=1e-12)


def test_qubit_order_wire_zero_is_leftmost() -> None:
    flip = _circuit(2, _gate("X", 0))
    np.testing.assert_allclose(probabilities(flip, "Z"), [0, 0, 1, 0], atol=1e-12)


def test_statevector_of_bell() -> None:
    bell = _circuit(2, _gate("H", 0), _gate("CNOT", 0, 1))
    r = 1 / np.sqrt(2)
    np.testing.assert_allclose(statevector(bell), [r, 0, 0, r], atol=1e-12)


def test_statevector_phase_of_mutant_a() -> None:
    mutant = _circuit(2, _gate("H", 0), _gate("S", 0), _gate("CNOT", 0, 1))
    r = 1 / np.sqrt(2)
    np.testing.assert_allclose(statevector(mutant), [r, 0, 0, 1j * r], atol=1e-12)


def test_unknown_basis() -> None:
    with pytest.raises(ValueError):
        probabilities(_circuit(1, _gate("H", 0)), "W")  # type: ignore[arg-type]


def test_empty_circuit_is_zero_state() -> None:
    np.testing.assert_allclose(probabilities(_circuit(2), "Z"), [1, 0, 0, 0])


def test_outputs_are_distributions() -> None:
    circuit = _circuit(3, _gate("H", 0), _gate("CNOT", 0, 1), Gate("Rz", (2,), (0.3,)))
    for basis in ("Z", "X", "Y"):
        p = probabilities(circuit, basis)  # type: ignore[arg-type]
        assert p.shape == (8,)
        assert (p >= -1e-12).all()
        assert abs(p.sum() - 1) < 1e-9
