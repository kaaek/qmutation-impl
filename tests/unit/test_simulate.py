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


@pytest.mark.parametrize("name", ["bell", "ghz3", "qft3", "cluster4"])
@pytest.mark.parametrize("letter", ["Z", "X", "Y"])
def test_same_letter_string_matches_the_letter(name: str, letter: str) -> None:
    from qmutation.benchmarks import get_benchmark

    circuit = get_benchmark(name)
    np.testing.assert_array_equal(
        probabilities(circuit, letter * circuit.n_qubits), probabilities(circuit, letter)
    )


def test_per_wire_setting_changes_only_its_wire() -> None:
    # |+> on wire 0 and |+i> on wire 1: X on wire 0 and Y on wire 1 read 00 for sure.
    state = _circuit(2, _gate("H", 0), _gate("H", 1), _gate("S", 1))
    np.testing.assert_allclose(probabilities(state, "XY"), [1, 0, 0, 0], atol=1e-12)
    # Swapping the letters reads a uniform distribution.
    np.testing.assert_allclose(probabilities(state, "YX"), np.full(4, 0.25), atol=1e-12)
    # Z on wire 0 sees a fair coin, Y on wire 1 still reads 0.
    np.testing.assert_allclose(probabilities(state, "ZY"), [0.5, 0, 0.5, 0], atol=1e-12)


def test_per_wire_setting_on_three_wires_follows_wire_order() -> None:
    # X on wire 2 only: |0>|0>|+>. The setting ZZX reads 000; XZZ reads 0 or 1 on wire 0.
    state = _circuit(3, _gate("H", 2))
    np.testing.assert_allclose(probabilities(state, "ZZX")[0], 1, atol=1e-12)
    np.testing.assert_allclose(probabilities(state, "XZZ")[[0, 1, 4, 5]], 0.25, atol=1e-12)


def test_bell_phase_pair_differs_only_in_mixed_settings() -> None:
    original = _circuit(2, _gate("H", 0), _gate("CNOT", 0, 1), Gate("Rz", (1,), (np.pi / 2,)))
    mutant = _circuit(2, _gate("H", 0), _gate("CNOT", 0, 1), Gate("Rz", (1,), (-np.pi / 2,)))
    for setting in ("Z", "X", "Y"):
        np.testing.assert_allclose(probabilities(original, setting),
                                   probabilities(mutant, setting), atol=1e-12)
    p, q = probabilities(original, "XY"), probabilities(mutant, "XY")
    assert np.all((p > 1e-12) != (q > 1e-12))  # disjoint supports


@pytest.mark.parametrize("bad", ["XYZ", "X Y", "", "xy", "W"])
def test_bad_setting_is_rejected(bad: str) -> None:
    with pytest.raises(ValueError):
        probabilities(_circuit(2, _gate("H", 0)), bad)
