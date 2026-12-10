import dataclasses

import pytest

from qmutation.circuits import Circuit, Gate


def test_valid_circuit() -> None:
    circuit = Circuit("c", 2, (Gate("H", (0,)), Gate("CNOT", (0, 1))))
    assert circuit.n_qubits == 2
    assert circuit.gates[1].wires == (0, 1)


def test_circuit_is_immutable() -> None:
    circuit = Circuit("c", 1, (Gate("H", (0,)),))
    with pytest.raises(dataclasses.FrozenInstanceError):
        circuit.name = "d"  # type: ignore[misc]


def test_unknown_gate_name() -> None:
    with pytest.raises(ValueError):
        Gate("Foo", (0,))


def test_repeated_wire() -> None:
    with pytest.raises(ValueError):
        Gate("CNOT", (0, 0))


def test_wrong_wire_count() -> None:
    with pytest.raises(ValueError):
        Gate("H", (0, 1))


def test_wrong_param_count() -> None:
    with pytest.raises(ValueError):
        Gate("Rz", (0,))
    with pytest.raises(ValueError):
        Gate("H", (0,), (0.1,))


def test_wire_out_of_range() -> None:
    with pytest.raises(ValueError):
        Circuit("c", 2, (Gate("H", (2,)),))
    with pytest.raises(ValueError):
        Circuit("c", 2, (Gate("H", (-1,)),))


def test_needs_a_qubit() -> None:
    with pytest.raises(ValueError):
        Circuit("c", 0, ())
