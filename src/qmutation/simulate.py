"""Exact simulation. This is the only module that imports PennyLane."""

import numpy as np
import pennylane as qml

from qmutation.circuits import Basis, Circuit, Gate

_TOL = 1e-9

_OPERATIONS = {
    "H": qml.Hadamard,
    "X": qml.PauliX,
    "Y": qml.PauliY,
    "Z": qml.PauliZ,
    "S": qml.S,
    "T": qml.T,
    "Rz": qml.RZ,
    "CNOT": qml.CNOT,
    "CZ": qml.CZ,
    "CPhase": qml.ControlledPhaseShift,
    "SWAP": qml.SWAP,
    "Toffoli": qml.Toffoli,
}


def _apply(gate: Gate) -> None:
    """Queue one gate on the active PennyLane tape."""
    _OPERATIONS[gate.name](*gate.params, wires=list(gate.wires))


def _apply_basis_change(basis: Basis, n_qubits: int) -> None:
    """Queue the gates that map `basis` onto Z, in time order."""
    if basis not in ("Z", "X", "Y"):
        raise ValueError(f"unknown basis: {basis!r}")
    for wire in range(n_qubits):
        if basis == "Y":
            qml.adjoint(qml.S(wires=wire))
        if basis in ("X", "Y"):
            qml.Hadamard(wires=wire)


def probabilities(circuit: Circuit, basis: Basis) -> np.ndarray:
    """Return the exact probabilities of all outcomes when we measure in `basis`.

    The array has length 2^n and is ordered 00...0 to 11...1, wire 0 leftmost.
    """
    device = qml.device("default.qubit", wires=circuit.n_qubits)

    @qml.qnode(device)
    def run() -> qml.measurements.ProbabilityMP:
        for gate in circuit.gates:
            _apply(gate)
        _apply_basis_change(basis, circuit.n_qubits)
        return qml.probs(wires=range(circuit.n_qubits))

    probs = np.asarray(run(), dtype=float)
    if abs(probs.sum() - 1.0) > _TOL:
        raise RuntimeError(f"probabilities sum to {probs.sum()}, not 1")
    return probs


def statevector(circuit: Circuit) -> np.ndarray:
    """Return the complex state of the circuit, with no basis change."""
    device = qml.device("default.qubit", wires=circuit.n_qubits)

    @qml.qnode(device)
    def run() -> qml.measurements.StateMP:
        for gate in circuit.gates:
            _apply(gate)
        return qml.state()

    state = np.asarray(run(), dtype=complex)
    if abs(np.vdot(state, state).real - 1.0) > _TOL:
        raise RuntimeError("state vector is not normalised")
    return state
