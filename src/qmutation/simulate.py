"""Exact simulation. This is the only module that imports PennyLane."""

import numpy as np
import pennylane as qml

from qmutation.circuits import Circuit, Gate, Setting, full_setting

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


def _apply_basis_change(setting: Setting, n_qubits: int) -> None:
    """Queue the gates that map each wire's basis onto Z, in time order.

    `setting` is one letter for all wires, or one letter per wire with wire 0 first.
    """
    letters = full_setting(setting, n_qubits)
    for wire, basis in enumerate(letters):
        if basis == "Y":
            qml.adjoint(qml.S(wires=wire))
        if basis in ("X", "Y"):
            qml.Hadamard(wires=wire)


def probabilities(circuit: Circuit, setting: Setting) -> np.ndarray:
    """Return the exact probabilities of all outcomes when we measure in `setting`.

    `setting` is "Z", "X" or "Y" for the same basis on every wire, or one letter per
    wire, wire 0 first (for example "XY"). The array has length 2^n and is ordered
    00...0 to 11...1, wire 0 leftmost.
    """
    full_setting(setting, circuit.n_qubits)  # raise ValueError before building the device
    device = qml.device("default.qubit", wires=circuit.n_qubits)

    @qml.qnode(device)
    def run() -> qml.measurements.ProbabilityMP:
        for gate in circuit.gates:
            _apply(gate)
        _apply_basis_change(setting, circuit.n_qubits)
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
