"""The ten benchmark circuits, as gate lists on the all-zero input."""

import math

from qmutation.circuits import Circuit, Gate


def _g(name: str, *wires: int, params: tuple[float, ...] = ()) -> Gate:
    return Gate(name, wires, params)


def _bell() -> Circuit:
    return Circuit("bell", 2, (_g("H", 0), _g("CNOT", 0, 1)))


def _ghz3() -> Circuit:
    return Circuit("ghz3", 3, (_g("H", 0), _g("CNOT", 0, 1), _g("CNOT", 1, 2)))


def _qft3() -> Circuit:
    """QFT on 3 qubits, applied to |100>. We prepare that input with X on wire 0."""
    gates = (
        _g("X", 0),
        _g("H", 0),
        _g("CPhase", 1, 0, params=(math.pi / 2,)),
        _g("CPhase", 2, 0, params=(math.pi / 4,)),
        _g("H", 1),
        _g("CPhase", 2, 1, params=(math.pi / 2,)),
        _g("H", 2),
        _g("SWAP", 0, 2),
    )
    return Circuit("qft3", 3, gates)


def _grover2() -> Circuit:
    """One Grover round on 2 qubits. The marked item is 11, and the output is 11."""
    gates = (
        _g("H", 0),
        _g("H", 1),
        _g("CZ", 0, 1),
        _g("H", 0),
        _g("H", 1),
        _g("X", 0),
        _g("X", 1),
        _g("CZ", 0, 1),
        _g("X", 0),
        _g("X", 1),
        _g("H", 0),
        _g("H", 1),
    )
    return Circuit("grover2", 2, gates)


def _dj3() -> Circuit:
    """Deutsch-Jozsa with two input wires and one ancilla. The oracle is x0 XOR x1."""
    gates = (
        _g("X", 2),
        _g("H", 0),
        _g("H", 1),
        _g("H", 2),
        _g("CNOT", 0, 2),
        _g("CNOT", 1, 2),
        _g("H", 0),
        _g("H", 1),
    )
    return Circuit("dj3", 3, gates)


def _adder2() -> Circuit:
    """Add a = 3 (wires 0, 1) to b = 1 (wires 2, 3) modulo 4. The sum lands on wires 2, 3.

    Wire 0 and wire 2 hold the low bits. Wire 4 is the carry ancilla.
    """
    gates = (
        _g("X", 0),
        _g("X", 1),
        _g("X", 2),
        _g("Toffoli", 0, 2, 4),
        _g("CNOT", 0, 2),
        _g("CNOT", 1, 3),
        _g("CNOT", 4, 3),
    )
    return Circuit("adder2", 5, gates)


def _teleport() -> Circuit:
    """Teleport a state from wire 0 to wire 2. Corrections are controlled gates, not measurements."""
    gates = (
        _g("H", 0),
        _g("T", 0),
        _g("H", 1),
        _g("CNOT", 1, 2),
        _g("CNOT", 0, 1),
        _g("H", 0),
        _g("CNOT", 1, 2),
        _g("CZ", 0, 2),
    )
    return Circuit("teleport", 3, gates)


def _bell_phase() -> Circuit:
    """Bell pair with Rz(pi/2) on wire 1. The output is (|00> + i|11>)/sqrt2 up to global phase."""
    return Circuit("bell_phase", 2, (_g("H", 0), _g("CNOT", 0, 1), _g("Rz", 1, params=(math.pi / 2,))))


def _cluster4() -> Circuit:
    """Linear 4-qubit cluster state: H on every wire, then CZ along the chain."""
    gates = tuple(_g("H", w) for w in range(4)) + (_g("CZ", 0, 1), _g("CZ", 1, 2), _g("CZ", 2, 3))
    return Circuit("cluster4", 4, gates)


def _ghz4_phase() -> Circuit:
    """GHZ-4 with Rz(pi/2) on wire 3."""
    gates = (
        _g("H", 0),
        _g("CNOT", 0, 1),
        _g("CNOT", 1, 2),
        _g("CNOT", 2, 3),
        _g("Rz", 3, params=(math.pi / 2,)),
    )
    return Circuit("ghz4_phase", 4, gates)


_BUILDERS = {
    "bell": _bell,
    "ghz3": _ghz3,
    "qft3": _qft3,
    "grover2": _grover2,
    "dj3": _dj3,
    "adder2": _adder2,
    "teleport": _teleport,
    "bell_phase": _bell_phase,
    "cluster4": _cluster4,
    "ghz4_phase": _ghz4_phase,
}


def list_benchmarks() -> list[str]:
    """Return the benchmark names."""
    return list(_BUILDERS)


def get_benchmark(name: str) -> Circuit:
    """Return the benchmark called `name`. Raise `KeyError` if there is none."""
    if name not in _BUILDERS:
        raise KeyError(f"unknown benchmark: {name!r}")
    return _BUILDERS[name]()
