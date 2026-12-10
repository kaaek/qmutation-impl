"""Gate and Circuit types. They hold no simulator code."""

from dataclasses import dataclass
from typing import Literal

Basis = Literal["Z", "X", "Y"]

# Allowed gates: name -> (number of wires, number of parameters).
GATE_TABLE: dict[str, tuple[int, int]] = {
    "H": (1, 0),
    "X": (1, 0),
    "Y": (1, 0),
    "Z": (1, 0),
    "S": (1, 0),
    "T": (1, 0),
    "Rz": (1, 1),
    "CNOT": (2, 0),
    "CZ": (2, 0),
    "CPhase": (2, 1),
    "SWAP": (2, 0),
    "Toffoli": (3, 0),
}


@dataclass(frozen=True)
class Gate:
    """One gate: a name from `GATE_TABLE`, its wires and its angles."""

    name: str
    wires: tuple[int, ...]
    params: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        if self.name not in GATE_TABLE:
            raise ValueError(f"unknown gate name: {self.name!r}")
        n_wires, n_params = GATE_TABLE[self.name]
        if len(self.wires) != n_wires:
            raise ValueError(f"{self.name} takes {n_wires} wires, got {len(self.wires)}")
        if len(set(self.wires)) != len(self.wires):
            raise ValueError(f"{self.name} has a repeated wire: {self.wires}")
        if len(self.params) != n_params:
            raise ValueError(f"{self.name} takes {n_params} parameters, got {len(self.params)}")


@dataclass(frozen=True)
class Circuit:
    """An immutable gate list on `n_qubits` wires. The input is the all-zero state."""

    name: str
    n_qubits: int
    gates: tuple[Gate, ...]

    def __post_init__(self) -> None:
        if self.n_qubits < 1:
            raise ValueError("a circuit needs at least one qubit")
        for gate in self.gates:
            for wire in gate.wires:
                if not 0 <= wire < self.n_qubits:
                    raise ValueError(
                        f"{gate.name} uses wire {wire}, outside 0..{self.n_qubits - 1}"
                    )
