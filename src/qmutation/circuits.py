"""Gate and Circuit types and measurement settings. They hold no simulator code."""

from dataclasses import dataclass
from itertools import product
from typing import Literal

Basis = Literal["Z", "X", "Y"]
# The same-letter settings, keyed by one letter: "X" means X on every wire.
BASES: tuple[Basis, ...] = ("Z", "X", "Y")
# A setting names one basis letter per wire, wire 0 first: "XYZ" is X on wire 0,
# Y on wire 1 and Z on wire 2. A same-letter setting is keyed by its one letter.
Setting = str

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


def setting_key(setting: Setting, n_qubits: int) -> Setting:
    """Return the key of a setting: one letter if every wire uses it, else the full string.

    Raise ValueError for an unknown letter or a string of the wrong length.
    """
    if not setting or any(letter not in BASES for letter in setting):
        raise ValueError(f"unknown setting: {setting!r}")
    if len(setting) == 1:
        return setting
    if len(setting) != n_qubits:
        raise ValueError(f"setting {setting!r} has {len(setting)} letters, not {n_qubits}")
    return setting[0] if len(set(setting)) == 1 else setting


def full_setting(setting: Setting, n_qubits: int) -> Setting:
    """Return the setting as one letter per wire, for example "X" to "XXX" on 3 wires."""
    key = setting_key(setting, n_qubits)
    return key * n_qubits if len(key) == 1 else key


def is_mixed(setting: Setting) -> bool:
    """Return True if the setting uses more than one letter."""
    return len(set(setting)) > 1


def all_settings(n_qubits: int) -> tuple[Setting, ...]:
    """Return the keys of all 3^n settings: Z, X and Y first, then the mixed ones A to Z."""
    if n_qubits < 1:
        raise ValueError("a circuit needs at least one qubit")
    mixed = sorted("".join(s) for s in product("XYZ", repeat=n_qubits) if len(set(s)) > 1)
    return (*BASES, *mixed)
