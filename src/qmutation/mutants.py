"""The mutant generator. Each mutant is its parent circuit with one edit."""

import math
from dataclasses import dataclass
from typing import Literal

from qmutation.circuits import Circuit, Gate

# Gates we may insert, by family. Inserts go on one wire.
INSERT_MUSKIT = ("H", "X", "Y")
INSERT_PHASE = ("S", "T", "Z")

# Gates we may swap in, keyed by the gate they replace. Same wires, same arity.
_ONE_QUBIT = ("H", "X", "Y", "Z", "S", "T")
_TWO_QUBIT = ("CNOT", "CZ", "SWAP")
REPLACEMENTS: dict[str, tuple[str, ...]] = {
    **{g: tuple(r for r in _ONE_QUBIT if r != g) for g in _ONE_QUBIT},
    **{g: tuple(r for r in _TWO_QUBIT if r != g) for g in _TWO_QUBIT},
}

ANGLE_SHIFT = math.pi / 8

Operator = Literal["insert", "delete", "replace", "shift_angle", "flip_angle"]
Family = Literal["muskit", "phase"]


@dataclass(frozen=True)
class Mutant:
    """One single-edit mutant of `parent`. Gate positions in the id count from 1."""

    mutant_id: str
    parent: str
    operator: Operator
    family: Family
    description: str
    circuit: Circuit


def _edits(circuit: Circuit):
    """Yield (id suffix, operator, family, description, new gate list) for every edit."""
    gates = circuit.gates
    for pos in range(len(gates) + 1):
        for wire in range(circuit.n_qubits):
            for family, names in (("muskit", INSERT_MUSKIT), ("phase", INSERT_PHASE)):
                for name in names:
                    new = gates[:pos] + (Gate(name, (wire,)),) + gates[pos:]
                    yield (
                        f"insert/after{pos}-q{wire}/{name}",
                        "insert",
                        family,
                        f"insert {name} on wire {wire} after gate {pos}",
                        new,
                    )
    for i, gate in enumerate(gates):
        pos = i + 1
        yield (
            f"delete/g{pos}",
            "delete",
            "muskit",
            f"delete gate {pos} ({gate.name})",
            gates[:i] + gates[pos:],
        )
        for name in REPLACEMENTS.get(gate.name, ()):
            new = gates[:i] + (Gate(name, gate.wires),) + gates[pos:]
            yield (
                f"replace/g{pos}/{name}",
                "replace",
                "muskit",
                f"replace gate {pos} ({gate.name}) by {name}",
                new,
            )
        if gate.name == "Rz":
            angle = gate.params[0]
            for suffix, operator, new_angle in (
                ("flip", "flip_angle", -angle),
                ("+pi8", "shift_angle", angle + ANGLE_SHIFT),
                ("-pi8", "shift_angle", angle - ANGLE_SHIFT),
            ):
                new = gates[:i] + (Gate("Rz", gate.wires, (new_angle,)),) + gates[pos:]
                label = f"{operator}/g{pos}" + ("" if suffix == "flip" else f"/{suffix}")
                yield (label, operator, "phase", f"{operator} on gate {pos}", new)


def generate_mutants(circuit: Circuit) -> list[Mutant]:
    """Return every single-edit mutant of `circuit`, in a fixed order.

    A mutant whose gate list equals an earlier one is dropped. So is one that equals the parent.
    """
    seen = {circuit.gates}
    mutants: list[Mutant] = []
    for suffix, operator, family, description, gates in _edits(circuit):
        if gates in seen:
            continue
        seen.add(gates)
        mutant_id = f"{circuit.name}/{suffix}"
        mutants.append(
            Mutant(
                mutant_id=mutant_id,
                parent=circuit.name,
                operator=operator,
                family=family,
                description=description,
                circuit=Circuit(mutant_id, circuit.n_qubits, gates),
            )
        )
    return mutants
