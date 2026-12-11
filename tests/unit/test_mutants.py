import math

import pytest

from qmutation.benchmarks import get_benchmark, list_benchmarks
from qmutation.circuits import Circuit, Gate
from qmutation.mutants import generate_mutants


def _ids(circuit: Circuit) -> list[str]:
    return [m.mutant_id for m in generate_mutants(circuit)]


def test_bell_has_mutants_a_and_b() -> None:
    mutants = {m.mutant_id: m for m in generate_mutants(get_benchmark("bell"))}
    a = mutants["bell/insert/after1-q0/S"]
    assert a.circuit.gates == (Gate("H", (0,)), Gate("S", (0,)), Gate("CNOT", (0, 1)))
    assert (a.operator, a.family, a.parent) == ("insert", "phase", "bell")
    b = mutants["bell/replace/g1/Z"]
    assert b.circuit.gates == (Gate("Z", (0,)), Gate("CNOT", (0, 1)))
    assert (b.operator, b.family) == ("replace", "muskit")


@pytest.mark.parametrize("name", list_benchmarks())
def test_ids_are_unique_and_stable(name: str) -> None:
    circuit = get_benchmark(name)
    ids = _ids(circuit)
    assert len(ids) == len(set(ids))
    assert ids == _ids(circuit)


@pytest.mark.parametrize("name", list_benchmarks())
def test_gate_lists_are_unique_and_differ_from_parent(name: str) -> None:
    circuit = get_benchmark(name)
    lists = [m.circuit.gates for m in generate_mutants(circuit)]
    assert len(lists) == len(set(lists))
    assert circuit.gates not in lists


def test_parent_is_unchanged() -> None:
    circuit = get_benchmark("bell")
    generate_mutants(circuit)
    assert circuit == get_benchmark("bell")


def test_delete_drops_one_gate() -> None:
    mutants = {m.mutant_id: m for m in generate_mutants(get_benchmark("bell"))}
    assert mutants["bell/delete/g2"].circuit.gates == (Gate("H", (0,)),)


def test_duplicate_gate_lists_keep_the_first_label() -> None:
    # Inserting X after gate 0 or after gate 1 of [X(0)] gives the same list.
    circuit = Circuit("c", 1, (Gate("X", (0,)),))
    ids = _ids(circuit)
    assert "c/insert/after0-q0/X" in ids
    assert "c/insert/after1-q0/X" not in ids


def test_angle_edits_on_rz() -> None:
    circuit = Circuit("r", 1, (Gate("Rz", (0,), (0.5,)),))
    mutants = {m.mutant_id: m for m in generate_mutants(circuit)}
    flip = mutants["r/flip_angle/g1"]
    assert flip.circuit.gates[0].params == (-0.5,)
    assert flip.family == "phase"
    up = mutants["r/shift_angle/g1/+pi8"]
    assert up.circuit.gates[0].params == (pytest.approx(0.5 + math.pi / 8),)
    down = mutants["r/shift_angle/g1/-pi8"]
    assert down.circuit.gates[0].params == (pytest.approx(0.5 - math.pi / 8),)


def test_flip_of_zero_angle_is_dropped() -> None:
    circuit = Circuit("r", 1, (Gate("Rz", (0,), (0.0,)),))
    assert "r/flip_angle/g1" not in _ids(circuit)
