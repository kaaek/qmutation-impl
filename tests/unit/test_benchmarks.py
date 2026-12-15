import numpy as np
import pytest

from qmutation.benchmarks import get_benchmark, list_benchmarks
from qmutation.circuits import Circuit, Gate
from qmutation.classifier import Label, classify
from qmutation.mutants import generate_mutants
from qmutation.simulate import probabilities

NAMES = ["bell", "ghz3", "qft3", "grover2", "dj3", "adder2", "teleport", "bell_phase", "cluster4", "ghz4_phase"]


def test_list_benchmarks() -> None:
    assert list_benchmarks() == NAMES


def test_unknown_benchmark() -> None:
    with pytest.raises(KeyError):
        get_benchmark("nope")


def test_bell_gate_list() -> None:
    bell = get_benchmark("bell")
    assert bell.n_qubits == 2
    assert bell.gates == (Gate("H", (0,)), Gate("CNOT", (0, 1)))


@pytest.mark.parametrize("name", NAMES)
def test_benchmark_is_valid_and_small(name: str) -> None:
    circuit = get_benchmark(name)
    assert isinstance(circuit, Circuit)
    assert circuit.name == name
    assert 1 <= circuit.n_qubits <= 5
    for basis in ("Z", "X", "Y"):
        p = probabilities(circuit, basis)  # type: ignore[arg-type]
        assert p.shape == (2**circuit.n_qubits,)
        assert abs(p.sum() - 1) < 1e-9


def test_ghz3_distribution() -> None:
    p = probabilities(get_benchmark("ghz3"), "Z")
    expected = np.zeros(8)
    expected[[0, 7]] = 0.5
    np.testing.assert_allclose(p, expected, atol=1e-12)


def test_qft3_z_is_uniform() -> None:
    p = probabilities(get_benchmark("qft3"), "Z")
    np.testing.assert_allclose(p, np.full(8, 1 / 8), atol=1e-12)


def test_grover2_finds_marked_item() -> None:
    p = probabilities(get_benchmark("grover2"), "Z")
    np.testing.assert_allclose(p, [0, 0, 0, 1], atol=1e-12)


def test_dj3_balanced_oracle() -> None:
    # Input wires read 11 for a balanced oracle. The ancilla is in |->.
    p = probabilities(get_benchmark("dj3"), "Z").reshape(2, 2, 2)
    assert p[1, 1, :].sum() == pytest.approx(1.0)


def test_adder2_adds_three_and_one_mod_four() -> None:
    # Wires 0, 1 keep a = 3. Wires 2, 3 hold the sum 0. Wire 4 is the carry.
    p = probabilities(get_benchmark("adder2"), "Z")
    index = int("11" + "00" + "1", 2)
    assert p[index] == pytest.approx(1.0)


def test_teleport_moves_the_state_to_wire_two() -> None:
    # Wire 2 must match the state H then T prepared on wire 0.
    p = probabilities(get_benchmark("teleport"), "Z").reshape(4, 2).sum(axis=0)
    np.testing.assert_allclose(p, [0.5, 0.5], atol=1e-12)
    ref = Circuit("ref", 1, (Gate("H", (0,)), Gate("T", (0,))))
    for basis in ("X", "Y"):
        out = probabilities(get_benchmark("teleport"), basis)  # type: ignore[arg-type]
        wire2 = out.reshape(4, 2).sum(axis=0)
        np.testing.assert_allclose(
            wire2, probabilities(ref, basis), atol=1e-12  # type: ignore[arg-type]
        )


def test_bell_phase_flip_angle_is_mixed_basis_only() -> None:
    original = get_benchmark("bell_phase")
    mutants = {m.mutant_id: m for m in generate_mutants(original)}
    result = classify(original, mutants["bell_phase/flip_angle/g3"].circuit)
    assert result.label is Label.MIXED_ONLY
    assert all(result.delta[b] <= 1e-9 for b in ("Z", "X", "Y"))
    assert result.infidelity > 0.99
    # X on wire 0 and Y on wire 1 tells the two orthogonal states apart.
    assert result.delta["XY"] == pytest.approx(2.0)
    assert result.delta["YX"] == pytest.approx(2.0)
    assert {s for s, d in result.delta.items() if d > 1e-9} == {"XY", "YX"}
