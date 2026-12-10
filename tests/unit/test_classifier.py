import numpy as np
import pytest

from qmutation.benchmarks import get_benchmark, list_benchmarks
from qmutation.circuits import Basis, Circuit, Gate
from qmutation.classifier import (
    Classification,
    ClassifierInconsistency,
    Label,
    classify,
    count_labels,
    label_count_table,
    self_check,
)
from qmutation.mutants import generate_mutants

BELL = get_benchmark("bell")
UNIFORM = np.full(4, 0.25)


def _item(
    label: Label, delta: float = 0.5, infidelity: float = 0.5, dist: np.ndarray = UNIFORM
) -> Classification:
    bases: tuple[Basis, ...] = ("Z", "X", "Y")
    return Classification(
        label,
        {b: dist for b in bases},
        {b: dist for b in bases},
        {b: delta for b in bases},
        infidelity,
    )


def test_bell_mutant_a_is_z_blind() -> None:
    mutant = Circuit("a", 2, (Gate("H", (0,)), Gate("S", (0,)), Gate("CNOT", (0, 1))))
    result = classify(BELL, mutant)
    assert result.label is Label.Z_BLIND
    assert result.delta["Z"] == pytest.approx(0, abs=1e-12)
    assert result.delta["X"] == pytest.approx(2 / 3)
    assert result.delta["Y"] == pytest.approx(2 / 3)


def test_bell_mutant_b_is_z_killable() -> None:
    mutant = Circuit("b", 2, (Gate("Z", (0,)), Gate("CNOT", (0, 1))))
    result = classify(BELL, mutant)
    assert result.label is Label.Z_KILLABLE
    assert result.delta["Z"] == pytest.approx(2 / 3)
    assert result.delta["X"] == pytest.approx(2 / 3)


def test_global_phase_mutant_is_equivalent() -> None:
    original = Circuit("o", 1, (Gate("Z", (0,)),))
    mutant = Circuit("m", 1, (Gate("Rz", (0,), (np.pi,)),))
    result = classify(original, mutant)
    assert result.label is Label.EQUIVALENT
    assert result.infidelity == pytest.approx(0, abs=1e-12)


def test_qubit_count_mismatch() -> None:
    with pytest.raises(ValueError):
        classify(BELL, Circuit("m", 3, ()))


def test_zero_test_uses_tolerance() -> None:
    # A small Rz on |+> moves X and Y a little. Delta scales with angle squared.
    original = Circuit("o", 1, (Gate("H", (0,)),))
    tiny = Circuit("m", 1, (Gate("H", (0,)), Gate("Rz", (0,), (1e-6,))))
    assert classify(original, tiny).label is Label.EQUIVALENT
    small = Circuit("m", 1, (Gate("H", (0,)), Gate("Rz", (0,), (1e-3,))))
    assert classify(original, small).label is Label.Z_BLIND


@pytest.mark.parametrize("name", list_benchmarks())
def test_self_check_passes_on_every_benchmark(name: str) -> None:
    original = get_benchmark(name)
    items = [classify(original, m.circuit) for m in generate_mutants(original)]
    self_check(items)
    assert sum(count_labels(items).values()) == len(items)


def test_mixed_only_passes_the_self_check() -> None:
    self_check([_item(Label.MIXED_ONLY, delta=0.0, infidelity=0.3)])


def test_self_check_rejects_equivalent_with_delta() -> None:
    with pytest.raises(ClassifierInconsistency):
        self_check([_item(Label.EQUIVALENT, delta=0.1, infidelity=0.0)])


def test_self_check_rejects_unlabelled_blind_mutant() -> None:
    with pytest.raises(ClassifierInconsistency):
        self_check([_item(Label.Z_BLIND, delta=0.0)])


def test_self_check_rejects_bad_distribution() -> None:
    negative = np.array([1.5, -0.5, 0.0, 0.0])
    with pytest.raises(ClassifierInconsistency):
        self_check([_item(Label.Z_KILLABLE, dist=negative)])
    with pytest.raises(ClassifierInconsistency):
        self_check([_item(Label.Z_KILLABLE, dist=np.full(4, 0.2))])


def test_count_labels_and_table() -> None:
    items = [_item(Label.Z_KILLABLE), _item(Label.Z_KILLABLE), _item(Label.Z_BLIND)]
    counts = count_labels(items)
    assert counts[Label.Z_KILLABLE] == 2
    assert counts[Label.MIXED_ONLY] == 0
    table = label_count_table({"c": items})
    assert list(table.columns) == [
        "equivalent",
        "z_killable",
        "z_blind",
        "mixed_basis_only",
    ]
    assert table.loc["c"].tolist() == [0, 2, 1, 0]


def test_mixed_only_label_rule(monkeypatch: pytest.MonkeyPatch) -> None:
    # Stub the simulator: same distributions in Z, X and Y, but different states.
    states = {"o": np.array([1, 0, 0, 0], dtype=complex), "m": np.array([0, 1, 0, 0], dtype=complex)}
    monkeypatch.setattr("qmutation.classifier.probabilities", lambda c, b: UNIFORM)
    monkeypatch.setattr("qmutation.classifier.statevector", lambda c: states[c.name])
    result = classify(Circuit("o", 2, ()), Circuit("m", 2, ()))
    assert result.label is Label.MIXED_ONLY
    assert result.infidelity == pytest.approx(1.0)
    self_check([result])
