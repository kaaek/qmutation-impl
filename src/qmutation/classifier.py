"""Exact classifier: label each mutant from exact distributions and states."""

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum

import numpy as np
import pandas as pd

from qmutation.circuits import Basis, Circuit
from qmutation.simulate import probabilities, statevector

BASES: tuple[Basis, ...] = ("Z", "X", "Y")


class Label(str, Enum):
    EQUIVALENT = "equivalent"
    Z_KILLABLE = "z_killable"
    Z_BLIND = "z_blind"
    MIXED_ONLY = "mixed_basis_only"


class ClassifierInconsistency(Exception):
    """Raised by `self_check` when the classifier output breaks a rule."""


@dataclass(frozen=True)
class Classification:
    label: Label
    p: dict[Basis, np.ndarray]
    q: dict[Basis, np.ndarray]
    delta: dict[Basis, float]
    infidelity: float  # 1 - |<psi|phi>|^2


def _delta(p: np.ndarray, q: np.ndarray) -> float:
    """Sum (p - q)^2 / (p + q) over outcomes with p + q > 0."""
    total = p + q
    used = total > 0
    return float(np.sum((p[used] - q[used]) ** 2 / total[used]))


def classify(original: Circuit, mutant: Circuit, tol: float = 1e-9) -> Classification:
    """Label `mutant` against `original`. Raise `ValueError` if the qubit counts differ."""
    if original.n_qubits != mutant.n_qubits:
        raise ValueError(
            f"qubit counts differ: {original.n_qubits} and {mutant.n_qubits}"
        )
    p = {b: probabilities(original, b) for b in BASES}
    q = {b: probabilities(mutant, b) for b in BASES}
    delta = {b: _delta(p[b], q[b]) for b in BASES}
    overlap = np.vdot(statevector(original), statevector(mutant))
    infidelity = float(1.0 - abs(overlap) ** 2)

    if infidelity <= tol:
        label = Label.EQUIVALENT
    elif delta["Z"] > tol:
        label = Label.Z_KILLABLE
    elif delta["X"] > tol or delta["Y"] > tol:
        label = Label.Z_BLIND
    else:
        label = Label.MIXED_ONLY
    return Classification(label, p, q, delta, infidelity)


def count_labels(items: Sequence[Classification]) -> dict[Label, int]:
    """Count the items per label. Every label appears, with 0 if unused."""
    counts = Counter(item.label for item in items)
    return {label: counts[label] for label in Label}


def self_check(items: Sequence[Classification], tol: float = 1e-9) -> None:
    """Raise `ClassifierInconsistency` if the classifications break a rule."""
    for item in items:
        if item.label is Label.EQUIVALENT:
            if any(d > tol for d in item.delta.values()):
                raise ClassifierInconsistency("an equivalent mutant has delta above tol")
        elif item.label is not Label.MIXED_ONLY and all(
            d <= tol for d in item.delta.values()
        ):
            raise ClassifierInconsistency(
                f"a {item.label.value} mutant has delta at most tol in every basis"
            )
        for dists in (item.p, item.q):
            for basis, dist in dists.items():
                if (dist < 0).any() or abs(dist.sum() - 1.0) > 1e-9:
                    raise ClassifierInconsistency(
                        f"basis {basis}: not a valid distribution"
                    )
    if sum(count_labels(items).values()) != len(items):
        raise ClassifierInconsistency("label counts do not add up to the mutant count")


def label_count_table(
    by_circuit: Mapping[str, Sequence[Classification]],
) -> pd.DataFrame:
    """Return one row per circuit with the count of each label."""
    rows = {
        name: {label.value: n for label, n in count_labels(items).items()}
        for name, items in by_circuit.items()
    }
    return pd.DataFrame.from_dict(rows, orient="index")


def main() -> None:
    """Classify every mutant of every benchmark, run the self-check and print the counts."""
    from qmutation.benchmarks import get_benchmark, list_benchmarks
    from qmutation.mutants import generate_mutants

    by_circuit: dict[str, list[Classification]] = {}
    for name in list_benchmarks():
        original = get_benchmark(name)
        items = [classify(original, m.circuit) for m in generate_mutants(original)]
        self_check(items)
        by_circuit[name] = items
    print(label_count_table(by_circuit).to_string())


if __name__ == "__main__":
    main()
