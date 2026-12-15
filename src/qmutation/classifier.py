"""Exact classifier: label each mutant from exact distributions and states."""

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from functools import cache

import numpy as np
import pandas as pd

from qmutation.circuits import BASES, Circuit, Setting, all_settings, is_mixed
from qmutation.simulate import probabilities, statevector


class Label(str, Enum):
    EQUIVALENT = "equivalent"
    Z_KILLABLE = "z_killable"
    Z_BLIND = "z_blind"
    MIXED_ONLY = "mixed_basis_only"


class ClassifierInconsistency(Exception):
    """Raised by `self_check` when the classifier output breaks a rule."""


@dataclass(frozen=True)
class Classification:
    """The label and the exact data of one mutant.

    p, q and delta hold one entry per setting, keyed as in `all_settings`:
    Z, X and Y first, then the mixed settings.
    """

    label: Label
    p: dict[Setting, np.ndarray]
    q: dict[Setting, np.ndarray]
    delta: dict[Setting, float]
    infidelity: float  # 1 - |<psi|phi>|^2


def _delta(p: np.ndarray, q: np.ndarray) -> float:
    """Sum (p - q)^2 / (p + q) over outcomes with p + q > 0."""
    total = p + q
    used = total > 0
    return float(np.sum((p[used] - q[used]) ** 2 / total[used]))


@cache
def _reference(original: Circuit) -> tuple[dict[Setting, np.ndarray], np.ndarray]:
    """Return the distributions in every setting and the state of `original`.

    We cache them because every mutant of a circuit is compared with the same original.
    The arrays are read-only, so no caller can change the cached copy.
    """
    p = {s: probabilities(original, s) for s in all_settings(original.n_qubits)}
    state = statevector(original)
    for array in (*p.values(), state):
        array.setflags(write=False)
    return p, state


def classify(original: Circuit, mutant: Circuit, tol: float = 1e-9) -> Classification:
    """Label `mutant` against `original` from all 3^n settings.

    Raise `ValueError` if the qubit counts differ. A mutant is Z-killable if the
    all-Z setting tells it apart, Z-blind if only all-X or all-Y does, and
    mixed-basis-only if only a mixed setting does.
    """
    if original.n_qubits != mutant.n_qubits:
        raise ValueError(
            f"qubit counts differ: {original.n_qubits} and {mutant.n_qubits}"
        )
    p, state = _reference(original)
    q = {s: probabilities(mutant, s) for s in p}
    delta = {s: _delta(p[s], q[s]) for s in p}
    overlap = np.vdot(state, statevector(mutant))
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
    """Raise `ClassifierInconsistency` if the classifications break a rule.

    The 3^n settings fix the state up to a global phase. So a mutant that changes
    the state must have delta above tol in some setting, mixed-basis-only included.
    """
    for item in items:
        if item.label is Label.EQUIVALENT:
            if any(d > tol for d in item.delta.values()):
                raise ClassifierInconsistency("an equivalent mutant has delta above tol")
        elif all(d <= tol for d in item.delta.values()):
            raise ClassifierInconsistency(
                f"a {item.label.value} mutant has delta at most tol in every setting"
            )
        if item.label is Label.MIXED_ONLY:
            if any(item.delta.get(b, 0.0) > tol for b in BASES):
                raise ClassifierInconsistency(
                    "a mixed-basis-only mutant has delta above tol in Z, X or Y"
                )
            if not any(d > tol for s, d in item.delta.items() if is_mixed(s)):
                raise ClassifierInconsistency(
                    "a mixed-basis-only mutant has delta at most tol in every mixed setting"
                )
        for dists in (item.p, item.q):
            for basis, dist in dists.items():
                if (dist < 0).any() or abs(dist.sum() - 1.0) > 1e-9:
                    raise ClassifierInconsistency(
                        f"setting {basis}: not a valid distribution"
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
