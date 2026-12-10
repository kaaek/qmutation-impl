# Packages

## Python

PennyLane 0.45.1 needs Python 3.11 or newer. So do pandas 3.1.2 and matplotlib 3.11.2. We set the minimum to 3.11. We then pin one exact interpreter in `.python-version`. We choose it when we first install, and it must pass the full test suite. We have not yet checked which interpreter versions PennyLane 0.45.1 supports on the newest releases.

## Simulator

PennyLane is the only simulator. We use the `default.qubit` device for every circuit.

- We get exact probabilities with `qml.probs` over all wires.
- We get the state vector with `qml.state`.
- We write no NumPy state-vector code and no second simulator. This keeps one source of truth for the Bell numbers.
- We do not use PennyLane's shot sampling. The sampler draws counts from the exact probabilities with NumPy (see [modules.md](modules.md)).

## Libraries

Versions are the latest stable releases we read from PyPI on 2026-12-10. We checked each one alone. We have not yet installed them together.

| Package | Version | Use |
|---|---|---|
| pennylane | 0.45.1 | Circuits, `default.qubit`, probabilities, state vectors |
| numpy | 2.5.5 | Arrays, seeded random generators, multinomial draws |
| scipy | 1.18.1 | `scipy.stats.chi2` and `ncx2` for critical values and λ\*, `brentq` to solve for λ\*, `spearmanr` for rank correlation |
| pandas | 3.1.2 | Results CSV, grouping by circuit, label and regime |
| matplotlib | 3.11.2 | Figures |
| pytest | 9.2.0 | Tests, in the dev group only |

We use `tomllib` from the standard library for configs. We add no YAML package.

We add no other package without a reason in this table. We list tools we have not verified, such as a linter, as optional and do not pin them.

## Pinning policy

1. `pyproject.toml` pins each direct dependency to an exact version with `==`.
2. `uv.lock` pins every package we pull in indirectly. We commit it.
3. PennyLane limits the versions of NumPy and SciPy it accepts. If the lock step rejects a pin above, we lower that pin to the newest version that resolves. We then update this table.
4. We update a pin only in its own commit. We rerun the golden tests and compare the Bell numbers before and after.
5. Each run writes the installed versions into its `manifest.json` (see [data-and-reproducibility.md](data-and-reproducibility.md)).

## Out of scope

We use no hardware backend, no noise device and no `default.mixed`. Those belong to further work.
