# Packages

## Python

NumPy 2.5.5 needs Python 3.12 or newer, so we set the minimum to 3.12. PennyLane 0.45.1, pandas 3.1.2 and matplotlib 3.11.2 need 3.11 or newer. We pin CPython 3.12.15 in `.python-version`. The full test suite passes on it.

## Simulator

PennyLane is the only simulator. We use the `default.qubit` device for every circuit.

- We get exact probabilities with `qml.probs` over all wires.
- We get the state vector with `qml.state`.
- We write no NumPy state-vector code and no second simulator. This keeps one source of truth for the Bell numbers.
- We do not use PennyLane's shot sampling. The sampler draws counts from the exact probabilities with NumPy (see [modules.md](modules.md)).

## Libraries

Versions are the latest stable releases we read from PyPI on 2026-12-10. We resolved and installed them together with `uv` on CPython 3.12.15. Every pin resolved, so we changed none.

| Package | Version | Use |
|---|---|---|
| pennylane | 0.45.1 | Circuits, `default.qubit`, probabilities, state vectors |
| numpy | 2.5.5 | Arrays, seeded random generators, multinomial draws |
| scipy | 1.18.1 | `scipy.stats.chi2` and `ncx2` for critical values and λ\*, `brentq` to solve for λ\*, `spearmanr` for rank correlation |
| pandas | 3.1.2 | Results CSV, grouping by circuit, label and regime |
| matplotlib | 3.11.2 | Figures |
| pytest | 9.2.0 | Tests, in the dev group only |
| ipykernel, nbconvert, nbformat | 7.4.0, 7.18.0, 5.11.1 | Run `notebooks/reproduce.ipynb`, in the notebook group only |

`uv sync` installs the dev and notebook groups by default (`default-groups` in `pyproject.toml`). `uv sync --no-dev --no-group notebook` installs the study only.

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
