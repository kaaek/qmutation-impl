# Documentation

We study one question about single-gate mutants of ten small benchmark circuits. Can we predict the shots a mutant needs from the exact output distributions of the original circuit and the mutant? We simulate every circuit with PennyLane. We classify each mutant exactly, predict its shot count, and check the prediction against seeded sampling. This folder describes the code in `src/qmutation/`, which we have built and tested.

This is the EECE 435 study "Which Quantum Bugs Do Measured Counts Catch, in Which Bases and with How Many Shots?". The scope is final. Q2 is the only research question. Q1's exact classifier is part of the method, and it gives one descriptive mutant-count table.

## Quick start

For a first run, we only need a terminal and internet access. The steps are also in the [root README](../README.md).

1. Install uv from <https://docs.astral.sh/uv/getting-started/installation/>. Check it with `uv --version`.
2. In the project folder (the one with `pyproject.toml`), run `uv sync`. It installs Python 3.12.15, pennylane, numpy, scipy, pandas, matplotlib, pytest and the notebook tools (ipykernel, nbconvert, nbformat).
3. Run `uv run jupyter nbconvert --to notebook --execute notebooks/reproduce.ipynb --output-dir out`. It reads the saved run `data/runs/20261215T1307Z/` and runs no simulation.
4. Open `out/reproduce.ipynb`. It shows the six figures and the tables of the report.

Success is no error and a last cell that prints `0 mismatches`. Without uv, use Python 3.12 or newer and `pip install -e .` plus `pip install pytest ipykernel nbconvert nbformat`.

The figures and tables are also files. They sit in `data/runs/20261215T1307Z/report_assets/`. Its `CONTENTS.md` says which file is which. The file numbers `table_ii` to `table_v` match the report table numbers.

## Index

| File | What it tells us |
|---|---|
| [architecture.md](architecture.md) | C4 context and containers, the six parts, data flow, symbols, the Bell worked example |
| [folder-structure.md](folder-structure.md) | The repo tree, one line per folder |
| [packages.md](packages.md) | Python, PennyLane, other libraries, the pinning policy |
| [modules.md](modules.md) | The contract of each module: inputs, outputs, errors |
| [data-and-reproducibility.md](data-and-reproducibility.md) | Results CSV schema, seeding, raw counts, how to rerun, the notebook |
| [build-order-and-testing.md](build-order-and-testing.md) | Build order, test plan, golden tests, self-check |

## Reading order

We read `architecture.md` first. Then we read `modules.md` for the part we want. The Bell numbers in `architecture.md` are the golden values for the tests.

## Conventions used everywhere

- Outcomes are ordered 00, 01, 10, 11, and so on. Qubit 0 is the leftmost bit.
- All qubits are measured. The input is the all-zero state.
- To measure in X, we apply H on each qubit. To measure in Y, we apply S† and then H on each qubit, in that time order. Then we read the Z probabilities.
- A setting gives one letter (X, Y or Z) to each wire, so a circuit on n qubits has 3^n settings. Z, X and Y mean that letter on every wire. Mixed means the other 3^n − 3.
- A mutant is killed when a two-sample chi-square test rejects at α = 0.05.

## Further work

Q3 (the best two or three bases for a fixed budget) and noise runs are further work. We do not build them.
