# Folder structure

This is the tree of the repo.

```
qmutation-impl/
├── README.md
├── pyproject.toml            project metadata, exact pins, dev and notebook groups
├── uv.lock                   locked dependency set
├── .python-version           the exact Python we test on
├── src/
│   └── qmutation/            the source package
│       ├── __init__.py
│       ├── __main__.py       command line entry: python -m qmutation
│       ├── config.py         load and check the TOML settings
│       ├── seeding.py        stable seeds for every random draw
│       ├── circuits.py       Gate and Circuit types, build a PennyLane circuit
│       ├── simulate.py       the only place that calls PennyLane
│       ├── benchmarks.py     part 1: the ten circuits
│       ├── mutants.py        part 2: the mutant generator
│       ├── classifier.py     part 3: labels and self-check
│       ├── predictor.py      part 4: Δ, ν, λ*, n̂
│       ├── sampler.py        part 5: seeded chi-square runs, n*
│       ├── store.py          read and write the results CSV and raw counts
│       ├── analysis.py       part 6: tables and statistics
│       ├── figures.py        the six figures F1 to F6 and save_all
│       └── report.py         report and slide tables, figures and key numbers
├── tests/
│   ├── unit/                 one test file per module
│   ├── golden/               Bell mutants A and B, fixed expected numbers
│   └── integration/          a full small run on Bell and GHZ-3
├── configs/
│   └── default.toml          shot grid, runs, α, tolerance, master seed
├── data/
│   └── runs/<run_id>/        one folder per run
│       ├── results.csv, kill_rates.csv.gz, config.toml, manifest.json
│       ├── counts/           raw counts of the Z, X and Y settings
│       ├── figures/
│       │   ├── titled/       F1 to F6 as PDF and PNG, with the in-figure title
│       │   ├── untitled/     the same files without the title
│       │   └── tables/       F4 data as CSV and LaTeX table
│       └── report_assets/    figures/, slides/, tables/, numbers.csv
├── notebooks/
│   └── reproduce.ipynb       shows the report figures and tables from a saved run
└── docs/                     this documentation
```

| Folder | What it holds |
|---|---|
| `src/qmutation/` | All library code. One module per part, plus small support modules. |
| `tests/unit/` | Fast tests of each function. |
| `tests/golden/` | Tests with the Bell numbers from the design. |
| `tests/integration/` | Whole-pipeline tests on two small circuits. |
| `configs/` | Settings files in TOML. A run copies its config into its run folder. |
| `data/runs/` | Everything a run writes, in one folder per run. The `figures/` subfolder has `titled/` and `untitled/` with six figures each, as PDF and PNG (300 dpi), and `tables/` with the F4 data. The `report_assets/` subfolder has the report and slide versions. Git ignores the raw counts and `figures/`. We commit the CSVs and `report_assets/` of the final run. The path is fixed to the project, so the current directory does not change it. |
| `notebooks/` | `reproduce.ipynb` shows every report figure and table from the saved run and checks the numbers. It runs no simulation. |
| `docs/` | The documents in this folder. |

## Rules

- Only `simulate.py` imports PennyLane. Every other module takes arrays and gate lists.
- Only `sampler.py` and `seeding.py` create random generators.
- `notebooks/` imports from `qmutation` and never the other way round.
