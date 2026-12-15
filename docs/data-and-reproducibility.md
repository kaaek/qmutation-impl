# Data and reproducibility

## Run folder

Each run writes one folder, `data/runs/<run_id>/`. The id is the start time in UTC, for example `20261215T0930Z`.

```
data/runs/<run_id>/
├── config.toml        copy of the settings we used
├── manifest.json      package versions, Python version, git commit, start and end time
├── results.csv        one row per mutant and setting
├── kill_rates.csv.gz  one row per mutant, setting and shot count (gzipped)
├── counts/<circuit>.npz   raw counts of the Z, X and Y settings
├── figures/           titled/, untitled/ and tables/
└── report_assets/     report and slide figures, tables and key numbers
```

## Settings

Each wire is measured in X, Y or Z. So a circuit on n qubits has 3^n settings. A setting lists one letter per wire, wire 0 first: `XYZ` is X on wire 0, Y on wire 1 and Z on wire 2. We key the three same-letter settings by one letter: `X` means X on every wire. So their seeds do not depend on the qubit count. A shot budget is a number of shots for each setting.

## `results.csv`

One row per mutant and setting. Every mutant of an n-qubit circuit has 3^n rows: Z, X and Y first, then the mixed settings from A to Z. An equivalent mutant has empty prediction and sampling columns.

| Column | Type | Meaning |
|---|---|---|
| `run_id` | text | The run folder name |
| `circuit` | text | Benchmark name |
| `n_qubits` | int | Qubits in the circuit |
| `mutant_id` | text | Stable id, for example `bell/insert/after1-q0/S` |
| `operator` | text | insert, delete, replace, shift_angle, flip_angle |
| `family` | text | `muskit` or `phase` |
| `basis` | text | The setting key: `Z`, `X` or `Y` for a same-letter setting, else one letter per wire, such as `XY` |
| `label` | text | equivalent, z_killable, z_blind, mixed_basis_only (same for every row of a mutant) |
| `infidelity` | float | 1 − \|⟨ψ\|φ⟩\|² of the two states |
| `delta` | float | Δ(p, q) in this setting |
| `nu` | int | Degrees of freedom, empty if Δ ≤ tol |
| `n_hat` | float or `never` | Predicted shots. Empty for equivalent mutants |
| `regime` | text | regular, sparse or disjoint. Empty if n̂ is never |
| `n_star` | int or `never` | Measured shots. Empty if the sampler did not run. `never` if the sampler ran and no grid point reached 0.95 |
| `censor` | text | none, left or right |
| `kill_rate_at_n_star` | float | Kill rate at n\*. Empty if there is no n\* |
| `seed_entropy` | text | The entropy of the `SeedSequence` for this row |
| `counts_key` | text | Key of the raw counts array, `<mutant_id>\|<basis>` |

We write `never` for an infinite n̂. When Δ ≤ tol the sampler does not run, so `n_star` is `never` too and `censor` is empty.

The tolerance, α, power, runs, grid and master seed are in `config.toml`. They are not repeated in each row.

## `kill_rates.csv.gz`

Columns: `circuit`, `mutant_id`, `basis`, `n`, `kill_rate`. It covers every sampled setting. We gzip it because the plain file of all settings is over 100 MB. The gzip header has no time stamp, so the same table gives the same bytes. A run made before the mixed settings has a plain `kill_rates.csv`, and we still read it. We keep the kill rates so plots do not need to load the counts.

## Raw counts

We store the raw counts of the sampled Z, X and Y cells. The counts of all 3^n settings would fill several gigabytes. A mixed cell can be drawn again from its seed in `seed_entropy`. The file `counts/<circuit>.npz` holds one array per mutant and basis. The key is `<mutant_id>|<basis>`. The array is `uint32` with shape `(grid points, 2, runs, outcomes)`. Axis 1 is original (0) and mutant (1). We compress the files. We do not commit them to git, since we can regenerate them from the seeds.

## Seeding

- The config has one `master_seed`.
- Each (mutant, setting) cell gets `np.random.SeedSequence([master_seed, crc32(mutant_id), crc32(basis)])`, where `basis` is the setting key.
- The sampler uses that sequence for all grid points of the cell. It never shares a generator between cells.
- We never use Python's `hash`. It changes from one process to the next.
- The exact distributions involve no randomness.

So a cell gives the same counts whatever the order of the run, and whatever other circuits are in it.

## Rerun

1. Check out the commit in `manifest.json`.
2. Install from `uv.lock`: `uv sync`.
3. Run `uv run python -m qmutation run --config data/runs/<run_id>/config.toml`.
4. Compare the new `results.csv` with the old one. We expect byte-identical `label`, `delta`, `nu` and `n_hat` columns, and identical `n_star` for the same seeds. Floating-point text can differ in the last digit on another machine, so the comparison tolerance is 1e-12.

To redo only the tables and figures, we run `uv run python -m qmutation analyse --run <run_id>`. It reads the stored results and never simulates again. It writes the six figures to `data/runs/<run_id>/figures/`, as PDF and PNG with and without titles (see [modules.md](modules.md)). It also writes `data/runs/<run_id>/report_assets/`: the report figures at column width, the slide figures, the report tables in LaTeX and CSV, and `numbers.csv`. Figure F5 reads the kill rates.

## Notebook

`notebooks/reproduce.ipynb` shows the report figures and tables of run `20261215T1307Z` from the saved files. It runs no simulation. It reads `results.csv`, `config.toml`, `manifest.json` and `report_assets/`. It rebuilds each table and `numbers.csv` from `results.csv` with `qmutation.report`, and compares them with the saved files. A last cell compares the numbers quoted in the report text with `numbers.csv` and prints the mismatches. We run it with `uv run jupyter nbconvert --to notebook --execute notebooks/reproduce.ipynb --output-dir out`. Success is no error and `0 mismatches`.

The notebook cannot show Fig. 1 (drawn by hand) or Table I (typed in the report; its values are in `config.toml`).
