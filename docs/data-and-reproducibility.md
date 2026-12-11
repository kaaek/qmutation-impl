# Data and reproducibility

## Run folder

Each run writes one folder, `data/runs/<run_id>/`. The id is the start time in UTC, for example `20261215T0930Z`.

```
data/runs/<run_id>/
├── config.toml        copy of the settings we used
├── manifest.json      package versions, Python version, git commit, start and end time
├── results.csv        one row per mutant and basis
├── kill_rates.csv     one row per mutant, basis and shot count
├── counts/<circuit>.npz   raw counts
└── figures/           titled/, untitled/ and tables/
```

## `results.csv`

One row per mutant and basis. Every non-equivalent mutant has three rows (Z, X, Y). An equivalent mutant also has three rows, with empty prediction and sampling columns.

| Column | Type | Meaning |
|---|---|---|
| `run_id` | text | The run folder name |
| `circuit` | text | Benchmark name |
| `n_qubits` | int | Qubits in the circuit |
| `mutant_id` | text | Stable id, for example `bell/insert/after1-q0/S` |
| `operator` | text | insert, delete, replace, shift_angle, flip_angle |
| `family` | text | `muskit` or `phase` |
| `basis` | text | `Z`, `X` or `Y` |
| `label` | text | equivalent, z_killable, z_blind, mixed_basis_only (same for the three rows of a mutant) |
| `infidelity` | float | 1 − \|⟨ψ\|φ⟩\|² of the two states |
| `delta` | float | Δ(p, q) in this basis |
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

## `kill_rates.csv`

Columns: `circuit`, `mutant_id`, `basis`, `n`, `kill_rate`. We can rebuild it from the raw counts. We keep it so plots do not need to load the counts.

## Raw counts

We store the raw counts of every sampled cell. The file `counts/<circuit>.npz` holds one array per mutant and basis. The key is `<mutant_id>|<basis>`. The array is `uint32` with shape `(grid points, 2, runs, outcomes)`. Axis 1 is original (0) and mutant (1). We compress the files. We do not commit them to git, since we can regenerate them from the seeds.

## Seeding

- The config has one `master_seed`.
- Each (mutant, basis) cell gets `np.random.SeedSequence([master_seed, crc32(mutant_id), crc32(basis)])`.
- The sampler uses that sequence for all grid points of the cell. It never shares a generator between cells.
- We never use Python's `hash`. It changes from one process to the next.
- The exact distributions involve no randomness.

So a cell gives the same counts whatever the order of the run, and whatever other circuits are in it.

## Rerun

1. Check out the commit in `manifest.json`.
2. Install from `uv.lock`: `uv sync`.
3. Run `python -m qmutation run --config data/runs/<run_id>/config.toml`.
4. Compare the new `results.csv` with the old one. We expect byte-identical `label`, `delta`, `nu` and `n_hat` columns, and identical `n_star` for the same seeds. Floating-point text can differ in the last digit on another machine, so the comparison tolerance is 1e-12.

To redo only the tables and figures, we run `python -m qmutation analyse --run <run_id>`. It reads the stored results and never simulates again. It writes the five figures to `data/runs/<run_id>/figures/`, as PDF and PNG with and without titles (see [modules.md](modules.md)). Figure F5 reads `kill_rates.csv`.
