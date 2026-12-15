# Build order and testing

## Build order

We build the classifier first. It needs no sampling and it gives the mutant-count table. Each step ends when its tests pass.

| Step | We build | Done when |
|---|---|---|
| 0 | `pyproject.toml`, lock file, empty package, test runner | `pytest` runs and finds no tests |
| 1 | `circuits`, `simulate`, `benchmarks` | Bell gives p and q of the design in Z, X and Y; the basis-change tests pass |
| 2 | `mutants` | Bell yields Mutants A and B with the expected ids; all ten circuits give unique mutant ids |
| 3 | `classifier`, `self_check`, `label_count_table` (the `mutant_count_table` of step 7 reads the stored labels) | Bell A is Z-blind, Bell B is Z-killable; the self-check passes on all ten circuits; the count table prints |
| 4 | `predictor` | λ\* matches the three known values; Bell n̂ values match the design |
| 5 | `sampler`, `seeding` | Same seed gives the same counts; the Bell run gives n\* near the design values |
| 6 | `store`, `config`, `__main__` | A full Bell run writes a valid results CSV |
| 7 | `analysis`, `figures`, `report` | The budget table for Bell matches the design; all six figures render; `save_all` and `save_report_assets` write every file |
| 8 | Full run on all ten circuits | The self-check passes and the run folder is complete |

Step 3 gives the first result, the mutant-count table. Steps 4 to 7 give the Q2 result.

## Test plan

### Unit tests

- **Basis change.** H·S† maps |+i⟩ to |0⟩ and |−i⟩ to |1⟩. Applying H first and S† second does not give a Y measurement. H maps |+⟩ to |0⟩. These come from `check_conventions.py`.
- **Qubit order.** On two qubits, X on wire 0 gives probability 1 at outcome 10.
- **Δ.** It is 0 for p = q, symmetric, and at most 2. It is 2 for disjoint supports.
- **ν.** It counts outcomes with p + q > 0, minus one.
- **λ\*.** 12.99 for ν = 1, 17.17 for ν = 3 and 21.84 for ν = 7, to two decimals.
- **Equivalence.** A mutant that differs only by a global phase is labelled equivalent. We build one with `Rz(π)` in place of `Z` on an uncontrolled wire.
- **Zero test.** Δ of 1e-10 counts as zero. Δ of 1e-8 does not.
- **Mixed-basis-only.** We test the label rule with stubbed distributions and states: Δ = 0 in Z, X and Y, Δ > 0 in the mixed setting XY, fidelity below 1. The label must be `mixed_basis_only`. A real pair exists: `bell_phase/flip_angle/g3` is labelled `mixed_basis_only`, and a test checks it. The same test checks that XY gives Δ = 2 on this pair. The seven older benchmarks have no such mutant.
- **Settings.** A same-letter string such as `XXX` gives the same probabilities as `X`. A per-wire setting changes only its own wire, in wire order. A bad letter or length raises `ValueError`. A hand-built NumPy fixture of bell-phase mutants in all 9 settings checks the analysis, figures and report tables.
- **Sampler.** The same seed gives identical counts. Different cell seeds give different counts. With p = q the kill rate is near α.
- **Store.** A written results table reads back unchanged. A missing column raises `ValueError`. An existing run folder raises `FileExistsError`.

### Golden tests: Bell mutants A and B

These use the numbers in [architecture.md](architecture.md). They are the main check that the code matches the design.

| Check | Expected |
|---|---|
| Bell p in Z, X, Y | (0.5, 0, 0, 0.5), (0.5, 0, 0, 0.5), (0, 0.5, 0.5, 0) |
| Mutant A q in Z, X, Y | (0.5, 0, 0, 0.5), uniform, uniform |
| Mutant B q in Z, X, Y | (1, 0, 0, 0), uniform, uniform |
| Mutant A label | `z_blind` |
| Mutant B label | `z_killable` |
| Δ for A in X, B in Z, B in X | 0.667 each |
| ν for A in X, B in Z | 3 and 1 |
| n̂ for A in X, A in Y | 25.75 each |
| n̂ for B in Z, B in X | 19.49 and 25.75 |
| n̂ for A in Z | never |
| Budget table, 8, 100, 10⁴, 10⁵ shots | Z: 0, 1, 1, 1 of 2. X and Y: 0, 2, 2, 2 of 2 |

We compare floats to two decimals for n̂ and to 1e-9 for probabilities.

The design's n\* values (19, 20, 13, 19) come from one seeded run on an integer grid. The real grid is logarithmic, so we do not test exact n\*. We test that n\* for each Bell case lies between 0.5 and 2 times n̂, and that its kill rate is at least 0.95.

### Figure tests

We run these on a small results table built from the Bell mutants. They check files and labels, not pixels.

- **Renders.** Each of `fig_predicted_vs_measured`, `fig_error_by_regime`, `fig_budget_sufficiency`, `fig_mutant_classes`, `fig_kill_curve` and `fig_setting_grid` returns a `Figure` with `title=True` and with `title=False`.
- **Labels.** The axis labels equal the fixed text in [modules.md](modules.md). With `title=True` the title equals the fixed text. With `title=False` there is no title.
- **Same except the title.** The titled and untitled versions of a figure have the same axes, data and labels.
- **Files.** After `save_all`, `data/runs/<run_id>/figures/titled/` and `data/runs/<run_id>/figures/untitled/` each hold six PDF files and six PNG files. The PNG files have 300 dpi.
- **Colours.** The colours of Z, X and Y are the same in every figure. The mixed results are pink, and the pink bars carry the slash hatch.
- **Jitter.** Two draws of the same figure give the same point positions.
- **One grid.** F6 is the only per-circuit figure. It shows the share each setting can kill.
- **F4 tables.** `save_all` writes the CSV and the LaTeX table, and the CSV counts equal the mutant-count table.

### Integration tests

- Run the full pipeline on Bell and GHZ-3. The CSV has the schema, 3^n rows per mutant in the order of `all_settings`, and no missing n̂ for a killable setting. The mixed settings are sampled and have kill rates.
- Rerun with the same config. The two `results.csv` files agree.

### Self-check

The self-check runs on every full run, and also in the tests for all ten circuits. It fails the run if any of the following holds:

- An equivalent mutant has Δ above 1e-9 in some setting.
- A non-equivalent mutant has Δ ≤ 1e-9 in all 3^n settings.
- A `mixed_basis_only` mutant has Δ above 1e-9 in Z, X or Y.
- A distribution has a negative entry or does not sum to 1.
- The label counts do not add up to the number of mutants.

So every non-equivalent mutant is killable at infinite shots in some setting. A mixed-basis-only mutant is killable only in a mixed setting. We report the mixed-basis-only mutants in the count table.
