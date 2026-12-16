# qmutation-impl

This is the code for the EECE 435 study "Predicting the Shots to Kill in Quantum Mutation Testing".

**Authors:** Khalil El Kaaki, Hadi Shabani; {kwe07, his22}@mail.aub.edu

We ask one question. Can we predict the shots a single-gate mutant needs from the exact output distributions of the original circuit and the mutant? We generate all single-gate mutants of ten small benchmark circuits. We classify each mutant exactly with PennyLane, in the Z, X and Y bases and in all 3^n mixed per-wire settings. We predict its shot count and check the prediction against seeded sampling.

## Quick start: see the report figures and tables

You need a computer with internet access and a terminal. You do not need to know Python. This takes about 5 minutes the first time.

1. **Get the code.** Download the project folder, or run `git clone https://github.com/kaaek/qmutation-impl.git`. Then open a terminal in the project folder (the one that holds `pyproject.toml`).
2. **Install uv.** uv is a tool that installs Python and every package for us. See <https://docs.astral.sh/uv/getting-started/installation/>. On Linux and macOS, run `curl -LsSf https://astral.sh/uv/install.sh | sh`. On Windows, run `powershell -c "irm https://astral.sh/uv/install.ps1 | iex"`. Then open a new terminal. Check it with `uv --version`.
3. **Set up the project.** Run `uv sync`. It downloads Python 3.12.15 if you do not have it. It also installs pennylane, numpy, scipy, pandas and matplotlib, plus pytest and the notebook tools (ipykernel, nbconvert, nbformat). It puts everything in a folder named `.venv`.
4. **Run the reproduction notebook.** Run:

   ```
   uv run jupyter nbconvert --to notebook --execute notebooks/reproduce.ipynb --output-dir out
   ```

   This runs no simulation. It reads the saved results of run `20261215T1307Z` and takes under a minute.

5. **Look at the result.** Open `out/reproduce.ipynb` in VS Code or any notebook viewer, or run `uv run jupyter nbconvert --to html out/reproduce.ipynb` and open the HTML file. It shows the six figures and the tables.

**Success** looks like this. The command in step 4 ends with a line `Writing ... bytes to out/reproduce.ipynb` and no error. The last cell of the notebook prints `0 mismatches`.

The commands work with `uv run` in front. If you prefer to activate the environment, run `source .venv/bin/activate` (Windows: `.venv\Scripts\activate`) and drop `uv run`.

### Without uv (pip)

Install Python 3.12 or newer from <https://www.python.org/downloads/>. Check it with `python --version`. In the project folder, run:

```
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e .
pip install pytest ipykernel nbconvert nbformat
```

Then run the same notebook command without `uv run`. The `pip` path does not use `uv.lock`, so versions may differ from the ones we tested.

## Where each figure and table is

All files are in `data/runs/20261215T1307Z/report_assets/`. `CONTENTS.md` there describes each one.

| Report item                               | File                                                        | Made by the notebook     |
| ----------------------------------------- | ----------------------------------------------------------- | ------------------------ |
| Fig. 1, system model                      | none (drawn by hand in the report)                          | no                       |
| Fig. F1, predicted against measured shots | `figures/f1_predicted_vs_measured_wide.pdf` and `.png`      | shown                    |
| Fig. F2, error by regime                  | `figures/f2_error_by_regime_col`                            | shown                    |
| Fig. F3, budget sufficiency               | `figures/f3_budget_sufficiency_col`                         | shown                    |
| Fig. F4, mutant classes                   | `figures/f4_mutant_classes_col`                             | shown                    |
| Fig. F5, kill curve of Bell mutant A      | `figures/f5_kill_curve_col`                                 | shown                    |
| Fig. F6, setting grid of cluster4         | `figures/f6_setting_grid_col`                               | shown                    |
| Table I, simulation parameters            | none (typed in the report); the values are in `config.toml` | shown from `config.toml` |
| Table II, prediction error                | `tables/table_ii_prediction_error.csv` and `.tex`           | rebuilt and compared     |
| Table III, mutant classes                 | `tables/table_iii_mutant_classes.csv` and `.tex`            | rebuilt and compared     |
| Table IV, bell_phase mixed pair           | `tables/table_iv_bell_phase_pair.csv` and `.tex`            | rebuilt and compared     |
| Table V, budget                           | `tables/table_v_budget.csv` and `.tex`                      | rebuilt and compared     |
| Shot cost, false-kill chance              | `tables/table_shot_cost`, `tables/table_false_kill`         | rebuilt and compared     |
| Every number in the text                  | `numbers.csv`                                               | rebuilt and compared     |

The file numbers match the report table numbers. The `slides/` folder holds the same six figures for slides.

## Run the whole study again (optional, about 15 minutes)

```
uv run python -m qmutation run --config configs/default.toml
```

This simulates every circuit and mutant, samples counts, and writes a new folder `data/runs/<run id>/`. It does not touch earlier runs. It holds `results.csv`, `kill_rates.csv.gz`, `config.toml`, `manifest.json`, `counts/`, `figures/` and `report_assets/`. The numbers equal the saved run except the run id. To redo only the tables and figures of a run, use `uv run python -m qmutation analyse --run <run id>`. It reads the saved results and never simulates. It refuses if the output folder exists already.

## Run the tests

```
uv run pytest
```

Success is a line that ends with `passed` and no failures. The full suite takes about 5 minutes.

## Where to read more

The documentation is in [docs/](docs/README.md). Start with `docs/architecture.md` for the design and `docs/modules.md` for each module.
