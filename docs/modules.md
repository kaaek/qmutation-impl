# Modules

Each module below has one job. Signatures are type hints. All of them live in `src/qmutation/`. A function raises `ValueError` for bad input unless we say otherwise.

## Shared types (`circuits.py`)

```python
@dataclass(frozen=True)
class Gate:
    name: str                      # "H", "S", "CNOT", "Rz", ...
    wires: tuple[int, ...]
    params: tuple[float, ...] = ()

@dataclass(frozen=True)
class Circuit:
    name: str
    n_qubits: int
    gates: tuple[Gate, ...]

Basis = Literal["Z", "X", "Y"]
BASES: tuple[Basis, ...] = ("Z", "X", "Y")
Setting = str   # one letter per wire, wire 0 first; a same-letter setting is one letter

def all_settings(n_qubits: int) -> tuple[Setting, ...]: ...   # Z, X, Y, then the mixed ones A to Z
def setting_key(setting: Setting, n_qubits: int) -> Setting: ...   # "XXX" -> "X"
def full_setting(setting: Setting, n_qubits: int) -> Setting: ...  # "X" -> "XXX"
def is_mixed(setting: Setting) -> bool: ...
```

A setting measures each wire in X, Y or Z, so a circuit on n qubits has 3^n settings. `XYZ` is X on wire 0, Y on wire 1 and Z on wire 2. We key the same-letter settings by one letter, so `X` means X on every wire. A bad letter or a wrong length raises `ValueError`.

`Gate` and `Circuit` check themselves in `__post_init__`. `Gate` checks the name, the wire count, repeated wires and the parameter count. `Circuit` checks that each wire lies in `0..n_qubits-1`. The table is `GATE_TABLE` in `circuits.py`, which maps each name to its number of wires and parameters. The names are `H`, `X`, `Y`, `Z`, `S`, `T`, `Rz`, `CNOT`, `CZ`, `CPhase`, `SWAP` and `Toffoli`. `CPhase` takes the angle first and the control wire first in `wires`.

`circuits.py` holds no PennyLane code. `simulate.py` builds the PennyLane circuit from a `Circuit`.

`Circuit` is immutable, so a mutant never changes its parent. The gate names we allow are fixed in one table: H, X, Y, Z, S, T, Rz, CNOT, CZ, controlled phase, SWAP and Toffoli. We confirm each PennyLane operation name against the pinned version when we write the table. A gate with a wire outside `0..n_qubits-1`, a repeated wire, or an unknown name raises `ValueError`.

## `simulate.py`

The only module that imports PennyLane.

```python
def probabilities(circuit: Circuit, setting: Setting) -> np.ndarray: ...
def statevector(circuit: Circuit) -> np.ndarray: ...
```

- `probabilities` appends the basis change of each wire in time order, then returns the Z probabilities of all wires. The array has length 2^n and is ordered 00…0 to 11…1 with wire 0 leftmost. X adds H on its wire. Y adds S† and then H on its wire. A one-letter setting changes every wire, so `"XX"` and `"X"` give the same array.
- `statevector` returns the complex state of the circuit with no basis change.
- The input is always the all-zero state.
- Output sums to 1 within 1e-9, or we raise `RuntimeError`.

## `benchmarks.py` (part 1)

```python
def list_benchmarks() -> list[str]: ...
def get_benchmark(name: str) -> Circuit: ...
```

Each circuit starts from the all-zero state, so some of them first apply X gates to prepare an input. `qft3` acts on |100⟩. `adder2` adds 3 and 1 modulo 4 on wires 0 to 3, with wire 4 as the carry ancilla. `grover2` marks 11 and does one round. `dj3` uses the balanced oracle x0 XOR x1 and an ancilla on wire 2. `teleport` sends the state H then T from wire 0 to wire 2. `bell_phase` is Bell plus Rz(π/2) on wire 1. `cluster4` is H on every wire and CZ along the chain 0-1-2-3. `ghz4_phase` is GHZ-4 plus Rz(π/2) on wire 3. These three have mixed-basis-only mutants.

Names: `bell`, `ghz3`, `qft3`, `grover2`, `dj3`, `adder2`, `teleport`, `bell_phase`, `cluster4`, `ghz4_phase`. Teleportation uses deferred measurement, so it has no mid-circuit measurement. Each circuit has at most five qubits. An unknown name raises `KeyError`. `get_benchmark("bell")` returns `[H(0), CNOT(0,1)]` on 2 qubits.

## `mutants.py` (part 2)

```python
@dataclass(frozen=True)
class Mutant:
    mutant_id: str          # e.g. "bell/insert/after1-q0/S"
    parent: str             # circuit name
    operator: str           # "insert" | "delete" | "replace" | "shift_angle" | "flip_angle"
    family: str             # "muskit" | "phase"
    description: str
    circuit: Circuit

def generate_mutants(circuit: Circuit) -> list[Mutant]: ...
```

- Operators: add a gate, delete a gate, replace a gate (Muskit style). Phase edits: insert S, T or Z, flip the sign of an Rz angle, shift an Rz angle by ±π/8.
- Each mutant has exactly one edit. Gate positions count from 1. "after0" means before the first gate.
- We drop a mutant whose gate list equals an earlier one. We keep the first edit label.
- The order is deterministic. Ids are unique and stable, because seeds depend on them.
- For Bell, the output must contain `bell/insert/after1-q0/S` (Mutant A) and `bell/replace/g1/Z` (Mutant B).
- Which gates we may insert and replace with is a table in this module (`INSERT_MUSKIT`, `INSERT_PHASE` and `REPLACEMENTS`). We fix it before the first full run and record it in the manifest.
- Inserts put one gate on one wire: H, X or Y (family `muskit`), and S, T or Z (family `phase`). A replace swaps a one-qubit gate for another one-qubit gate, or CNOT, CZ and SWAP among themselves. Rz angle edits are in family `phase`.
- Id forms: `<circuit>/insert/after<k>-q<wire>/<gate>`, `<circuit>/delete/g<k>`, `<circuit>/replace/g<k>/<gate>`, `<circuit>/flip_angle/g<k>` and `<circuit>/shift_angle/g<k>/+pi8` or `/-pi8`.
- We also drop a mutant whose gate list equals the parent.

## `classifier.py` (part 3)

```python
class Label(str, Enum):
    EQUIVALENT = "equivalent"
    Z_KILLABLE = "z_killable"
    Z_BLIND = "z_blind"
    MIXED_ONLY = "mixed_basis_only"

@dataclass(frozen=True)
class Classification:
    label: Label
    p: dict[Setting, np.ndarray]     # one entry per setting, in all_settings order
    q: dict[Setting, np.ndarray]
    delta: dict[Setting, float]
    infidelity: float            # 1 - |<psi|phi>|^2

def classify(original: Circuit, mutant: Circuit, tol: float = 1e-9) -> Classification: ...
def self_check(items: Sequence[Classification], tol: float = 1e-9) -> None: ...
def count_labels(items: Sequence[Classification]) -> dict[Label, int]: ...
def label_count_table(by_circuit: Mapping[str, Sequence[Classification]]) -> pd.DataFrame: ...
```

`count_labels` counts the items per label. `label_count_table` gives one row per circuit and one column per label. `python -m qmutation.classifier` classifies all benchmark mutants, runs the self-check and prints this table. The table from `analysis.py` (`mutant_count_table`) gives the same counts from a stored results file.

`classify` does four jobs.

1. **Equivalence.** The mutant is equivalent if its state equals the original state up to a global phase. We test `1 - |<psi|phi>|^2 <= tol`. The input is the all-zero state.
2. **Per-setting zero test.** In each of the 3^n settings s, `delta[s] <= tol` means the setting cannot see the mutant. The predictor then says "never". We compute the original's distributions once per circuit and cache them.
3. **State-level check.** A mutant can have Δ = 0 in Z, X and Y while its state differs. The fidelity check catches it, and the label is `MIXED_ONLY`. It is not counted as equivalent. Some mixed setting then has Δ above tol.
4. **Label.** We apply the rules in this order: equivalent; `Z_KILLABLE` if Δ in Z is above tol; `Z_BLIND` if Δ in X or Y is above tol; otherwise `MIXED_ONLY`.

`self_check` raises `ClassifierInconsistency` if any of these fails:

- Every `EQUIVALENT` item has Δ ≤ tol in every setting.
- Every non-equivalent item has Δ > tol in some setting. The 3^n settings fix the state up to a global phase, so this must hold.
- Every `MIXED_ONLY` item has Δ ≤ tol in Z, X and Y, and Δ > tol in some mixed setting.
- Every p and q is a valid distribution: no negative entry, sum 1 within 1e-9.
- The label counts add up to the number of mutants.

`classify` raises `ValueError` if the circuits have different qubit counts.

## `predictor.py` (part 4)

```python
def delta(p: np.ndarray, q: np.ndarray) -> float: ...
def dof(p: np.ndarray, q: np.ndarray) -> int: ...
def lambda_star(nu: int, alpha: float = 0.05, power: float = 0.95) -> float: ...
def n_hat(p: np.ndarray, q: np.ndarray, tol: float = 1e-9) -> float: ...   # math.inf means "never"
```

- `delta` sums over outcomes with `p_i + q_i > 0`.
- `dof` is the count of outcomes with `p_i + q_i > 0`, minus one.
- `lambda_star` solves `ncx2.sf(chi2.ppf(1 - alpha, nu), nu, lam) = power` for `lam` with `brentq`. We cache the result per ν. It must give 12.99 for ν = 1, 17.17 for ν = 3 and 21.84 for ν = 7 (to two decimals).
- `n_hat` returns `lambda_star(dof) / delta`, and `math.inf` when `delta <= tol`. We store inf as the text "never".
- `ValueError` for arrays of different length, negative entries, or `nu < 1` with `delta > tol` (this cannot happen for valid input).

## `sampler.py` (part 5)

```python
@dataclass(frozen=True)
class SampleResult:
    grid: np.ndarray             # shot counts tried
    kill_rate: np.ndarray        # one rate per grid point
    n_star: int | None           # None: no grid point reached 0.95
    censor: Literal["none", "left", "right"]
    counts: np.ndarray           # uint32, shape (len(grid), 2, runs, k)

def make_grid(lo: int = 10, hi: int = 10_000, per_decade: int = 10) -> np.ndarray: ...
def run_sampler(p: np.ndarray, q: np.ndarray, grid: np.ndarray, seed: np.random.SeedSequence,
                runs: int = 200, alpha: float = 0.05, target: float = 0.95) -> SampleResult: ...
```

- At each n we draw `runs` multinomial counts of size n from p, and the same from q, with NumPy's `Generator.multinomial`.
- The test is the two-sample chi-square test of homogeneity. A column is an outcome with a nonzero pooled count. The degrees of freedom are the number of such columns, minus one. If there are fewer than 2 columns, the test does not reject.
- The critical value comes from `scipy.stats.chi2.ppf`. The statistic is vectorised over all runs.
- `kill_rate` is the share of runs that reject. `n_star` is the smallest grid value with rate at least `target`.
- `censor` is `"left"` if `n_star` equals the first grid value, `"right"` if no value reached the target, and `"none"` otherwise.
- The grid is logarithmic with about 10 points per decade, rounded to unique integers.
- The sampler is never called for a setting with Δ ≤ tol.
- `ValueError` if p or q is not a distribution, or the grid is not increasing.

## `store.py`

```python
def write_results(run_dir: Path, rows: pd.DataFrame) -> None: ...
def read_results(run_dir: Path) -> pd.DataFrame: ...
def write_counts(run_dir: Path, circuit: str, counts: dict[str, np.ndarray]) -> None: ...
def read_counts(run_dir: Path, circuit: str) -> dict[str, np.ndarray]: ...
def write_kill_rates(run_dir: Path, rows: pd.DataFrame) -> None: ...
def read_kill_rates(run_dir: Path) -> pd.DataFrame: ...
def kill_rates_path(run_dir: Path) -> Path: ...
def copy_config(run_dir: Path, source: Path) -> None: ...
def write_manifest(run_dir: Path, config: Config, started: datetime, ended: datetime) -> None: ...
```

`write_results` checks the column names and types against the schema in [data-and-reproducibility.md](data-and-reproducibility.md). It raises `ValueError` on a missing, unexpected or mistyped column. It creates the run folder, so it is the first write of a run. It never overwrites an existing run folder and raises `FileExistsError` instead. The other writers need the folder to exist.

- In memory, `n_hat` and `n_star` are floats. `math.inf` is "never" and NaN is empty. The CSV holds the text `never` and an empty field. `nu` is a nullable integer.
- `read_results` returns the table that `write_results` was given.
- `write_counts` raises `ValueError` for an array that is not `uint32`. A run passes the counts of the Z, X and Y settings only.
- `write_kill_rates` writes `kill_rates.csv.gz`. `kill_rates_path` and `read_kill_rates` also accept the plain `kill_rates.csv` of an older run.
- `copy_config` copies the settings file to `config.toml`. `write_manifest` takes the start and end times, and writes the Python version, package versions, git commit and settings to `manifest.json`.

## `config.py` and `seeding.py`

```python
def load_config(path: Path) -> Config: ...
def seed_for(master_seed: int, mutant_id: str, basis: Setting) -> np.random.SeedSequence: ...
```

`Config` is a frozen dataclass. `configs/default.toml` shows every key: `master_seed`, `tol`, `alpha`, `power`, `runs`, `grid_lo`, `grid_hi`, `grid_per_decade` and `circuits`. `power` is both the target power of λ\* and the target kill rate of the sampler. A missing key, an unknown key, a wrong type or an out-of-range value raises `ValueError`.

`seed_for` builds a `SeedSequence` from the master seed and a stable hash of the mutant id and the setting key. The same-letter keys are one letter, so their seeds stay the same as before the mixed settings. We use `zlib.crc32`, not Python's `hash`, because `hash` changes between runs. `load_config` raises `ValueError` for an unknown key.

## `analysis.py` (part 6)

```python
def mutant_count_table(results: pd.DataFrame) -> pd.DataFrame: ...
def regime(p: np.ndarray, q: np.ndarray, n: float) -> Literal["regular", "sparse", "disjoint"]: ...
def prediction_pairs(results: pd.DataFrame) -> pd.DataFrame: ...
def prediction_accuracy(results: pd.DataFrame) -> pd.DataFrame: ...
def budget_sufficiency(results: pd.DataFrame, qubits: Mapping[str, int],
                       budgets: Sequence[str] = ("2^(n+1)", "100", "1e4", "1e5")) -> pd.DataFrame: ...
def setting_catch_counts(results: pd.DataFrame, circuit: str, label: str | None = None) -> pd.Series: ...
def best_settings(results: pd.DataFrame) -> pd.DataFrame: ...
def best_mixed_setting(results: pd.DataFrame, mutant_id: str) -> str | None: ...
def false_kill_chance(alpha: float, n_tests: int) -> float: ...
def false_kill_table(qubits: Sequence[int], alpha: float) -> pd.DataFrame: ...
def shot_cost_table(qubits: Mapping[str, int], budgets: Sequence[str] = ...) -> pd.DataFrame: ...
```

- **Regimes.** A pair is `disjoint` if p and q share no outcome with nonzero probability. It is `regular` if every outcome with p + q > 0 has expected count n(p + q)/2 of at least 5 at n = n̂. Otherwise it is `sparse`.
- **`prediction_pairs`** returns the rows with a finite n̂ and a sampler result, with n̂ and n\* as numbers (`inf` for a right-censored n\*) and the ratio n\*/n̂ (empty for a censored n\*). `prediction_accuracy` and the figures F1, F2 and F5 share it.
- **`prediction_accuracy`** pools all 3^n settings. It gives one row per regime with, by regime, the median and quartiles of n\*/n̂, the share of pairs with 0.5 ≤ n\*/n̂ ≤ 2, and the Spearman rank correlation of n\* and n̂. It uses only pairs with a finite n̂ and an uncensored n\*. It reports the left and right censored pairs as separate counts.
- **`budget_sufficiency`** gives, per setting row and budget, the share of killable mutants with n̂ at most the budget. A budget is a number of shots for each setting. The rows are Z, X, Y and Mixed. Mixed takes each mutant's smallest n̂ over its 3^n − 3 mixed settings. It has the columns `basis`, `budget`, `killed`, `killable` and `share`. A killable mutant has a finite n̂ in at least one setting. The budget 2^(n+1) uses the qubit count of each circuit.
- **`setting_catch_counts`** counts, for each setting of one circuit, the mutants with a finite n̂, optionally of one class. **`best_settings`** gives per circuit the mixed setting that can kill the most mixed-basis-only mutants, and the Z, X or Y setting that can kill the most mutants. A tie goes to Z, X, Y in that order, and to the mixed settings from A to Z. **`best_mixed_setting`** gives the mixed setting with the smallest n̂ of one mutant.
- **`false_kill_chance`** is 1 − (1 − α)^tests, the chance that independent tests falsely kill an equivalent mutant. **`shot_cost_table`** gives the total shots when each of the 3^n settings gets the budget.
- **`mutant_count_table`** gives one row per circuit and four columns: equivalent, Z-killable, Z-blind, mixed-basis-only. The index is the circuit and the columns are the four label values. It is a description of the data and tests no hypothesis.
- Every function is pure. It reads a DataFrame and returns one.

## `figures.py`

It turns the analysis outputs into six figures. It has no logic beyond plotting. It uses matplotlib 3.11.2 only. Each `fig_*` function also takes `size` and `font`, so `report.py` draws the column and slide versions with the same code.

```python
def fig_predicted_vs_measured(df: pd.DataFrame, title: bool) -> Figure: ...   # F1
def fig_error_by_regime(df: pd.DataFrame, title: bool) -> Figure: ...         # F2
def fig_budget_sufficiency(df: pd.DataFrame, title: bool) -> Figure: ...      # F3
def fig_mutant_classes(df: pd.DataFrame, title: bool) -> Figure: ...          # F4
def fig_kill_curve(df: pd.DataFrame, kill_rates: pd.DataFrame, title: bool) -> Figure: ...  # F5
def fig_setting_grid(df: pd.DataFrame, title: bool) -> Figure: ...           # F6
def save_all(run_id: str, *, runs_dir: Path) -> None: ...
```

Rules for every figure:

- Each `fig_*` function is pure. It reads a DataFrame and returns a `Figure`. It writes nothing and does not call `plt.show`.
- `title=False` gives the same figure without the in-figure title. Nothing else changes.
- The width is 6.5 in for a full figure and 3.3 in for a half figure. The font is sans-serif at 10 pt.
- The basis colours are fixed for all figures. We use the Okabe-Ito palette, with one colour each for Z, X and Y. The mixed settings use the pink of the mixed-basis-only class.
- Bars carry one hatch per class or setting row, and curves one line style and marker each, so the figures stay readable in greyscale.
- Axis labels use plain units: "shots per setting" for shots, and "dimensionless" for ratios.
- Any jitter uses fixed offsets from a fixed sequence, so a figure looks the same each time we draw it. We make no random generator here.
- The pooled versions only, except F6, which shows one circuit.
- A function raises `ValueError` if a column it needs is missing.

`save_all(run_id)` reads `results.csv` and the kill rates from the run folder in `runs_dir`, draws all six figures twice (with and without title), and writes each one as PDF and PNG. The PNG has 300 dpi. It writes into `<runs_dir>/<run_id>/figures/titled/` and `<runs_dir>/<run_id>/figures/untitled/`. It also writes the F4 data as a CSV and a LaTeX table into `<runs_dir>/<run_id>/figures/tables/`. It raises `FileExistsError` if the `figures/` folder of that run already exists. A run folder without `figures/` is fine. The command line passes `runs_dir` as `data/runs` inside the project, whatever the current directory is.

| Figure | Inputs | What it shows |
|---|---|---|
| F1 | `results.csv` | Log-log scatter in three panels (regular, sparse, disjoint) with shared axes. Measured n\* against predicted n̂. The line y = x is solid. The band between y = 0.5x and y = 2x is shaded. Points are coloured by setting row (Z, X, Y and pink Mixed), with one marker each. A right-censored n\* is a filled upward triangle on the top edge. A left-censored n\* is a hollow upward triangle at its finite n\*. Each panel corner shows the pair count, the share inside the band, and Spearman ρ. |
| F2 | `results.csv` | One boxplot of n\*/n̂ per regime on a log y axis, with all 3^n settings pooled. A line at 1, the band from 0.5 to 2, and jittered points coloured by setting row. The pair count is under each box. |
| F3 | `results.csv` | Grouped bars of the share of killable mutants killed at 2^(n+1), 100, 10^4 and 10^5 shots per setting. One hatched bar each for Z, X and Y and a pink Mixed bar with its own hatch, with all circuits pooled. The y range is 0 to 100 percent. A note says that 2^(n+1) uses the qubit count of each circuit. |
| F4 | `results.csv` | Stacked horizontal bars of the mutant count per circuit and class: equivalent, Z-killable, Z-blind, mixed-basis-only (pink). Each class has its own hatch. Each bar shows its total. |
| F5 | the kill rates, `results.csv` (passed as the two DataFrames `kill_rates` and `df`) | Kill rate against shots on a log x axis, one curve per same-letter setting and one pink curve for the best mixed setting, for Bell Mutant A (`bell/insert/after1-q0/S`). A line at 0.95. A dashed vertical line at n̂ for each curve, and a dot at n\*. |
| F6 | `results.csv` | A grid of all 3^n settings of cluster4 (or of the circuit with the most mixed-basis-only mutants). Rows are the letters on the first half of the wires, columns on the rest. The shade is the share of the circuit's mixed-basis-only mutants that the setting can kill. The best three settings carry a frame and their rank. |

The titles and axis labels are fixed text:

| Figure | Title | X label | Y label |
|---|---|---|---|
| F1 | Measured against predicted shots to kill, by regime | Predicted shots to kill, n̂ (shots per setting) | Measured shots to kill, n\* (shots per setting, 95% kill rate) |
| F2 | Prediction error by regime, all settings pooled | Regime | Ratio n\*/n̂ (dimensionless) |
| F3 | Share of killable mutants killed within each shot budget | Shot budget (shots per setting) | Killable mutants killed (%) |
| F4 | Mutant classes by circuit | Mutants (count) | Benchmark circuit |
| F5 | Kill rate against shots, Bell mutant A (S inserted after H) | Shots per setting, n (log scale) | Kill rate (share of 200 seeded runs that reject the original, α = 0.05) |
| F6 | Mutants each measurement setting can kill | Setting on wires … | Setting on wires … |

In F5 the Z basis has no n̂ and no n\*, since Mutant A has Δ = 0 in Z. We draw its curve and no marker.

## `report.py`

```python
def save_report_assets(run_id: str, *, runs_dir: Path) -> Path: ...
```

It writes `<runs_dir>/<run_id>/report_assets/` from the stored run only: `results.csv`, the kill rates and `config.toml`. It refuses if the folder exists. The folder holds:

- `figures/`: F1 at 7.0 in and F2 to F6 at the 3.5 in column width, 8 pt text, as PDF and PNG.
- `slides/`: the six figures at 16:9 with 14 pt text.
- `tables/`: Table II (n\*/n̂ by regime, all settings pooled), Table III (classes per circuit, best mixed and best same-letter setting), Table IV (Δ and n̂ of the bell-phase pair in each setting), Table V (budget table with Z, X, Y and Mixed rows), the shot cost table and the false-kill table, as LaTeX and CSV, plus the F6 data.
- `numbers.csv`: key numbers of the run with their meaning. `numbers` gives the study counts and `text_numbers` gives the other numbers the report text quotes: shares, operator counts, the X and Y split of the Z-blind mutants, the budget shares, the cluster4 Pauli and S or T split, and the numbers of Bell mutant A.
- `CONTENTS.md`: what each file shows.

## Orchestration

`__main__.py` runs the parts in order for a config: benchmarks, mutants, classify, self-check, predict, sample, store, analyse. `python -m qmutation run --config configs/default.toml` is the main command. `python -m qmutation analyse --run <run_id>` redoes part 6 from stored results. Each stage module is imported when the command starts. If one is not built yet, the command prints which ones and exits with code 1. A run ends with the same step as `analyse`: it prints the mutant-count table and calls `save_all` and `save_report_assets`. A run fails before any work if its run folder already exists.
