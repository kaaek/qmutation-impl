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
```

`Circuit` is immutable, so a mutant never changes its parent. The gate names we allow are fixed in one table: H, X, Y, Z, S, T, Rz, CNOT, CZ, controlled phase, SWAP and Toffoli. We confirm each PennyLane operation name against the pinned version when we write the table. A gate with a wire outside `0..n_qubits-1`, a repeated wire, or an unknown name raises `ValueError`.

## `simulate.py`

The only module that imports PennyLane.

```python
def probabilities(circuit: Circuit, basis: Basis) -> np.ndarray: ...
def statevector(circuit: Circuit) -> np.ndarray: ...
```

- `probabilities` appends the basis change in time order, then returns the Z probabilities of all wires. The array has length 2^n and is ordered 00…0 to 11…1 with wire 0 leftmost. X adds H on every wire. Y adds S† and then H on every wire.
- `statevector` returns the complex state of the circuit with no basis change.
- The input is always the all-zero state.
- Output sums to 1 within 1e-9, or we raise `RuntimeError`.

## `benchmarks.py` (part 1)

```python
def list_benchmarks() -> list[str]: ...
def get_benchmark(name: str) -> Circuit: ...
```

Names: `bell`, `ghz3`, `qft3`, `grover2`, `dj3`, `adder2`, `teleport`. Teleportation uses deferred measurement, so it has no mid-circuit measurement. Each circuit has at most five qubits. An unknown name raises `KeyError`. `get_benchmark("bell")` returns `[H(0), CNOT(0,1)]` on 2 qubits.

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
- Which gates we may insert and replace with is a table in this module. We fix it before the first full run and record it in the manifest.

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
    p: dict[Basis, np.ndarray]
    q: dict[Basis, np.ndarray]
    delta: dict[Basis, float]
    infidelity: float            # 1 - |<psi|phi>|^2

def classify(original: Circuit, mutant: Circuit, tol: float = 1e-9) -> Classification: ...
def self_check(items: Sequence[Classification], tol: float = 1e-9) -> None: ...
```

`classify` does four jobs.

1. **Equivalence.** The mutant is equivalent if its state equals the original state up to a global phase. We test `1 - |<psi|phi>|^2 <= tol`. The input is the all-zero state.
2. **Per-basis zero test.** In each basis b, `delta[b] <= tol` means the basis cannot see the mutant. The predictor then says "never".
3. **State-level check.** A mutant can have Δ = 0 in Z, X and Y while its state differs. The fidelity check catches it, and the label is `MIXED_ONLY`. It is not counted as equivalent.
4. **Label.** We apply the rules in this order: equivalent; `Z_KILLABLE` if Δ in Z is above tol; `Z_BLIND` if Δ in X or Y is above tol; otherwise `MIXED_ONLY`.

`self_check` raises `ClassifierInconsistency` if any of these fails:

- Every `EQUIVALENT` item has Δ ≤ tol in all three bases.
- Every non-equivalent item has Δ > tol in some basis, or is labelled `MIXED_ONLY`.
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
- The sampler is never called for a basis with Δ ≤ tol.
- `ValueError` if p or q is not a distribution, or the grid is not increasing.

## `store.py`

```python
def write_results(run_dir: Path, rows: pd.DataFrame) -> None: ...
def read_results(run_dir: Path) -> pd.DataFrame: ...
def write_counts(run_dir: Path, circuit: str, counts: dict[str, np.ndarray]) -> None: ...
def read_counts(run_dir: Path, circuit: str) -> dict[str, np.ndarray]: ...
def write_manifest(run_dir: Path, config: Config) -> None: ...
```

`write_results` checks the column names and types against the schema in [data-and-reproducibility.md](data-and-reproducibility.md). It raises `ValueError` on a missing column. It never overwrites an existing run folder and raises `FileExistsError` instead.

## `config.py` and `seeding.py`

```python
def load_config(path: Path) -> Config: ...
def seed_for(master_seed: int, mutant_id: str, basis: Basis) -> np.random.SeedSequence: ...
```

`seed_for` builds a `SeedSequence` from the master seed and a stable hash of the mutant id and the basis. We use `zlib.crc32`, not Python's `hash`, because `hash` changes between runs. `load_config` raises `ValueError` for an unknown key.

## `analysis.py` (part 6)

```python
def mutant_count_table(results: pd.DataFrame) -> pd.DataFrame: ...
def regime(p: np.ndarray, q: np.ndarray, n: float) -> Literal["regular", "sparse", "disjoint"]: ...
def prediction_accuracy(results: pd.DataFrame) -> pd.DataFrame: ...
def budget_sufficiency(results: pd.DataFrame, qubits: Mapping[str, int],
                       budgets: Sequence[str] = ("100", "2^(n+1)", "1e4", "1e5")) -> pd.DataFrame: ...
```

- **Regimes.** A pair is `disjoint` if p and q share no outcome with nonzero probability. It is `regular` if every outcome with p + q > 0 has expected count n(p + q)/2 of at least 5 at n = n̂. Otherwise it is `sparse`.
- **`prediction_accuracy`** gives, by regime, the median and quartiles of n\*/n̂, the share of pairs with 0.5 ≤ n\*/n̂ ≤ 2, and the Spearman rank correlation of n\* and n̂. It uses only pairs with a finite n̂ and an uncensored n\*. It reports the censored pairs as separate counts.
- **`budget_sufficiency`** gives, per basis and budget, the share of killable mutants with n̂ at most the budget. A killable mutant has a finite n̂ in at least one of Z, X, Y. The budget 2^(n+1) uses the qubit count of each circuit.
- **`mutant_count_table`** gives one row per circuit and four columns: equivalent, Z-killable, Z-blind, mixed-basis-only. It is a description of the data and tests no hypothesis.
- Every function is pure. It reads a DataFrame and returns one.

`figures.py` takes these outputs and writes the n̂ against n\* plot, split by regime. It has no logic beyond plotting.

## Orchestration

`__main__.py` runs the parts in order for a config: benchmarks, mutants, classify, self-check, predict, sample, store, analyse. `python -m qmutation run --config configs/default.toml` is the main command. `python -m qmutation analyse --run <run_id>` redoes part 6 from stored results.
