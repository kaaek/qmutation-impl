# Architecture

We run one pipeline on a laptop. It reads ten benchmark circuits and makes all their single-gate mutants. It classifies each mutant exactly with PennyLane, predicts the shots it needs, and checks the prediction by seeded sampling. It writes a results store, tables and figures.

## Level 1: context

```mermaid
flowchart LR
  us["Us (two students)"] -->|run, read results| sys["Basis study pipeline"]
  sys -->|simulate circuits| pl["PennyLane simulator (default.qubit)"]
  sys -->|tables and figures| rep["Course report and slides"]
  lit["Muskit operators and prior studies"] -.->|define mutants, baselines| sys
```

| Box | Takes in | Gives out | Example |
|---|---|---|---|
| Us | Settings: shot grid, 200 repeats, α = 0.05 | A command to run | We start the run on Bell |
| Basis study pipeline | Circuits, mutant rules, settings | Results CSV, tables, figures | One row per mutant and basis |
| PennyLane (`default.qubit`) | A gate list and a basis | Probabilities or a state vector | Bell state (0.707, 0, 0, 0.707) |
| Muskit operators and prior studies | Nothing, they are background | The allowed one-gate edits | "Replace a gate", "insert S, T or Z" |
| Course report and slides | Tables and figures | The Q2 answer, the budget table, the count table | Plot of n* against n̂ (F1) |

## Level 2: containers

```mermaid
flowchart LR
  B["1 Benchmarks: 10 circuits as gate lists"] --> M["2 Mutant generator"]
  M --> C["3 Exact classifier"]
  C --> P["4 Shots predictor"]
  C --> S["5 Sampler: 200 seeded runs per point"]
  P --> A["6 Analysis"]
  S --> A
  C --> A
  C & S --> D[("Results store: CSV with seeds, raw counts")]
  D --> A
  A --> F["Tables and figures"]
```

| Part | Job | Module |
|---|---|---|
| 1 Benchmarks | Bell, GHZ-3, QFT-3, Grover-2, Deutsch–Jozsa-3, 2-bit adder, teleportation (deferred measurement), and three mixed-basis circuits: Bell with a phase, a 4-qubit cluster state and GHZ-4 with a phase. Input is the all-zero state. | `benchmarks` |
| 2 Mutant generator | One-gate edits: add, delete, replace, plus phase edits (insert S, T or Z; flip or shift an Rz angle). | `mutants` |
| 3 Exact classifier | Computes p and q in all 3^n per-wire settings and the two state vectors. Labels each mutant. | `classifier` |
| 4 Shots predictor | Computes n̂ = λ\*(ν) / Δ(p, q). | `predictor` |
| 5 Sampler | Draws counts, runs the chi-square test, records n\*. | `sampler` |
| 6 Analysis | Accuracy of n̂ against n\*, budget sufficiency, the mutant-count table. | `analysis` |

Supporting modules (`circuits`, `simulate`, `store`, `config`, `seeding`) are in [modules.md](modules.md).

## Data flow for one mutant and one basis

```mermaid
flowchart TD
  I1["Benchmark circuit, e.g. Bell"] -->|gate list| MG["2 Mutant generator"]
  MG -->|original and mutant gate lists| CL["3 Exact classifier"]
  CL -->|p and q in X, Y, Z| LB{"p equals q in every basis?"}
  LB -->|"yes, and states match: equivalent"| SK["Skip: no shots can kill it"]
  LB -->|"no"| PICK["For each basis: is Delta above 1e-9?"]
  PICK -->|"yes: p, q"| DEL["Delta(p, q) and nu"]
  DEL --> NH["4 Predictor: n-hat = lambda*(nu) / Delta"]
  PICK -->|"yes: p, q, seed"| SAM["5 Sampler: counts, chi-square, 200 runs per n"]
  PICK -->|"no: n-hat = never"| AN
  SAM -->|kill rate per n| NS["Smallest n with kill rate at least 0.95"]
  NH -->|n-hat| AN["6 Analysis"]
  NS -->|n*| AN
  CL -->|labels| AN
  AN --> Q2["Q2: how close is n-hat to n*?"]
```

We compute every setting for every non-equivalent mutant: each wire in X, Y or Z, so 3^n settings for n qubits. A setting with Δ at or below 10⁻⁹ gets n̂ = never and no sampling. The sampler only validates the predictor.

## Symbols

| Symbol | Meaning |
|---|---|
| p, q | Exact output distributions of the original and the mutant in one basis. One probability per outcome. |
| Δ(p, q) | Σ (pᵢ − qᵢ)² / (pᵢ + qᵢ), summed over outcomes with pᵢ + qᵢ > 0. It is 0 when p = q. Its largest value is 2. |
| ν | Degrees of freedom: the number of outcomes with nonzero probability in p or q, minus one. |
| λ\*(ν) | The noncentrality for which the chi-square test has power 0.95 at α = 0.05. It depends only on ν. λ\*(1) = 12.99, λ\*(3) = 17.17. |
| n̂ | Predicted shots per setting: λ\*(ν) / Δ(p, q). It is "never" when Δ is 0 within 10⁻⁹. |
| n\* | Measured shots: the smallest n on the grid where at least 95% of the 200 runs reject. |

## What each part takes in and gives out, with the Bell example

The circuit is Bell on two qubits: H on qubit 0, then CNOT(0, 1). Mutant A inserts S on qubit 0 after the H. It is a pure phase fault. Mutant B replaces the H by a Z. All numbers below come from the design. The sampler numbers come from one seeded run and show the shape, they are not results.

**Part 1, benchmarks.** In: a circuit name. Out: a gate list and the all-zero state. Bell gives `[H(0), CNOT(0,1)]` on 2 qubits, starting from |00⟩.

**Part 2, mutant generator.** In: a gate list. Out: mutant gate lists, each with one edit and an edit label. Mutant A is `[H(0), S(0), CNOT(0,1)]` ("insert S after gate 1"). Mutant B is `[Z(0), CNOT(0,1)]` ("replace gate 1 by Z").

**Part 3, exact classifier.** In: the original and one mutant. Out: p and q in Z, X, Y, and one label. The original state is (|00⟩ + |11⟩)/√2.

| Basis | p (original) | q, Mutant A | q, Mutant B |
|---|---|---|---|
| Z | (0.5, 0, 0, 0.5) | (0.5, 0, 0, 0.5) | (1, 0, 0, 0) |
| X | (0.5, 0, 0, 0.5) | (0.25, 0.25, 0.25, 0.25) | (0.25, 0.25, 0.25, 0.25) |
| Y | (0, 0.5, 0.5, 0) | (0.25, 0.25, 0.25, 0.25) | (0.25, 0.25, 0.25, 0.25) |

Mutant A has the state (|00⟩ + i|11⟩)/√2. Z gives Δ = 0, X and Y differ. The label is **Z-blind**. Mutant B has the state |00⟩. Z already differs. The label is **Z-killable**. If all states matched, the label would be **equivalent**. A fourth label, **mixed-basis-only**, covers mutants whose states differ but that Z, X and Y all miss. Neither example has it.

**Part 4, shots predictor.** In: p and q for one mutant and one basis. Out: n̂ or "never".

| Case | ν | Δ | λ\* | n̂ |
|---|---|---|---|---|
| A in X | 3 | 0.667 | 17.17 | 25.75 |
| B in Z | 1 | 0.667 | 12.99 | 19.49 |
| A in Z | none | 0 | none | never |

**Part 5, sampler.** In: p, q, the shot grid and a seed. Out: n\* and the kill rate at n\*. At each n we draw n counts from p and n counts from q. We run the chi-square test at α = 0.05 and repeat 200 times. Design example: A in X gives n\* = 19 (rate 0.95). A in Y gives 20 (0.97). B in Z gives 13 (0.96). B in X gives 19 (0.95).

**Part 6, analysis.** In: labels, n̂, n\*, the results CSV. Out: the Q2 answer, the budget-sufficiency table, the mutant-count table.

| Mutant, basis | Label | n̂ | n\* | n\* / n̂ |
|---|---|---|---|---|
| A, X | Z-blind | 25.75 | 19 | 0.74 |
| A, Y | Z-blind | 25.75 | 20 | 0.78 |
| A, Z | Z-blind | never | never | none |
| B, Z | Z-killable | 19.49 | 13 | 0.67 |
| B, X | Z-killable | 25.75 | 19 | 0.74 |

A basis kills a mutant at a budget when n̂ is at most the budget. For Bell, 2^(n+1) = 8 shots. The share of the two killable mutants that each basis kills:

| Basis | 8 shots | 100 shots | 10⁴ shots | 10⁵ shots |
|---|---|---|---|---|
| Z | 0 of 2 | 1 of 2 | 1 of 2 | 1 of 2 |
| X | 0 of 2 | 2 of 2 | 2 of 2 | 2 of 2 |
| Y | 0 of 2 | 2 of 2 | 2 of 2 | 2 of 2 |

With two mutants this only shows the layout. The real table uses all mutants of all ten circuits.

## Design choices that bind the code

- PennyLane `default.qubit` is the only simulator. Exact probabilities and state vectors come from it.
- The sampler draws counts from the exact distributions with NumPy's random generator. It does not simulate shots in PennyLane.
- All classification and prediction use the exact distributions. Only the sampler uses randomness.
- Every random draw comes from a stored seed.
