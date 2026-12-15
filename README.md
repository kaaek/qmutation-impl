# qmutation-impl

Implementation of the EECE 435 study "Which Quantum Bugs Do Measured Counts Catch, in Which Bases and with How Many Shots?".

We ask one question. Can we predict the shots a single-gate mutant needs from the exact output distributions of the original circuit and the mutant? We generate all single-gate mutants of ten small benchmark circuits. We classify each mutant exactly with PennyLane, in the Z, X and Y bases and in all 3^n mixed per-wire settings. We predict its shot count and check the prediction against seeded sampling.

Documentation comes first, code follows. Start with [docs/](docs/README.md).
