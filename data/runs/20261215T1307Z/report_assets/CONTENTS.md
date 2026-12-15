# Report and slide assets of run 20261215T1307Z

Built by `python -m qmutation analyse --run 20261215T1307Z` from this run folder only.
Settings: each wire is measured in X, Y or Z, so a circuit on n qubits has 3^n
settings. Z, X and Y mean that letter on every wire; Mixed means the other 3^n - 3.
A budget is a number of shots for each setting.

## figures/ (report, PDF and PNG, 8 pt text)
- f1_predicted_vs_measured_wide: n* against n̂ by regime, every setting (7.0 in).
- f2_error_by_regime_col: n*/n̂ by regime, all settings pooled (3.5 in).
- f3_budget_sufficiency_col: share of killable mutants killed per budget, Z, X, Y and Mixed (3.5 in).
- f4_mutant_classes_col: mutants per circuit and class (3.5 in).
- f5_kill_curve_col: kill rate against shots, Bell mutant A, with its best mixed setting (3.5 in).
- f6_setting_grid_col: share of the 95 mixed-basis-only mutants of cluster4 each of its 81 settings can kill (3.5 in).

## slides/ (16:9, 14 pt text)
The same six figures, named slide_f1 to slide_f6.

## tables/ (LaTeX booktabs and CSV)
- table_ii_prediction_error: n*/n̂ by regime, all settings pooled.
- table_iii_mutant_classes: mutants per circuit and class, best mixed and best same-letter setting.
- table_iv_bell_phase_pair: Δ and n̂ of bell_phase/flip_angle/g3 in each setting.
- table_v_budget: killable mutants predicted to be killed per setting row and budget.
- table_shot_cost: total shots when every setting gets the budget.
- table_false_kill: chance of a false kill when every setting is tested.
- setting_grid_cluster4.csv: the data of F6.

## numbers.csv
Key numbers of the run with their meaning.
