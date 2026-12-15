"""Report and slide assets of one run: tables, column-width figures and key numbers.

Every number comes from the stored run folder: results.csv, the kill rates and
config.toml. save_report_assets writes them to <run>/report_assets/.
"""

import math
import tomllib
from pathlib import Path

import pandas as pd

from qmutation import figures as fg
from qmutation import store
from qmutation.analysis import (
    BAND,
    BASES,
    BUDGETS,
    LABELS,
    MIXED,
    REGIMES,
    SETTING_ROWS,
    _numeric,
    best_mixed_setting,
    best_settings,
    budget_sufficiency,
    false_kill_table,
    mutant_count_table,
    prediction_accuracy,
    prediction_pairs,
    setting_catch_counts,
    shot_cost_table,
)
from qmutation.circuits import full_setting, is_mixed
from qmutation.predictor import lambda_star

ASSETS = "report_assets"
COLUMN = 3.5  # IEEE column width in inches
WIDE = 7.0  # IEEE text width in inches
REPORT_FONT = 8
SLIDE_SIZE = (9.0, 5.0625)  # 16:9
SLIDE_FONT = 14
PAIR = "bell_phase/flip_angle/g3"  # the mixed pair of the report
LONG_NAMES = {
    "adder2": "2-bit adder",
    "bell": "Bell state",
    "bell_phase": "Bell state with Rz(π/2) phase",
    "cluster4": "Cluster state",
    "dj3": "Deutsch–Jozsa",
    "ghz3": "GHZ state",
    "ghz4_phase": "GHZ state with Rz(π/2) phase",
    "grover2": "Grover search",
    "qft3": "Quantum Fourier transform",
    "teleport": "State teleportation",
}
BUDGET_TEX = {"2^(n+1)": "$2^{n+1}$", "100": "100", "1e4": "$10^4$", "1e5": "$10^5$"}
REGIME_NAMES = {"regular": "Regular", "sparse": "Sparse", "disjoint": "Disjoint"}
# \resizebox shrinks a table to the column only when it is too wide (needs graphicx).
SHRINK = "\\resizebox{\\ifdim\\width>\\columnwidth\\columnwidth\\else\\width\\fi}{!}{%\n"


def short_name(circuit: str) -> str:
    """The circuit id with hyphens, as the figures show it: bell_phase to bell-phase."""
    return circuit.replace("_", "-")


def long_name(circuit: str, n_qubits: int) -> str:
    """The full circuit name with its qubit count, as the tables show it."""
    return f"{LONG_NAMES.get(circuit, short_name(circuit))} ({n_qubits} qubits)"


def tex(text: object) -> str:
    """Escape text for LaTeX and set Rz(π/2) and the en dash in LaTeX."""
    out = str(text).replace("\\", "\\textbackslash{}")
    for a, b in (("_", "\\_"), ("%", "\\%"), ("&", "\\&"), ("#", "\\#")):
        out = out.replace(a, b)
    return out.replace("Rz(π/2)", "$R_z(\\pi/2)$").replace("–", "--")


def _pct(value: float, digits: int = 1) -> str:
    return f"{100 * value:.{digits}f}\\%"


def _thousands(value: int) -> str:
    return f"{value:,}".replace(",", "{,}")


def _tabular(spec: str, header: list[str], body: list[list[str]],
             rules_before: set[int] | None = None, top: list[str] | None = None) -> str:
    """Build a booktabs tabular. rules_before holds body row numbers that get a midrule."""
    lines = [f"\\begin{{tabular}}{{{spec}}}", "\\toprule", *(top or [])]
    lines += [" & ".join(header) + " \\\\", "\\midrule"]
    for i, row in enumerate(body):
        if rules_before and i in rules_before:
            lines.append("\\midrule")
        lines.append(" & ".join(row) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


def _qubits(results: pd.DataFrame) -> dict[str, int]:
    return {c: int(n) for c, n in results.groupby("circuit")["n_qubits"].first().items()}


def table_prediction_error(results: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Table II: n*/n̂ by regime with all 3^n settings pooled."""
    acc = prediction_accuracy(results)
    body = []
    for _, row in acc.iterrows():
        name = REGIME_NAMES[row["regime"]]
        if row["n_pairs"] == 0:
            body.append([name, "all $3^n$", "0", "n/a",
                         f"n/a ({int(row['n_left_censored'])} left-censored)"])
        else:
            body.append([name, "all $3^n$", str(int(row["n_pairs"])), f"{row['median']:.2f}",
                         _pct(row["share_in_band"])])
    header = ["Regime", "Settings", "Pairs", "Median $n^*/\\hat{n}$",
              f"In $[{BAND[0]}, {BAND[1]:g}]$"]
    return acc, _tabular("llrrr", header, body)


def table_mutant_classes(results: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Table III: mutants per circuit and class, with the two best-setting columns."""
    counts = mutant_count_table(results)
    best = best_settings(results)
    qubits = _qubits(results)
    table = counts.join(best[["mixed_only", "best_mixed", "best_mixed_caught", "best_same",
                              "best_same_killable"]])
    table["total"] = counts.sum(axis=1)
    body = []
    for circuit, row in table.iterrows():
        mixed = "--" if pd.isna(row["best_mixed"]) else \
            f"{row['best_mixed']} ({int(row['best_mixed_caught'])}/{int(row['mixed_only'])})"
        same = "--" if pd.isna(row["best_same"]) else \
            f"{row['best_same']} ({int(row['best_same_killable'])})"
        body.append([tex(long_name(str(circuit), qubits[str(circuit)])),
                     *(str(int(row[k])) for k in LABELS), mixed, same, str(int(row["total"]))])
    sums = counts.sum()
    body.append(["\\textbf{Total}", *(f"\\textbf{{{int(sums[k])}}}" for k in LABELS), "--", "--",
                 f"\\textbf{{{int(sums.sum())}}}"])
    header = ["Circuit", "Equiv.", "Z-killable", "Z-blind", "\\shortstack{Mixed-\\\\basis-only}",
              "\\shortstack{Best mixed setting\\\\(caught / mixed-only)}",
              "\\shortstack{Best same-letter\\\\setting (killable)}", "Total"]
    text = _tabular("lrrrrllr", header, body, rules_before={len(body) - 1})
    return table, SHRINK + text.rstrip("\n") + "}\n"


def table_pair(results: pd.DataFrame, mutant_id: str = PAIR) -> tuple[pd.DataFrame, str]:
    """Table IV: Δ and n̂ of the bell-phase flip-angle pair in each of its settings."""
    part = results[results["mutant_id"] == mutant_id]
    if part.empty:
        return pd.DataFrame(columns=["setting", "delta", "n_hat"]), ""
    n_qubits = int(part["n_qubits"].iloc[0])
    table = pd.DataFrame({
        "setting": [full_setting(s, n_qubits) for s in part["basis"]],
        "delta": part["delta"].to_numpy(),
        "n_hat": _numeric(part["n_hat"]).to_numpy(),
    })
    body = [[r.setting, f"{r.delta:.3g}" if r.delta > 1e-9 else "0",
             "never" if math.isinf(r.n_hat) else f"{r.n_hat:.2f}"] for r in table.itertuples()]
    return table, _tabular("lrr", ["Setting", "$\\Delta$", "$\\hat{n}$"], body)


def table_budget(results: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Table V: killable mutants predicted to be killed per setting row and budget."""
    qubits = _qubits(results)
    table = budget_sufficiency(results, qubits, BUDGETS)
    killable = int(table["killable"].iloc[0]) if len(table) else 0
    smallest, largest = 2 ** (min(qubits.values()) + 1), 2 ** (max(qubits.values()) + 1)
    names = {**{b: b for b in BASES}, MIXED: "Mixed (best of $3^n - 3$)"}
    body = []
    for name in SETTING_ROWS:
        part = table[table["basis"] == name].set_index("budget")
        body.append([names[name], *(f"{int(part.loc[b, 'killed'])} ({_pct(part.loc[b, 'share'])})"
                                    for b in BUDGETS)])
    header = ["Setting", *(f"{BUDGET_TEX[b]} ({smallest} to {largest})" if b == "2^(n+1)"
                           else BUDGET_TEX[b] for b in BUDGETS)]
    top = [f" & \\multicolumn{{4}}{{c}}{{Predicted killed, of {killable} killable "
           "(budget in shots per setting)} \\\\", "\\cmidrule(l){2-5}"]
    text = _tabular("lrrrr", header, body, rules_before={len(SETTING_ROWS) - 1}, top=top)
    return table, SHRINK + text.rstrip("\n") + "}\n"


def table_shot_cost(results: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Total shots per circuit when every one of its 3^n settings gets the budget."""
    table = shot_cost_table(_qubits(results), BUDGETS)
    body = [[tex(long_name(str(c), int(r["n_qubits"]))), str(int(r["n_qubits"])),
             str(int(r["settings"])), *(_thousands(int(r[b])) for b in BUDGETS)]
            for c, r in table.iterrows()]
    header = ["Circuit", "$n$", "$3^n$", *(BUDGET_TEX[b] for b in BUDGETS)]
    top = [" & & & \\multicolumn{4}{c}{Total shots, for a budget per setting of} \\\\",
           "\\cmidrule(l){4-7}"]
    text = _tabular("lrrrrrr", header, body, top=top)
    return table, SHRINK + text.rstrip("\n") + "}\n"


def table_false_kill(results: pd.DataFrame, alpha: float) -> tuple[pd.DataFrame, str]:
    """Chance that an equivalent mutant is falsely killed when every setting is tested."""
    table = false_kill_table(sorted(set(_qubits(results).values())), alpha)
    body = [[r.settings.replace("3^", "$3^") + ("$" if "3^" in r.settings else ""),
             str(r.n_tests), "$>$99.9\\%" if r.chance > 0.9995 else _pct(r.chance)]
            for r in table.itertuples()]
    header = ["Settings tested", "Tests", f"$1 - {1 - alpha:g}^{{\\mathrm{{tests}}}}$"]
    return table, _tabular("lrr", header, body)


def numbers(results: pd.DataFrame, alpha: float) -> pd.DataFrame:
    """Key numbers of the run, each with its meaning, for the report text."""
    rows: list[tuple[str, object, str]] = []

    def add(key: str, value: object, meaning: str) -> None:
        rows.append((key, value, meaning))

    counts = mutant_count_table(results)
    sums = counts.sum()
    total = int(sums.sum())
    qubits = _qubits(results)
    add("circuits", len(counts), "benchmark circuits")
    add("mutants", total, "all mutants")
    for label in LABELS:
        add(f"class[{label}]", int(sums[label]), f"{label} mutants (of all mutants)")
    non_eq = total - int(sums["equivalent"])
    add("non_equivalent", non_eq, "mutants that change the state")
    cells = len(results)
    add("cells", cells, "rows of results.csv: one per mutant and setting")
    add("settings_total", int(sum(3 ** n for n in qubits.values())),
        "settings summed over circuits (3^n each)")
    hat = _numeric(results["n_hat"])
    killable = results.assign(f=pd.Series(hat).apply(math.isfinite)).groupby("mutant_id")["f"].any()
    add("killable", int(killable.sum()), "mutants with a finite n_hat in some setting (of non-equivalent)")
    same = results[~results["basis"].map(is_mixed)]
    same_k = same.assign(f=_numeric(same["n_hat"]).apply(math.isfinite)).groupby("mutant_id")["f"].any()
    add("killable_same_letter", int(same_k.sum()), "mutants with a finite n_hat in Z, X or Y")
    mixed_rows = results[results["label"] == "mixed_basis_only"]
    caught = mixed_rows.assign(f=_numeric(mixed_rows["n_hat"]).apply(math.isfinite))
    add("mixed_caught_any", int(caught.groupby("mutant_id")["f"].any().sum()),
        "mixed-basis-only mutants that some mixed setting can kill")
    best = best_settings(results)
    for circuit, row in best.iterrows():
        if not pd.isna(row["best_mixed"]):
            add(f"best_mixed[{circuit}]", f"{row['best_mixed']} {int(row['best_mixed_caught'])}"
                f"/{int(row['mixed_only'])}", "best mixed setting, mixed-only mutants it can kill")
        add(f"best_same[{circuit}]", f"{row['best_same']} {int(row['best_same_killable'])}",
            "best same-letter setting, mutants it can kill")
    pairs = prediction_pairs(results)
    add("pairs", len(pairs), "cells with a finite n_hat and a sampler result")
    for censor in ("none", "left", "right"):
        add(f"pairs[{censor}]", int((pairs["censor"] == censor).sum()), f"{censor}-censored pairs")
    unc = pairs[pairs["censor"] == "none"]
    ratio = unc["ratio"]
    add("ratio_median", round(float(ratio.median()), 4) if len(unc) else "n/a",
        "median n*/n_hat over uncensored pairs")
    in_band = int(ratio.between(*BAND).sum())
    add("in_band", in_band, "uncensored pairs with n*/n_hat in [0.5, 2]")
    add("in_band_pct", round(100 * in_band / len(unc), 1) if len(unc) else "n/a",
        "share of uncensored pairs in [0.5, 2], percent")
    add("below_band", int((ratio < BAND[0]).sum()), "uncensored pairs below the band")
    add("above_band", int((ratio > BAND[1]).sum()), "uncensored pairs above the band")
    acc = prediction_accuracy(results).set_index("regime")
    for regime in REGIMES:
        r = acc.loc[regime]
        add(f"regime[{regime}].pairs", int(r["n_pairs"]), f"{regime}: uncensored pairs")
        add(f"regime[{regime}].left", int(r["n_left_censored"]), f"{regime}: left-censored pairs")
        for stat in ("median", "share_in_band", "spearman"):
            value = r[stat]
            add(f"regime[{regime}].{stat}", "n/a" if pd.isna(value) else round(float(value), 4),
                f"{regime}: {stat}")
    finite = results.assign(n_hat=hat)
    finite = finite[finite["n_hat"].apply(math.isfinite)]
    add("n_hat_median", round(float(finite["n_hat"].median()), 2), "median finite n_hat, all settings")
    for row_name in SETTING_ROWS:
        part = finite[finite["basis"].map(is_mixed)] if row_name == MIXED \
            else finite[finite["basis"] == row_name]
        add(f"n_hat_median[{row_name}]", round(float(part["n_hat"].median()), 2),
            f"median finite n_hat, {row_name}")
    per_mutant = finite.groupby("mutant_id")["n_hat"].min()
    add("best_n_hat_max", round(float(per_mutant.max()), 2),
        "largest best-setting n_hat over killable mutants (shots per setting)")
    if PAIR in set(results["mutant_id"]):
        pair = results[results["mutant_id"] == PAIR]
        add("pair_delta_max_same", float(pair[~pair["basis"].map(is_mixed)]["delta"].max()),
            "bell-phase pair: largest delta in Z, X, Y")
        add("pair_delta_XY", float(pair.loc[pair["basis"] == "XY", "delta"].iloc[0]),
            "bell-phase pair: delta in XY")
    if fg.MUTANT_A in set(results["mutant_id"]):
        mixed = best_mixed_setting(results, fg.MUTANT_A)
        cell = results[(results["mutant_id"] == fg.MUTANT_A) & (results["basis"] == mixed)]
        if not cell.empty:
            c = cell.iloc[0]
            add("mutant_a.best_mixed", mixed, "Bell mutant A: best mixed setting")
            add("mutant_a.best_mixed.n_hat", round(float(_numeric(cell["n_hat"]).iloc[0]), 2),
                "Bell mutant A: n_hat in its best mixed setting")
            add("mutant_a.best_mixed.n_star", c["n_star"], "Bell mutant A: n* in its best mixed setting")
    for r in false_kill_table(sorted(set(qubits.values())), alpha).itertuples():
        add(f"false_kill[{r.n_tests}]", round(100 * r.chance, 1),
            f"chance in percent that {r.n_tests} tests at alpha = {alpha} falsely kill "
            "an equivalent mutant (independent tests, no correction)")
    return pd.DataFrame(rows, columns=["id", "value", "meaning"])


def text_numbers(results: pd.DataFrame, kill_rates: pd.DataFrame, alpha: float) -> pd.DataFrame:
    """More numbers the report text quotes, each with its meaning, from the stored run only."""
    rows: list[tuple[str, object, str]] = []

    def add(key: str, value: object, meaning: str) -> None:
        rows.append((key, value, meaning))

    def pct(part: float, whole: float) -> float:
        return round(100 * part / whole, 1)

    counts = mutant_count_table(results)
    sums = counts.sum()
    total = int(sums.sum())
    non_eq = total - int(sums["equivalent"])
    first = results.groupby("mutant_id").first()
    for operator, n in first["operator"].value_counts().items():
        add(f"operator[{operator}]", int(n), f"{operator} mutants (of all mutants)")
    z_miss = non_eq - int(sums["z_killable"])
    add("z_miss", z_miss, "non-equivalent mutants that Z cannot kill")
    add("z_miss_pct", pct(z_miss, non_eq), "z_miss, percent of non-equivalent")
    add("z_killable_pct", pct(int(sums["z_killable"]), non_eq), "Z-killable, percent of non-equivalent")
    add("z_blind_pct", pct(int(sums["z_blind"]), non_eq), "Z-blind, percent of non-equivalent")
    same_k = int(first.index.isin(
        results[~results["basis"].map(is_mixed) & _numeric(results["n_hat"]).apply(math.isfinite)]
        ["mutant_id"]).sum())
    add("killable_same_letter_pct", pct(same_k, non_eq), "killable in Z, X or Y, percent of non-equivalent")
    add("same_letter_gain_pct", round(100 * (same_k / int(sums["z_killable"]) - 1)),
        "more mutants killable in Z, X or Y than in Z alone, percent")
    for circuit, row in counts.iterrows():
        add(f"z_blind[{circuit}]", int(row["z_blind"]), f"{circuit}: Z-blind mutants")
    if "cluster4" in counts.index and int(sums["mixed_basis_only"]):
        c4 = counts.loc["cluster4"]
        c4_non_eq = int(c4[["z_killable", "z_blind", "mixed_basis_only"]].sum())
        add("mixed_basis_only_pct[cluster4]", pct(int(c4["mixed_basis_only"]),
                                                  int(sums["mixed_basis_only"])),
            "cluster4 mixed-basis-only mutants, percent of all mixed-basis-only")
        add("non_equivalent[cluster4]", c4_non_eq, "cluster4 non-equivalent mutants")
        add("mixed_basis_only_pct_non_eq[cluster4]", pct(int(c4["mixed_basis_only"]), c4_non_eq),
            "cluster4 mixed-basis-only, percent of its non-equivalent mutants")

    killed = results.assign(f=_numeric(results["n_hat"]).apply(math.isfinite))
    z_blind_ids = set(results.loc[results["label"] == "z_blind", "mutant_id"])
    by = {b: set(killed[(killed["basis"] == b) & killed["f"] & killed["mutant_id"].isin(z_blind_ids)]
                 ["mutant_id"]) for b in ("X", "Y")}
    add("z_blind_killed[X]", len(by["X"]), "Z-blind mutants with a finite n_hat in X")
    add("z_blind_killed[Y]", len(by["Y"]), "Z-blind mutants with a finite n_hat in Y")
    add("z_blind_killed[both]", len(by["X"] & by["Y"]), "Z-blind mutants with a finite n_hat in X and in Y")
    add("z_blind_only[X]", len(by["X"] - by["Y"]), "Z-blind mutants killable in X but not in Y")
    add("z_blind_only[Y]", len(by["Y"] - by["X"]), "Z-blind mutants killable in Y but not in X")

    mixed = first[first["label"] == "mixed_basis_only"]
    add("mixed_infidelity_min", round(float(mixed["infidelity"].min()), 3), "mixed-basis-only: smallest infidelity")
    add("mixed_infidelity_median", round(float(mixed["infidelity"].median()), 3),
        "mixed-basis-only: median infidelity")
    add("mixed_infidelity_max", round(float(mixed["infidelity"].max()), 3), "mixed-basis-only: largest infidelity")
    for operator, n in mixed["operator"].value_counts().items():
        add(f"mixed_operator[{operator}]", int(n), f"mixed-basis-only mutants made by {operator}")
    inserts = mixed[mixed["operator"] == "insert"]
    gate = pd.Series(inserts.index.str.split("/").str[-1], index=inserts.index)
    for circuit in sorted(set(inserts["circuit"])):
        g = gate[inserts["circuit"] == circuit]
        add(f"mixed_insert_pauli[{circuit}]", int(g.isin(["X", "Y", "Z"]).sum()),
            f"{circuit}: mixed-basis-only mutants that insert X, Y or Z")
        add(f"mixed_insert_other[{circuit}]", int((~g.isin(["X", "Y", "Z"])).sum()),
            f"{circuit}: mixed-basis-only mutants that insert another gate (S or T)")

    pairs = prediction_pairs(results)
    add("left_censored_pct", pct(int((pairs["censor"] == "left").sum()), len(pairs)),
        "left-censored share of cells with a finite n_hat, percent")
    lam1 = lambda_star(1, alpha)
    add("lambda_star[1]", round(lam1, 2), "lambda* for nu = 1")
    add("lambda_star[3]", round(lambda_star(3, alpha), 2), "lambda* for nu = 3")
    add("n_hat_floor_disjoint", round(lam1 / 2, 1), "lambda*(1) / 2: smallest n_hat when delta = 2")
    grid_lo = float(kill_rates["n"].min())
    add("ratio_bound_left", round(grid_lo / (lam1 / 2), 2), "grid floor over lambda*(1) / 2")

    if PAIR in set(results["mutant_id"]):
        pair = results[results["mutant_id"] == PAIR]
        add("pair_infidelity", round(float(pair["infidelity"].iloc[0]), 3), "bell-phase pair: infidelity")
        mx = pair[pair["basis"].map(is_mixed)]
        add("pair_mixed_settings", len(mx), "bell-phase pair: mixed settings")
        add("pair_mixed_delta_zero", int((mx["delta"] <= 1e-9).sum()), "bell-phase pair: mixed settings with delta 0")
        add("pair_separating", " ".join(mx.loc[mx["delta"] > 1e-9, "basis"]),
            "bell-phase pair: mixed settings that separate the states")

    killed_mixed = killed[killed["basis"].map(is_mixed) & killed["f"]]["mutant_id"].nunique()
    add("killable_mixed", killed_mixed, "mutants with a finite n_hat in some mixed setting")
    killable = killed[killed["f"]]["mutant_id"].nunique()
    add("killable_not_mixed", killable - killed_mixed, "killable mutants with no finite n_hat in a mixed setting")
    best_max = float(_numeric(results["n_hat"]).replace(math.inf, math.nan).groupby(
        results["mutant_id"]).min().max())
    add("best_n_hat_max_whole_budget", math.ceil(best_max), "smallest whole budget that covers every killable mutant")
    add("fortz_ratio", round(1e4 / round(best_max), 1), "10^4 shots over round(best_n_hat_max)")
    qubits = _qubits(results)
    add("budget_2n1_min", 2 ** (min(qubits.values()) + 1), "smallest 2^(n+1) budget over circuits")
    add("budget_2n1_max", 2 ** (max(qubits.values()) + 1), "largest 2^(n+1) budget over circuits")
    table = budget_sufficiency(results, qubits, BUDGETS)
    for r in table.itertuples():
        add(f"budget_killed[{r.basis},{r.budget}]", int(r.killed), "killable mutants predicted to be killed")
        add(f"budget_share[{r.basis},{r.budget}]", round(100 * r.share, 1),
            "share of killable mutants predicted to be killed, percent")
    if "cluster4" in qubits:
        add("cost_all_settings[cluster4,100]", 3 ** qubits["cluster4"] * 100,
            "cluster4: total shots with 100 shots in each of its 3^n settings")
    add("cost_zxy[100]", 3 * 100, "total shots with 100 shots in each of Z, X and Y")

    mixed_s = best_mixed_setting(results, fg.MUTANT_A) \
        if fg.MUTANT_A in set(results["mutant_id"]) else None
    if mixed_s:
        a = results[results["mutant_id"] == fg.MUTANT_A].set_index("basis")
        for basis in ("X", "Y", mixed_s):
            add(f"mutant_a[{basis}].n_star", a.loc[basis, "n_star"], f"Bell mutant A: n* in {basis}")
            add(f"mutant_a[{basis}].kill_rate_at_n_star", round(float(a.loc[basis, "kill_rate_at_n_star"]), 3),
                f"Bell mutant A: kill rate at n* in {basis}")
        add("mutant_a.delta", round(float(a.loc["X", "delta"]), 3), "Bell mutant A: delta in X")
        add("mutant_a.nu", int(a.loc["X", "nu"]), "Bell mutant A: nu in X")
        add("mutant_a.ratio", round(float(a.loc[mixed_s, "n_star"]) / float(_numeric(a.loc[[mixed_s], "n_hat"]).iloc[0]), 2),
            "Bell mutant A: n*/n_hat in its best mixed setting")
        curve = kill_rates[(kill_rates["mutant_id"] == fg.MUTANT_A) & (kill_rates["basis"] == mixed_s)]
        if not curve.empty:
            near = curve.iloc[(curve["n"] - 32).abs().argsort().iloc[0]]
            add("mutant_a.kill_rate_at_32", round(float(near["kill_rate"]), 3),
                f"Bell mutant A: kill rate in its best mixed setting at the grid point nearest 32 shots (n = {int(near['n'])})")
    return pd.DataFrame(rows, columns=["id", "value", "meaning"])


def _read_alpha(run_dir: Path) -> float:
    """Read the test level from the run's own config.toml."""
    with open(run_dir / "config.toml", "rb") as f:
        return float(tomllib.load(f)["alpha"])


CONTENTS = """# Report and slide assets of run {run_id}

Built by `python -m qmutation analyse --run {run_id}` from this run folder only.
Settings: each wire is measured in X, Y or Z, so a circuit on n qubits has 3^n
settings. Z, X and Y mean that letter on every wire; Mixed means the other 3^n - 3.
A budget is a number of shots for each setting.

## figures/ (report, PDF and PNG, 8 pt text)
- f1_predicted_vs_measured_wide: n* against n̂ by regime, every setting (7.0 in).
- f2_error_by_regime_col: n*/n̂ by regime, all settings pooled (3.5 in).
- f3_budget_sufficiency_col: share of killable mutants killed per budget, Z, X, Y and Mixed (3.5 in).
- f4_mutant_classes_col: mutants per circuit and class (3.5 in).
- f5_kill_curve_col: kill rate against shots, Bell mutant A, with its best mixed setting (3.5 in).
- f6_setting_grid_col: share of the {grid_total} mixed-basis-only mutants of {grid} each of its {grid_settings} settings can kill (3.5 in).

## slides/ (16:9, 14 pt text)
The same six figures, named slide_f1 to slide_f6.

## tables/ (LaTeX booktabs and CSV)
- table_ii_prediction_error: n*/n̂ by regime, all settings pooled.
- table_iii_mutant_classes: mutants per circuit and class, best mixed and best same-letter setting.
- table_iv_bell_phase_pair: Δ and n̂ of {pair} in each setting.
- table_v_budget: killable mutants predicted to be killed per setting row and budget.
- table_shot_cost: total shots when every setting gets the budget.
- table_false_kill: chance of a false kill when every setting is tested.
- setting_grid_{grid}.csv: the data of F6.

## numbers.csv
Key numbers of the run with their meaning.
"""


def save_report_assets(run_id: str, *, runs_dir: Path) -> Path:
    """Write the report tables and figures to <runs_dir>/<run_id>/report_assets/.

    We refuse if that folder exists. Return the folder.
    """
    run_dir = runs_dir / run_id
    out = run_dir / ASSETS
    if out.exists():
        raise FileExistsError(out)
    results = pd.read_csv(run_dir / "results.csv")
    kill_rates = pd.read_csv(store.kill_rates_path(run_dir))
    alpha = _read_alpha(run_dir)
    folders = {name: out / name for name in ("figures", "slides", "tables")}
    for folder in folders.values():
        folder.mkdir(parents=True)

    tables = {
        "table_ii_prediction_error": table_prediction_error(results),
        "table_iii_mutant_classes": table_mutant_classes(results),
        "table_iv_bell_phase_pair": table_pair(results),
        "table_v_budget": table_budget(results),
        "table_shot_cost": table_shot_cost(results),
        "table_false_kill": table_false_kill(results, alpha),
    }
    for stem, (frame, text) in tables.items():
        frame.to_csv(folders["tables"] / f"{stem}.csv", index=stem in (
            "table_iii_mutant_classes", "table_shot_cost"))
        if text:
            (folders["tables"] / f"{stem}.tex").write_text(text)
    grid, label = fg.grid_choice(results)
    grid_counts = setting_catch_counts(results, grid, label)
    grid_counts.rename("can_kill").to_csv(folders["tables"] / f"setting_grid_{grid}.csv")
    pd.concat([numbers(results, alpha), text_numbers(results, kill_rates, alpha)]).to_csv(
        out / "numbers.csv", index=False)

    report = {
        "f1_predicted_vs_measured_wide": fg.fig_predicted_vs_measured(
            results, False, size=(WIDE, 3.0), font=REPORT_FONT, legend_below=True,
            labels=False),
        "f2_error_by_regime_col": fg.fig_error_by_regime(
            results, False, size=(COLUMN, 2.8), font=REPORT_FONT),
        "f3_budget_sufficiency_col": fg.fig_budget_sufficiency(
            results, False, size=(COLUMN, 2.8), font=REPORT_FONT, note=False),
        "f4_mutant_classes_col": fg.fig_mutant_classes(
            results, False, size=(COLUMN, 3.4), font=REPORT_FONT, names=short_name),
        "f5_kill_curve_col": fg.fig_kill_curve(
            results, kill_rates, False, size=(COLUMN, 2.6), font=REPORT_FONT, labels=False),
        "f6_setting_grid_col": fg.fig_setting_grid(
            results, False, size=(COLUMN, 3.9), font=REPORT_FONT),
    }
    for stem, fig in report.items():
        fg.save(fig, folders["figures"], stem)
    slides = {
        "slide_f1_predicted_vs_measured": fg.fig_predicted_vs_measured(
            results, False, size=SLIDE_SIZE, font=SLIDE_FONT, legend_below=True,
            labels=False),
        "slide_f2_error_by_regime": fg.fig_error_by_regime(
            results, False, size=SLIDE_SIZE, font=SLIDE_FONT),
        "slide_f3_budget_sufficiency": fg.fig_budget_sufficiency(
            results, False, size=SLIDE_SIZE, font=SLIDE_FONT, note=False),
        "slide_f4_mutant_classes": fg.fig_mutant_classes(
            results, False, size=SLIDE_SIZE, font=SLIDE_FONT, names=short_name),
        "slide_f5_kill_curve": fg.fig_kill_curve(
            results, kill_rates, False, size=SLIDE_SIZE, font=SLIDE_FONT, labels=False),
        "slide_f6_setting_grid": fg.fig_setting_grid(
            results, False, size=SLIDE_SIZE, font=SLIDE_FONT),
    }
    for stem, fig in slides.items():
        fg.save(fig, folders["slides"], stem)

    grid_part = results[results["circuit"] == grid]
    grid_total = grid_part.loc[grid_part["label"] == label, "mutant_id"].nunique() if label \
        else grid_part.loc[grid_part["label"] != "equivalent", "mutant_id"].nunique()
    (out / "CONTENTS.md").write_text(CONTENTS.format(
        run_id=run_id, grid=grid, grid_total=grid_total,
        grid_settings=3 ** int(grid_part["n_qubits"].iloc[0]), pair=PAIR))
    return out
