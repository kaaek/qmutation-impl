"""The five figures F1 to F5 and save_all. We plot here and compute nothing new."""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import NullFormatter

from qmutation.analysis import (
    BAND,
    BASES,
    LABELS,
    REGIMES,
    budget_sufficiency,
    mutant_count_table,
    prediction_accuracy,
    prediction_pairs,
)

FULL_WIDTH = 6.5
HALF_WIDTH = 3.3
FONT = {"font.family": "sans-serif", "font.size": 10}
DPI = 300
MUTANT_A = "bell/insert/after1-q0/S"
JITTER_STEP = 0.6180339887  # a fixed low-discrepancy sequence: no random generator

# Okabe-Ito. The three basis colours are the same in every figure.
BASIS_COLOURS = {"Z": "#0072B2", "X": "#D55E00", "Y": "#009E73"}
CLASS_COLOURS = {
    "equivalent": "#999999",
    "z_killable": "#E69F00",
    "z_blind": "#56B4E9",
    "mixed_basis_only": "#CC79A7",
}
CLASS_NAMES = {
    "equivalent": "Equivalent",
    "z_killable": "Z-killable",
    "z_blind": "Z-blind",
    "mixed_basis_only": "Mixed-basis-only",
}
BUDGET_NAMES = {"100": "100", "2^(n+1)": "$2^{n+1}$", "1e4": "$10^4$", "1e5": "$10^5$"}

TITLES = {
    "F1": "Measured against predicted shots to kill, by regime",
    "F2": "Prediction error by regime",
    "F3": "Share of killable mutants killed within each shot budget",
    "F4": "Mutant classes by circuit",
    "F5": "Kill rate against shots, Bell mutant A (S inserted after H)",
}
XLABELS = {
    "F1": "Predicted shots to kill, n̂ (shots per circuit)",
    "F2": "Regime",
    "F3": "Shot budget (shots per circuit)",
    "F4": "Mutants (count)",
    "F5": "Shots per circuit, n (log scale)",
}
YLABELS = {
    "F1": "Measured shots to kill, n* (shots per circuit, 95% kill rate)",
    "F2": "Ratio n*/n̂ (dimensionless)",
    "F3": "Killable mutants killed (%)",
    "F4": "Benchmark circuit",
    "F5": "Kill rate (share of 200 seeded runs that reject the original, α = 0.05)",
}

FIGURE_NAMES = {
    "F1": "f1_predicted_vs_measured",
    "F2": "f2_error_by_regime",
    "F3": "f3_budget_sufficiency",
    "F4": "f4_mutant_classes",
    "F5": "f5_kill_curve",
}


def _require(df: pd.DataFrame, columns: Sequence[str]) -> None:
    """Raise ValueError if a needed column is missing."""
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"table lacks columns: {', '.join(missing)}")


def _new_figure(width: float, height: float, title: str | None) -> Figure:
    """Make a figure on the Agg canvas with the shared style and an optional title."""
    fig = Figure(figsize=(width, height), layout="constrained")
    FigureCanvasAgg(fig)
    if title:
        fig.suptitle(title, fontsize=FONT["font.size"])
    return fig


def _jitter(count: int, width: float) -> np.ndarray:
    """Fixed offsets in [-width/2, width/2). The same call gives the same offsets."""
    return ((np.arange(1, count + 1) * JITTER_STEP) % 1.0 - 0.5) * width


def _stats_text(row: pd.Series) -> str:
    """Corner text of an F1 panel."""
    rho = "n/a" if pd.isna(row["spearman"]) else f"{row['spearman']:.2f}"
    share = "n/a" if pd.isna(row["share_in_band"]) else f"{100 * row['share_in_band']:.0f}%"
    return f"pairs: {int(row['n_pairs'])}\nin band: {share}\nρ = {rho}"


def fig_predicted_vs_measured(df: pd.DataFrame, title: bool) -> Figure:
    """F1: measured n* against predicted n̂, one panel per regime."""
    pairs = prediction_pairs(df)
    stats = prediction_accuracy(df).set_index("regime")
    finite = np.concatenate([pairs["n_hat"], pairs.loc[np.isfinite(pairs["n_star"]), "n_star"]])
    lo, hi = (10.0 ** np.floor(np.log10(finite.min())), 10.0 ** np.ceil(np.log10(finite.max()))) if len(finite) else (1.0, 1e4)

    fig = _new_figure(FULL_WIDTH, 4.8, TITLES["F1"] if title else None)
    axes = fig.subplots(1, 3, sharex=True, sharey=True)
    line = np.array([lo, hi])
    for ax, name in zip(axes, REGIMES):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.fill_between(line, BAND[0] * line, BAND[1] * line, color="0.85", lw=0)
        ax.plot(line, line, color="black", lw=1)
        part = pairs[pairs["regime"] == name]
        for basis in BASES:
            rows = part[part["basis"] == basis]
            done = rows[rows["censor"] == "none"]
            ax.scatter(done["n_hat"], done["n_star"], s=14, color=BASIS_COLOURS[basis])
            left = rows[rows["censor"] == "left"]
            ax.scatter(
                left["n_hat"], left["n_star"], s=22, marker="^", facecolors="none",
                edgecolors=BASIS_COLOURS[basis],
            )
            right = rows[rows["censor"] == "right"]
            ax.scatter(
                right["n_hat"], np.full(len(right), hi), s=22, marker="^",
                color=BASIS_COLOURS[basis], clip_on=False,
            )
        ax.set_title(name)
        ax.text(0.04, 0.96, _stats_text(stats.loc[name]), transform=ax.transAxes, va="top", ha="left")
    axes[1].set_xlabel(XLABELS["F1"])
    axes[0].set_ylabel(YLABELS["F1"])
    handles = [
        Line2D([], [], marker="o", ls="", color=BASIS_COLOURS[b], label=b) for b in BASES
    ]
    handles.append(Line2D([], [], marker="^", ls="", color="black", label="right-censored n*"))
    handles.append(
        Line2D([], [], marker="^", ls="", color="black", markerfacecolor="none", label="left-censored n*")
    )
    axes[2].legend(handles=handles, loc="lower right")
    return fig


def fig_error_by_regime(df: pd.DataFrame, title: bool) -> Figure:
    """F2: boxplots of n*/n̂ by regime and basis, with jittered points."""
    pairs = prediction_pairs(df)
    pairs = pairs[pairs["censor"] == "none"]
    fig = _new_figure(FULL_WIDTH, 4.0, TITLES["F2"] if title else None)
    ax = fig.subplots()
    ax.set_yscale("log")
    ax.axhspan(*BAND, color="0.88", lw=0)
    ax.axhline(1.0, color="black", lw=1)
    ticks, tick_labels = [], []
    for i, name in enumerate(REGIMES):
        first = 4 * i
        for j, basis in enumerate(BASES):
            pos = first + j
            ratio = pairs[(pairs["regime"] == name) & (pairs["basis"] == basis)]["ratio"].to_numpy()
            ticks.append(pos)
            tick_labels.append(f"{basis}\nn={len(ratio)}")
            if len(ratio) == 0:
                continue
            box = ax.boxplot(
                [ratio], positions=[pos], widths=0.6, patch_artist=True,
                showfliers=False, medianprops={"color": "black"},
            )
            box["boxes"][0].set_facecolor(BASIS_COLOURS[basis])
            box["boxes"][0].set_alpha(0.6)
            ax.scatter(pos + _jitter(len(ratio), 0.4), ratio, s=10, color=BASIS_COLOURS[basis])
        ax.text(
            first + 1, -0.2, name, transform=ax.get_xaxis_transform(), ha="center", va="top"
        )
    ax.set_xticks(ticks, tick_labels)
    ax.set_xlabel(XLABELS["F2"], labelpad=28)
    ax.set_ylabel(YLABELS["F2"])
    return fig


def fig_budget_sufficiency(df: pd.DataFrame, title: bool) -> Figure:
    """F3: grouped bars of the share of killable mutants killed within each budget."""
    _require(df, ["n_qubits"])
    qubits = df.groupby("circuit")["n_qubits"].first().to_dict()
    table = budget_sufficiency(df, qubits)
    budgets = list(dict.fromkeys(table["budget"]))
    fig = _new_figure(FULL_WIDTH, 4.0, TITLES["F3"] if title else None)
    ax = fig.subplots()
    width = 0.25
    for j, basis in enumerate(BASES):
        part = table[table["basis"] == basis].set_index("budget").loc[budgets]
        ax.bar(
            np.arange(len(budgets)) + (j - 1) * width, 100 * part["share"].fillna(0),
            width, color=BASIS_COLOURS[basis], label=basis,
        )
    ax.set_xticks(np.arange(len(budgets)), [BUDGET_NAMES.get(b, b) for b in budgets])
    ax.set_ylim(0, 100)
    ax.set_xlabel(XLABELS["F3"])
    ax.set_ylabel(YLABELS["F3"])
    ax.legend(title="Basis", loc="upper left", bbox_to_anchor=(1.01, 1.0))
    ax.text(
        0.0, -0.22, "The budget $2^{n+1}$ uses the qubit count of each circuit.",
        transform=ax.transAxes, va="top", ha="left",
    )
    return fig


def fig_mutant_classes(df: pd.DataFrame, title: bool) -> Figure:
    """F4: stacked horizontal bars of the mutant count per circuit and class."""
    counts = mutant_count_table(df)
    fig = _new_figure(HALF_WIDTH, 3.6, TITLES["F4"] if title else None)
    ax = fig.subplots()
    left = np.zeros(len(counts))
    for label in LABELS:
        ax.barh(
            counts.index, counts[label], left=left, color=CLASS_COLOURS[label],
            label=CLASS_NAMES[label],
        )
        left += counts[label].to_numpy()
    for y, total in enumerate(left):
        ax.text(total, y, f" {int(total)}", va="center", ha="left")
    ax.invert_yaxis()
    ax.margins(x=0.15)
    ax.set_xlabel(XLABELS["F4"])
    ax.set_ylabel(YLABELS["F4"])
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncols=2, frameon=False)
    return fig


def fig_kill_curve(df: pd.DataFrame, kill_rates: pd.DataFrame, title: bool) -> Figure:
    """F5: kill rate against shots for Bell mutant A, one curve per basis."""
    _require(df, ["mutant_id", "basis", "n_hat", "n_star"])
    _require(kill_rates, ["mutant_id", "basis", "n", "kill_rate"])
    curves = kill_rates[kill_rates["mutant_id"] == MUTANT_A]
    cells = prediction_pairs(df[df["mutant_id"] == MUTANT_A]).set_index("basis")
    if curves.empty:
        raise ValueError(f"no kill rates for {MUTANT_A}")
    fig = _new_figure(FULL_WIDTH, 5.5, TITLES["F5"] if title else None)
    ax = fig.subplots()
    ax.set_xscale("log")
    ax.axhline(0.95, color="black", lw=1)
    for basis in BASES:
        curve = curves[curves["basis"] == basis].sort_values("n")
        ax.plot(curve["n"], curve["kill_rate"], color=BASIS_COLOURS[basis], label=basis)
        if basis in cells.index:
            cell = cells.loc[basis]
            ax.axvline(cell["n_hat"], color=BASIS_COLOURS[basis], ls="--", lw=1)
            if np.isfinite(cell["n_star"]):
                rate = np.interp(cell["n_star"], curve["n"], curve["kill_rate"])
                ax.plot(cell["n_star"], rate, "o", color=BASIS_COLOURS[basis])
    ax.set_ylim(0, 1.05)
    ax.set_xlabel(XLABELS["F5"])
    ax.set_ylabel(YLABELS["F5"])
    ax.legend(title="Basis", loc="center right")
    return fig


def _latex_table(counts: pd.DataFrame) -> str:
    """Write the F4 counts as a LaTeX tabular."""
    header = ["Circuit", *(CLASS_NAMES[c] for c in counts.columns)]
    lines = [
        "\\begin{tabular}{l" + "r" * len(counts.columns) + "}",
        "\\toprule",
        " & ".join(header) + " \\\\",
        "\\midrule",
    ]
    for circuit, row in counts.iterrows():
        lines.append(" & ".join([str(circuit), *(str(int(v)) for v in row)]) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    return "\n".join(lines)


def save_all(
    run_id: str, *, runs_dir: Path
) -> None:
    """Write F1 to F5, with and without titles, as PDF and PNG, plus the F4 tables.

    Everything goes to <runs_dir>/<run_id>/figures/. We refuse if that folder exists.
    """
    out = runs_dir / run_id / "figures"
    if out.exists():
        raise FileExistsError(out)
    results = pd.read_csv(runs_dir / run_id / "results.csv")
    kill_rates = pd.read_csv(runs_dir / run_id / "kill_rates.csv")
    for sub in ("titled", "untitled", "tables"):
        (out / sub).mkdir(parents=True)
    for with_title, sub in ((True, "titled"), (False, "untitled")):
        figures = {
            "F1": fig_predicted_vs_measured(results, with_title),
            "F2": fig_error_by_regime(results, with_title),
            "F3": fig_budget_sufficiency(results, with_title),
            "F4": fig_mutant_classes(results, with_title),
            "F5": fig_kill_curve(results, kill_rates, with_title),
        }
        for key, fig in figures.items():
            for ext in ("pdf", "png"):
                fig.savefig(out / sub / f"{FIGURE_NAMES[key]}.{ext}", dpi=DPI)
    counts = mutant_count_table(results)
    counts.to_csv(out / "tables" / f"{FIGURE_NAMES['F4']}.csv")
    (out / "tables" / f"{FIGURE_NAMES['F4']}.tex").write_text(_latex_table(counts))
