"""The six figures F1 to F6 and save_all. We plot here and compute nothing new.

Every figure covers all 3^n settings of each circuit. Z, X and Y are the same-letter
settings; Mixed is the pooled mixed settings, drawn in pink with its own hatch.
Each figure function takes a size and a font size, so the same code draws the page,
column and slide versions. Hatches, markers and line styles keep them readable in
greyscale.
"""

from collections.abc import Callable, Sequence
from functools import wraps
from itertools import product
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

from qmutation import store
from qmutation.analysis import (
    BAND,
    BASES,
    LABELS,
    MIXED,
    REGIMES,
    SETTING_ROWS,
    best_mixed_setting,
    budget_sufficiency,
    mutant_count_table,
    prediction_accuracy,
    prediction_pairs,
    setting_catch_counts,
)
from qmutation.circuits import full_setting, is_mixed

FULL_WIDTH = 6.5
HALF_WIDTH = 3.3
FONT_SIZE = 10
FONT = {"font.family": "sans-serif", "font.size": FONT_SIZE}
DPI = 300
MUTANT_A = "bell/insert/after1-q0/S"
GRID_CIRCUIT = "cluster4"
JITTER_STEP = 0.6180339887  # a fixed low-discrepancy sequence: no random generator

# Okabe-Ito. The three basis colours are the same in every figure.
BASIS_COLOURS = {"Z": "#0072B2", "X": "#D55E00", "Y": "#009E73"}
CLASS_COLOURS = {
    "equivalent": "#999999",
    "z_killable": "#E69F00",
    "z_blind": "#56B4E9",
    "mixed_basis_only": "#CC79A7",
}
# The mixed settings use the pink of the mixed-basis-only class.
MIXED_COLOUR = CLASS_COLOURS["mixed_basis_only"]
SETTING_COLOURS = {**BASIS_COLOURS, MIXED: MIXED_COLOUR}
# One hatch per bar kind, so bars stay apart in greyscale. Mixed uses the same
# slash hatch in F3 and F4.
CLASS_HATCHES = {
    "equivalent": "..",
    "z_killable": "\\\\\\\\",
    "z_blind": "xx",
    "mixed_basis_only": "////",
}
SETTING_HATCHES = {"Z": "..", "X": "\\\\\\", "Y": "xx", MIXED: "////"}
SETTING_MARKERS = {"Z": "o", "X": "s", "Y": "D", MIXED: "P"}
SETTING_LINES = {"Z": ("-.", "^"), "X": ("-", "o"), "Y": (":", "s"), MIXED: ("--", "D")}
GRID_CMAP = LinearSegmentedColormap.from_list("mixed", ["#FBEAF3", MIXED_COLOUR, "#4A1533"])
CLASS_NAMES = {
    "equivalent": "Equivalent",
    "z_killable": "Z-killable",
    "z_blind": "Z-blind",
    "mixed_basis_only": "Mixed-basis-only",
}
BUDGET_NAMES = {"100": "100", "2^(n+1)": "$2^{n+1}$", "1e4": "$10^4$", "1e5": "$10^5$"}

TITLES = {
    "F1": "Measured against predicted shots to kill, by regime",
    "F2": "Prediction error by regime, all settings pooled",
    "F3": "Share of killable mutants killed within each shot budget",
    "F4": "Mutant classes by circuit",
    "F5": "Kill rate against shots, Bell mutant A (S inserted after H)",
    "F6": "Mutants each measurement setting can kill",
}
XLABELS = {
    "F1": "Predicted shots to kill, n̂ (shots per setting)",
    "F2": "Regime",
    "F3": "Shot budget (shots per setting)",
    "F4": "Mutants (count)",
    "F5": "Shots per setting, n (log scale)",
    "F6": "Setting on wire",  # completed with the wire numbers
}
YLABELS = {
    "F1": "Measured shots to kill, n* (shots per setting, 95% kill rate)",
    "F2": "Ratio n*/n̂ (dimensionless)",
    "F3": "Killable mutants killed (%)",
    "F4": "Benchmark circuit",
    "F5": "Kill rate (share of 200 seeded runs that reject the original, α = 0.05)",
    "F6": "Setting on wire",  # completed with the wire numbers
}

FIGURE_NAMES = {
    "F1": "f1_predicted_vs_measured",
    "F2": "f2_error_by_regime",
    "F3": "f3_budget_sufficiency",
    "F4": "f4_mutant_classes",
    "F5": "f5_kill_curve",
    "F6": "f6_setting_grid",
}
PAGE_SIZES = {
    "F1": (FULL_WIDTH, 4.8),
    "F2": (FULL_WIDTH, 4.0),
    "F3": (FULL_WIDTH, 4.0),
    "F4": (HALF_WIDTH, 3.6),
    "F5": (FULL_WIDTH, 5.5),
    "F6": (FULL_WIDTH, 6.5),
}


def _require(df: pd.DataFrame, columns: Sequence[str]) -> None:
    """Raise ValueError if a needed column is missing."""
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"table lacks columns: {', '.join(missing)}")


def style(font: float = FONT_SIZE) -> dict:
    """Matplotlib settings for one font size. PDF fonts are embedded as TrueType."""
    return {
        "font.family": "sans-serif", "font.size": font, "axes.labelsize": font,
        "axes.titlesize": font, "xtick.labelsize": font, "ytick.labelsize": font,
        "legend.fontsize": font, "legend.title_fontsize": font, "pdf.fonttype": 42,
        "hatch.linewidth": 0.6,
    }


def _styled(draw: Callable[..., Figure]) -> Callable[..., Figure]:
    """Run a figure function inside the style of its `font` argument."""
    @wraps(draw)
    def run(*args: object, font: float = FONT_SIZE, **kwargs: object) -> Figure:
        with matplotlib.rc_context(style(font)):
            return draw(*args, font=font, **kwargs)
    return run


def _new_figure(width: float, height: float, title: str | None,
                font: float = FONT_SIZE) -> Figure:
    """Make a figure on the Agg canvas with an optional title."""
    fig = Figure(figsize=(width, height), layout="constrained")
    FigureCanvasAgg(fig)
    if title:
        fig.suptitle(title, fontsize=font)
    return fig


def _jitter(count: int, width: float) -> np.ndarray:
    """Fixed offsets in [-width/2, width/2). The same call gives the same offsets."""
    return ((np.arange(1, count + 1) * JITTER_STEP) % 1.0 - 0.5) * width


def _setting_row(basis: pd.Series) -> pd.Series:
    """Map a basis column to its row: Z, X, Y or Mixed."""
    return basis.map(lambda s: MIXED if is_mixed(s) else s)


def _stats_text(row: pd.Series) -> str:
    """Corner text of an F1 panel."""
    if row["n_pairs"] == 0:
        return f"no uncensored pairs\n{int(row['n_left_censored'])} left-censored"
    rho = "n/a" if pd.isna(row["spearman"]) else f"{row['spearman']:.2f}"
    share = "n/a" if pd.isna(row["share_in_band"]) else f"{100 * row['share_in_band']:.0f}%"
    return f"pairs: {int(row['n_pairs'])}\nin band: {share}\nρ = {rho}"


@_styled
def fig_predicted_vs_measured(df: pd.DataFrame, title: bool,
                              size: tuple[float, float] = PAGE_SIZES["F1"],
                              font: float = FONT_SIZE, legend_below: bool = False,
                              labels: bool = True) -> Figure:
    """F1: measured n* against predicted n̂, one panel per regime, every setting.

    Mixed settings are drawn first, so the Z, X and Y points stay on top.
    """
    pairs = prediction_pairs(df)
    pairs["row"] = _setting_row(pairs["basis"])
    stats = prediction_accuracy(df).set_index("regime")
    finite = np.concatenate([pairs["n_hat"], pairs.loc[np.isfinite(pairs["n_star"]), "n_star"]])
    lo, hi = (10.0 ** np.floor(np.log10(finite.min())), 10.0 ** np.ceil(np.log10(finite.max()))) if len(finite) else (1.0, 1e4)
    dot = 4.0 * font / FONT_SIZE

    fig = _new_figure(*size, TITLES["F1"] if title else None, font)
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
        for row_name in (MIXED, *BASES):
            rows = part[part["row"] == row_name]
            colour = SETTING_COLOURS[row_name]
            done = rows[rows["censor"] == "none"]
            ax.scatter(done["n_hat"], done["n_star"], s=dot * 3,
                       color=colour, marker=SETTING_MARKERS[row_name], lw=0,
                       rasterized=True)
            left = rows[rows["censor"] == "left"]
            ax.scatter(
                left["n_hat"], left["n_star"], s=dot * 5, marker="^", facecolors="none",
                edgecolors=colour, lw=0.6, rasterized=True,
            )
            right = rows[rows["censor"] == "right"]
            ax.scatter(
                right["n_hat"], np.full(len(right), hi), s=dot * 5, marker="^",
                color=colour, clip_on=False, rasterized=True,
            )
        ax.set_title(name)
        ax.text(0.04, 0.96, _stats_text(stats.loc[name]), transform=ax.transAxes,
                va="top", ha="left")
    if labels:
        axes[1].set_xlabel(XLABELS["F1"])
        axes[0].set_ylabel(YLABELS["F1"])
    else:
        axes[1].set_xlabel("Predicted n̂ (shots per setting)")
        axes[0].set_ylabel("Measured n*")
    handles = [
        Line2D([], [], marker=SETTING_MARKERS[b], ls="", color=SETTING_COLOURS[b],
               label=b if b != MIXED else "Mixed")
        for b in SETTING_ROWS
    ]
    handles.append(Line2D([], [], marker="^", ls="", color="black", label="right-censored n*"))
    handles.append(
        Line2D([], [], marker="^", ls="", color="black", markerfacecolor="none", label="left-censored n*")
    )
    if legend_below:
        fig.legend(handles=handles, loc="outside lower center", ncols=6, frameon=False,
                   handletextpad=0.2, columnspacing=0.8)
    else:
        axes[2].legend(handles=handles, loc="lower right")
    return fig


@_styled
def fig_error_by_regime(df: pd.DataFrame, title: bool,
                        size: tuple[float, float] = PAGE_SIZES["F2"],
                        font: float = FONT_SIZE) -> Figure:
    """F2: boxplots of n*/n̂ by regime, all 3^n settings pooled, with jittered points."""
    pairs = prediction_pairs(df)
    pairs = pairs[pairs["censor"] == "none"].assign(row=lambda d: _setting_row(d["basis"]))
    stats = prediction_accuracy(df).set_index("regime")
    fig = _new_figure(*size, TITLES["F2"] if title else None, font)
    ax = fig.subplots()
    ax.set_yscale("log")
    ax.axhspan(*BAND, color="0.88", lw=0)
    ax.axhline(1.0, color="black", lw=1)
    dot = 5.0 * font / FONT_SIZE
    ticks, tick_labels = [], []
    for pos, name in enumerate(REGIMES):
        part = pairs[pairs["regime"] == name]
        ticks.append(pos)
        tick_labels.append(f"{name}\nn={len(part)}")
        if part.empty:
            left = int(stats.loc[name, "n_left_censored"])
            ax.text(pos, 1.0, f"no uncensored\npairs\n({left} left-\ncensored)",
                    ha="center", va="center")
            continue
        offsets = _jitter(len(part), 0.5)
        for row_name in (MIXED, *BASES):
            mask = (part["row"] == row_name).to_numpy()
            ax.scatter(pos + offsets[mask], part["ratio"].to_numpy()[mask], s=dot,
                       color=SETTING_COLOURS[row_name], marker=SETTING_MARKERS[row_name],
                       lw=0, alpha=0.5, rasterized=True, zorder=3)
        box = ax.boxplot(
            [part["ratio"].to_numpy()], positions=[pos], widths=0.6, patch_artist=True,
            showfliers=False, medianprops={"color": "black", "lw": 1.5},
        )
        box["boxes"][0].set_facecolor("none")
        box["boxes"][0].set_edgecolor("black")
    ax.set_xticks(ticks, tick_labels)
    ax.set_xlim(-0.6, len(REGIMES) - 0.4)
    ax.yaxis.set_major_locator(FixedLocator([0.125, 0.25, 0.5, 1, 2, 4, 8]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(XLABELS["F2"])
    ax.set_ylabel(YLABELS["F2"])
    handles = [Line2D([], [], marker=SETTING_MARKERS[b], ls="", color=SETTING_COLOURS[b],
                      label=b if b != MIXED else "Mixed") for b in SETTING_ROWS]
    ax.legend(handles=handles, title="Setting", loc="upper right", ncols=2,
              handletextpad=0.2, columnspacing=0.8)
    return fig


@_styled
def fig_budget_sufficiency(df: pd.DataFrame, title: bool,
                           size: tuple[float, float] = PAGE_SIZES["F3"],
                           font: float = FONT_SIZE, note: bool = True) -> Figure:
    """F3: grouped bars of the share of killable mutants killed within each budget.

    One bar each for Z, X and Y and one pink Mixed bar (best mixed setting per mutant).
    """
    _require(df, ["n_qubits"])
    qubits = df.groupby("circuit")["n_qubits"].first().to_dict()
    table = budget_sufficiency(df, qubits)
    budgets = list(dict.fromkeys(table["budget"]))
    fig = _new_figure(*size, TITLES["F3"] if title else None, font)
    ax = fig.subplots()
    width = 0.2
    for j, name in enumerate(SETTING_ROWS):
        part = table[table["basis"] == name].set_index("budget").loc[budgets]
        ax.bar(
            np.arange(len(budgets)) + (j - 1.5) * width, 100 * part["share"].fillna(0),
            width, color=SETTING_COLOURS[name], edgecolor="black", lw=0.4,
            hatch=SETTING_HATCHES[name], label=name if name != MIXED else "Mixed",
        )
    ax.set_xticks(np.arange(len(budgets)), [BUDGET_NAMES.get(b, b) for b in budgets])
    ax.set_ylim(0, 100)
    ax.set_xlabel(XLABELS["F3"])
    ax.set_ylabel(YLABELS["F3"])
    fig.legend(*ax.get_legend_handles_labels(), title="Setting", loc="outside upper center",
               ncols=4, handletextpad=0.4, columnspacing=1.0, frameon=False)
    if note:
        ax.text(
            0.0, -0.22, "The budget $2^{n+1}$ uses the qubit count of each circuit.",
            transform=ax.transAxes, va="top", ha="left",
        )
    return fig


@_styled
def fig_mutant_classes(df: pd.DataFrame, title: bool,
                       size: tuple[float, float] = PAGE_SIZES["F4"],
                       font: float = FONT_SIZE,
                       names: Callable[[str], str] | None = None) -> Figure:
    """F4: stacked horizontal bars of the mutant count per circuit and class."""
    counts = mutant_count_table(df)
    fig = _new_figure(*size, TITLES["F4"] if title else None, font)
    ax = fig.subplots()
    left = np.zeros(len(counts))
    rows = [names(c) for c in counts.index] if names else list(counts.index)
    for label in LABELS:
        ax.barh(
            rows, counts[label], left=left, color=CLASS_COLOURS[label],
            edgecolor="black", lw=0.4, hatch=CLASS_HATCHES[label],
            label=CLASS_NAMES[label],
        )
        left += counts[label].to_numpy()
    for y, total in enumerate(left):
        ax.text(total, y, f" {int(total)}", va="center", ha="left")
    ax.invert_yaxis()
    # Room for the totals. margins() does not work here: a stacked bar of zero
    # width pins the axis to its left edge.
    ax.set_xlim(0, 1.15 * left.max() if len(left) and left.max() > 0 else 1)
    ax.set_xlabel(XLABELS["F4"])
    ax.set_ylabel(YLABELS["F4"])
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncols=2, frameon=False)
    return fig


@_styled
def fig_kill_curve(df: pd.DataFrame, kill_rates: pd.DataFrame, title: bool,
                   size: tuple[float, float] = PAGE_SIZES["F5"],
                   font: float = FONT_SIZE, mutant_id: str = MUTANT_A,
                   labels: bool = True) -> Figure:
    """F5: kill rate against shots for one mutant, Bell mutant A by default.

    One curve per same-letter setting with a sampler result, plus the best mixed
    setting (smallest n̂ of the mixed settings) in pink.
    """
    _require(df, ["mutant_id", "basis", "n_hat", "n_star"])
    _require(kill_rates, ["mutant_id", "basis", "n", "kill_rate"])
    curves = kill_rates[kill_rates["mutant_id"] == mutant_id]
    cells = prediction_pairs(df[df["mutant_id"] == mutant_id]).set_index("basis")
    if curves.empty:
        raise ValueError(f"no kill rates for {mutant_id}")
    n_qubits = int(df.loc[df["mutant_id"] == mutant_id, "n_qubits"].iloc[0]) \
        if "n_qubits" in df.columns else None
    mixed = best_mixed_setting(df, mutant_id)
    shown = [(b, b, BASIS_COLOURS[b]) for b in BASES]
    if mixed is not None:
        name = full_setting(mixed, n_qubits) if n_qubits else mixed
        shown.append((mixed, f"{name} (best mixed)", MIXED_COLOUR))
    fig = _new_figure(*size, TITLES["F5"] if title else None, font)
    ax = fig.subplots()
    ax.set_xscale("log")
    ax.axhline(0.95, color="black", lw=1)
    lw = 1.5 * font / FONT_SIZE
    for key, label, colour in shown:
        curve = curves[curves["basis"] == key].sort_values("n")
        if curve.empty:
            continue
        ls, marker = SETTING_LINES[MIXED if is_mixed(key) else key]
        ax.plot(curve["n"], curve["kill_rate"], color=colour, ls=ls, lw=lw, marker=marker,
                ms=3 * font / FONT_SIZE, markevery=3, label=label)
        if key in cells.index:
            cell = cells.loc[key]
            ax.axvline(cell["n_hat"], color=colour, ls="--", lw=lw * 0.6)
            if np.isfinite(cell["n_star"]):
                rate = np.interp(cell["n_star"], curve["n"], curve["kill_rate"])
                ax.plot(cell["n_star"], rate, "o", color=colour, mec="black", mew=0.5)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel(XLABELS["F5"] if labels else "Shots per setting, n")
    ax.set_ylabel(YLABELS["F5"] if labels else "Kill rate")
    ax.legend(title="Setting", loc="center right")
    return fig


def grid_choice(df: pd.DataFrame) -> tuple[str, str | None]:
    """Pick the circuit and class that F6 shows.

    The circuit is cluster4 if the run has it, else the one with the most
    mixed-basis-only mutants. The class is mixed-basis-only if the circuit has such
    mutants, else None for all mutants that change the state.
    """
    counts = mutant_count_table(df)["mixed_basis_only"]
    if GRID_CIRCUIT in counts.index:
        circuit = GRID_CIRCUIT
    else:
        circuit = str(counts.sort_index().idxmax())
    return circuit, "mixed_basis_only" if counts[circuit] > 0 else None


@_styled
def fig_setting_grid(df: pd.DataFrame, title: bool,
                     size: tuple[float, float] = PAGE_SIZES["F6"],
                     font: float = FONT_SIZE, circuit: str | None = None,
                     label: str | None = "mixed_basis_only") -> Figure:
    """F6: share of a circuit's mutants that each of its 3^n settings can kill.

    Rows are the letters on the first half of the wires, columns those on the rest.
    The three best settings carry a frame and their rank.
    """
    if circuit is None:
        circuit, label = grid_choice(df)
    counts = setting_catch_counts(df, circuit, label)
    part = df[df["circuit"] == circuit]
    live = part[part["label"] == label] if label else part[part["label"] != "equivalent"]
    total = live["mutant_id"].nunique()
    n_qubits = len(counts.index[0])
    first = n_qubits // 2 if n_qubits > 1 else 1
    rows = ["".join(s) for s in _letters(first)]
    cols = ["".join(s) for s in _letters(n_qubits - first)] or [""]
    share = np.array([[counts.get(r + c, 0) for c in cols] for r in rows], dtype=float)
    share = share / total if total else share
    fig = _new_figure(*size, TITLES["F6"] if title else None, font)
    ax = fig.subplots()
    image = ax.imshow(share, cmap=GRID_CMAP, vmin=0, vmax=1)
    ranked = counts.sort_index(kind="stable").sort_values(ascending=False, kind="stable")
    for rank, (setting, value) in enumerate(ranked.head(3).items(), 1):
        if value == 0:
            break
        i, j = rows.index(setting[:first]), cols.index(setting[first:])
        ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec="black",
                               lw=2.0 if rank == 1 else 1.2, ls="-" if rank == 1 else "--"))
        dark = share[i, j] > 0.5
        ax.text(j, i, f"#{rank}", ha="center", va="center", fontweight="bold",
                fontsize=font * 0.85, color="white" if dark else "black")
    small = font * 0.85
    ax.set_xticks(range(len(cols)), cols, fontsize=small, rotation=90 if len(cols) > 9 else 0)
    ax.set_yticks(range(len(rows)), rows, fontsize=small)
    last = f"wires {first} to {n_qubits - 1}" if n_qubits - first > 2 else \
        ", ".join(str(w) for w in range(first, n_qubits))
    head = f"wires 0 to {first - 1}" if first > 2 else ", ".join(str(w) for w in range(first))
    ax.set_xlabel(f"{XLABELS['F6']}{'s' if n_qubits - first > 1 else ''} {last}")
    ax.set_ylabel(f"{YLABELS['F6']}{'s' if first > 1 else ''} {head}")
    kind = "mixed-basis-only" if label == "mixed_basis_only" else (label or "non-equivalent")
    bar = fig.colorbar(image, ax=ax, orientation="horizontal", fraction=0.05, pad=0.02)
    bar.set_label(f"Share of the {total} {kind} mutants of\n"
                  f"{circuit.replace('_', '-')} that the setting can kill")
    bar.ax.tick_params(labelsize=small)
    return fig


def _letters(count: int) -> list[tuple[str, ...]]:
    """All letter strings of a length, from A to Z."""
    return list(product("XYZ", repeat=count))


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


def all_figures(results: pd.DataFrame, kill_rates: pd.DataFrame,
                title: bool) -> dict[str, Figure]:
    """Draw F1 to F6 at page size."""
    return {
        "F1": fig_predicted_vs_measured(results, title),
        "F2": fig_error_by_regime(results, title),
        "F3": fig_budget_sufficiency(results, title),
        "F4": fig_mutant_classes(results, title),
        "F5": fig_kill_curve(results, kill_rates, title),
        "F6": fig_setting_grid(results, title),
    }


def save(fig: Figure, folder: Path, stem: str) -> None:
    """Save one figure as PDF and PNG with embedded TrueType fonts."""
    with matplotlib.rc_context({"pdf.fonttype": 42}):
        for ext in ("pdf", "png"):
            fig.savefig(folder / f"{stem}.{ext}", dpi=DPI)


def save_all(
    run_id: str, *, runs_dir: Path
) -> None:
    """Write F1 to F6, with and without titles, as PDF and PNG, plus the F4 tables.

    Everything goes to <runs_dir>/<run_id>/figures/. We refuse if that folder exists.
    """
    run_dir = runs_dir / run_id
    out = run_dir / "figures"
    if out.exists():
        raise FileExistsError(out)
    results = pd.read_csv(run_dir / "results.csv")
    kill_rates = pd.read_csv(store.kill_rates_path(run_dir))
    for sub in ("titled", "untitled", "tables"):
        (out / sub).mkdir(parents=True)
    for with_title, sub in ((True, "titled"), (False, "untitled")):
        for key, fig in all_figures(results, kill_rates, with_title).items():
            save(fig, out / sub, FIGURE_NAMES[key])
    counts = mutant_count_table(results)
    counts.to_csv(out / "tables" / f"{FIGURE_NAMES['F4']}.csv")
    (out / "tables" / f"{FIGURE_NAMES['F4']}.tex").write_text(_latex_table(counts))

