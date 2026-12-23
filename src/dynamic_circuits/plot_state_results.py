"""Vector figures from frozen compiler output. No quantum toolchain is required."""

import ast
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "results" / "dynamic_circuits" / "bus"
FIG = ROOT / "article" / "figures"
BLUE, RED, TEAL, INK = "#235889", "#B24E2D", "#08776F", "#243544"
mpl.rcParams.update(
    {
        "font.family": "Arial",
        "font.size": 8.2,
        "axes.titlesize": 8.5,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.6,
        "axes.labelcolor": INK,
        "axes.edgecolor": INK,
        "text.color": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.labelsize": 7.6,
        "ytick.labelsize": 7.6,
        "lines.linewidth": 1.35,
        "legend.fontsize": 7.6,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "axes.axisbelow": True,
    }
)


def save(fig, name):
    fig.savefig(FIG / (name + ".pdf"), bbox_inches="tight", pad_inches=0.025)
    plt.close(fig)


def profile(data):
    example = data.query("arm=='both' and device=='Aachen' and family=='graph4' and number==812").iloc[0]
    lower, gates = map(ast.literal_eval, (example.ranks, example.uses))
    fig, ax = plt.subplots(figsize=(3.47, 1.66), layout="constrained")
    x = np.arange(1, 15)
    ax.bar(x, gates, color=RED, width=0.72, label="Extra gate")
    ax.bar(x, lower, color=BLUE, width=0.72, label="Cut rank")
    ax.set(xticks=x, xlabel="Physical link", ylabel="Controlled-X gates", ylim=(0, 6.6), yticks=range(6))
    ax.tick_params(length=2)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[::-1], labels[::-1], ncol=2, loc="upper center", handlelength=1, columnspacing=1.6)
    save(fig, "cut_profile")


def exact():
    cost = pd.read_csv(DATA / "state_intervals_full" / "costs.csv").query("width==6")
    fig, ax = plt.subplots(figsize=(3.47, 1.78), layout="constrained")
    x = np.arange(5)
    for i, (values, name, color) in enumerate(
        [
            (cost.optimum - cost.strengthened, "Optimum minus interval bound", TEAL),
            (cost.cost - cost.optimum, "Circuit minus optimum", BLUE),
        ]
    ):
        heights = values.value_counts().reindex(x, fill_value=0) / len(cost) * 100
        bars = ax.bar(x + (i - 0.5) * 0.37, heights, width=0.36, color=color, label=name)
        for rect, h in zip(bars, heights, strict=True):
            if h > 0:
                ax.text(
                    rect.get_x() + rect.get_width() / 2,
                    h + 1.5,
                    f"{h:.1f}" if h >= 0.1 else "<0.1",
                    ha="center",
                    va="bottom",
                    fontsize=6.9,
                    color=color,
                )
    ax.set(
        xticks=x,
        yticks=range(0, 81, 20),
        ylabel="Graphs (%)",
        xlabel="Difference in gate count",
        ylim=(0, 102),
    )
    ax.legend(loc="upper right", handlelength=1)
    ax.grid(axis="y", color="#DFE5E8", lw=0.45)
    save(fig, "exact")


def main_results():
    data = pd.read_csv(DATA / "state_study_full" / "paired.csv")
    fig, (ax, bx) = plt.subplots(
        1, 2, figsize=(7.10, 2.52), layout="constrained", gridspec_kw={"width_ratios": [1.06, 1]}
    )
    ax.plot([0, 100], [0, 100], lw=0.8, color="#7E8C94", ls="--")
    sparse = data.family.isin(["graph2", "tree", "grid"])
    for sample, label, marker, color in [
        (data[~sparse], "Other graphs", "o", BLUE),
        (data[sparse], "Cycles, trees and grids", "^", RED),
    ]:
        ax.scatter(
            100 * sample.base_thermal,
            100 * sample.direct_thermal,
            s=14,
            marker=marker,
            color=color,
            alpha=0.82,
            linewidths=0.25,
            edgecolors="white",
            label=label,
        )
    ax.set(xlim=(0, 100), ylim=(0, 100), xlabel="Reference fidelity (%)", ylabel="Elimination fidelity (%)")
    ax.set_title("(a) Direct synthesis", loc="left", weight="bold")
    ax.legend(loc="lower right", handletextpad=0.1)
    ax.grid(color="#DCE3E9", lw=0.4)
    summary = pd.read_csv(DATA / "state_study_full" / "summary.csv")
    labels = ["Regular", "Mixed", "Other devices", "Dense"]
    for i, (tag, label, color, marker) in enumerate(
        [("sweep", "Elimination", BLUE, "o"), ("deployed", "Selection", TEAL, "s")]
    ):
        s = summary[summary.method == tag].set_index("panel").loc[["full", "transfer", "external", "confirm"]]
        bx.errorbar(
            s.equal,
            np.arange(4) + (0.5 - i) * 0.29,
            xerr=[s.equal - s.low, s.high - s.equal],
            marker=marker,
            ms=4,
            color=color,
            ls="none",
            lw=1.15,
            capsize=2.2,
            label=label,
        )
    bx.set(
        yticks=np.arange(4),
        yticklabels=labels,
        ylim=(-0.53, 4.12),
        xlim=(0, 36),
        xlabel="Gain in fidelity (percentage points)",
    )
    bx.legend(loc="upper left", ncol=2, handlelength=1, columnspacing=1.1)
    bx.set_title("(b) Equal weight per topology", loc="left", weight="bold")
    bx.grid(axis="x", color="#DCE3E9", lw=0.45)
    save(fig, "comparison")


def drift():
    data = pd.read_csv(DATA / "state_drift_full" / "programs.csv")
    keys = ["device", "family", "number"]
    rows = data[data.arm == "left"].merge(data[data.arm == "both"], on=keys, validate="one_to_one")
    fig, ax = plt.subplots(figsize=(3.47, 2.1), layout="constrained")
    diff = rows.cx_y - rows.cx_x
    for mask, title, color, marker in [
        (diff != 0, "Different counts", BLUE, "o"),
        (diff == 0, "Equal counts", RED, "D"),
    ]:
        ax.scatter(
            100 * (1 - rows.ns_y[mask] / rows.ns_x[mask]),
            100 * (rows.thermal_y[mask] - rows.thermal_x[mask]),
            s=14,
            color=color,
            alpha=0.84,
            marker=marker,
            label=title,
            linewidths=0.25,
            edgecolors="white",
        )
    ax.axhline(0, ls="--", lw=0.75, color=INK)
    ax.set(xlabel="Duration reduction (%)", ylabel="Fidelity gain (points)")
    ax.legend(
        ncol=2,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        columnspacing=1.2,
        handletextpad=0.12,
        borderaxespad=0.03,
    )
    ax.grid(color="#DCE3E9", lw=0.45)
    save(fig, "drift")


def scaling():
    data = pd.read_csv(DATA / "state_scale_refined_full" / "paired.csv").query('rule == "product"')
    fig, axes = plt.subplots(1, 2, figsize=(7.10, 2.12), layout="constrained")
    for ax, metric, title in zip(
        axes, ["cx", "ns"], ["(a) Entangling gates", "(b) Scheduled duration"], strict=True
    ):
        for fam, color, marker, label in [
            ("grid", RED, "D", "Grid"),
            ("cubic", TEAL, "s", "Degree 3"),
            ("quartic", BLUE, "o", "Degree 4"),
        ]:
            rows = data[data.family == fam]
            reduction = 100 * (1 - rows[metric] / rows["reference_" + metric])
            group = reduction.groupby(rows.width)
            avg = group.mean()
            ax.errorbar(
                avg.index,
                avg,
                yerr=[avg - group.min(), group.max() - avg],
                marker=marker,
                color=color,
                label=label,
                ms=3.7,
                lw=1.2,
                elinewidth=0.7,
                capsize=1.6,
            )
        ax.set(xticks=sorted(data.width.unique()), xlabel="Qubits", ylabel="Reduction (%)")
        ax.set_title(title, loc="left", weight="bold")
        ax.grid(axis="y", color="#DCE3E9", lw=0.45)
    axes[0].legend(loc="upper left", ncol=3, handlelength=1, handletextpad=0.4, columnspacing=1)
    axes[0].set_ylim(12, 82)
    axes[1].axhline(0, lw=0.6, ls="--", color=INK)
    save(fig, "scaling")


def bell_results():
    pairs = pd.read_csv(DATA / "state_pairs_full" / "scores.csv")
    graph = pd.read_csv(DATA / "state_drift_full" / "programs.csv")
    keys = ["device", "number", "arm"]
    endpoints = pairs.groupby(keys).bell.mean().unstack()
    state = graph.set_index(keys).thermal.unstack()
    if not endpoints.index.equals(state.index):
        raise ValueError("unmatched Bell programs")
    x = 100 * (state.both - state.left)
    y = 100 * (endpoints.both - endpoints.left)
    fig, axis = plt.subplots(figsize=(3.47, 2.26), layout="constrained")
    axis.axhline(0, color=INK, lw=0.7, ls="--")
    axis.axvline(0, color=INK, lw=0.7, ls="--")
    for device, color, marker in zip(
        sorted(state.index.get_level_values("device").unique()),
        [BLUE, RED, TEAL, "#71588D", "#996C15"],
        ["o", "s", "^", "D", "v"],
        strict=True,
    ):
        axis.scatter(
            x.loc[device],
            y.loc[device],
            s=15,
            color=color,
            marker=marker,
            edgecolor="white",
            linewidth=0.3,
            alpha=0.86,
            label=device,
        )
    axis.set(
        xlabel="Graph-state fidelity gain (points)",
        ylabel="Bell fidelity gain (points)",
        xlim=(-1, 25),
        ylim=(-3.5, 9.5),
        xticks=range(0, 26, 5),
        yticks=range(-2, 9, 2),
    )
    axis.grid(color="#DFE5E8", lw=0.4)
    axis.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=3,
        borderaxespad=0.03,
        handletextpad=0.1,
        columnspacing=0.75,
    )
    save(fig, "bell")


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True, parents=True)
    profile(pd.read_csv(DATA / "state_full" / "programs.csv"))
    exact()
    main_results()
    drift()
    bell_results()
    scaling()
