"""Paired elliptic and recommended-time MsFEM comparisons."""

import math

import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd

from ..experiment_config import recommended_time
from .common import KINDS, MODE_STYLES, _groups
from .files import facet_id, save_figure
from .notation import AXIS_LABELS, KIND_LABELS, Y_LABELS, power_two_label


NORMS = ("l2", "h1_semi", "h1")
KINDS_TO_PLOT = ("elliptic", "modified")


def _metric_panels(frame, directory, tag, prefix):
    metrics = tuple(f"{prefix}_{norm}_error" for norm in NORMS) + (f"{prefix}_jump_l2",)
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True)
    title = "MsFEM solution" if prefix == "msfem" else "Local corrector"
    fig.suptitle(f"{title} diagnostics; fitted $T_{{\\rm rec}}$ for modified")
    for ax, metric in zip(axes.flat, metrics):
        for kind in KINDS_TO_PLOT:
            rows = frame.loc[frame.corrector_kind.eq(kind)].sort_values("delta")
            values = pd.to_numeric(rows[metric], errors="coerce")
            if values.notna().any():
                ax.plot(rows.delta, values, color=KINDS[kind][0](0.8),
                        marker=KINDS[kind][1], linewidth=1.6,
                        label=KIND_LABELS[kind], **MODE_STYLES[kind])
        if prefix == "msfem" and metric.endswith("_error"):
            for baseline, style in (("coarse_fem", "0.35"), ("fine_fem", "0.65")):
                column = metric.replace("msfem", baseline, 1)
                if column in frame:
                    values = pd.to_numeric(frame[column], errors="coerce").dropna()
                    if not values.empty:
                        ax.axhline(values.iloc[0], color=style, linestyle=":",
                                   label=baseline.replace("_", " "))
        ax.set(xlabel=AXIS_LABELS["delta"], ylabel=Y_LABELS[metric])
        if metric.endswith("_error"):
            ax.set_yscale("log")
        else:
            ax.set_ylim(bottom=0)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.tight_layout()
    save_figure(fig, directory / f"sampled_{prefix}_errors_{tag}.png")


def _ratio_panels(frame, directory, tag, prefix):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharex=True)
    title = "MsFEM solution" if prefix == "msfem" else "Local corrector"
    fig.suptitle(f"{title}: fitted-time / elliptic error")
    plotted = False
    for ax, norm in zip(axes, NORMS):
        metric = f"{prefix}_{norm}_error"
        pivot = frame.pivot_table(index="delta", columns="corrector_kind",
                                  values=metric, aggfunc="first")
        if all(kind in pivot for kind in KINDS_TO_PLOT):
            baseline = pd.to_numeric(pivot["elliptic"], errors="coerce")
            selected = pd.to_numeric(pivot["modified"], errors="coerce")
            ratio = selected.div(baseline.where(baseline > 0))
            if ratio.notna().any():
                ax.plot(ratio.index, ratio, color=KINDS["modified"][0](0.8), marker="^")
                plotted = True
        ax.axhline(1, color="0.35", linestyle="--", linewidth=1)
        ax.set(xlabel=AXIS_LABELS["delta"], ylabel=f"modified / elliptic ({norm})")
        ax.grid(alpha=0.25)
    fig.tight_layout()
    if plotted:
        save_figure(fig, directory / f"sampled_{prefix}_ratios_{tag}.png")
        return 1
    plt.close(fig)
    return 0


def _time_selection(frame, directory, tag):
    modified = frame.loc[frame.corrector_kind.eq("modified")].sort_values("delta")
    if modified.empty:
        return 0
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(modified.delta, modified.final_time, "o-", color="tab:purple",
            label=r"Used $T_{\rm rec}$")
    H, epsilon = float(modified.H.iloc[0]), float(modified.epsilon.iloc[0])
    x = np.linspace(modified.delta.min(), modified.delta.max(), 200)
    ax.plot(x, [recommended_time(epsilon, H, delta) for delta in x],
            color="0.3", linestyle="--", label=r"$3\varepsilon^2+6.70\varepsilon\delta H$")
    if math.isclose(H / epsilon, 2, rel_tol=1e-9):
        aligned = [delta for delta in modified.delta if delta > 0
                   and math.isclose(delta * 4, round(delta * 4), abs_tol=1e-9)]
        if aligned:
            times = [recommended_time(epsilon, H, delta) for delta in aligned]
            ax.scatter(aligned, times, facecolors="none", edgecolors="black", s=85,
                       label="Period-aligned ratios in local study", zorder=5)
    ax.set(xlabel=AXIS_LABELS["delta"], ylabel=AXIS_LABELS["final_time"])
    ax.grid(alpha=0.25)
    ax.legend(fontsize=9)
    fig.tight_layout()
    save_figure(fig, directory / f"sampled_time_selection_{tag}.png")
    return 1


def _H_comparisons(frame, directory, tag):
    """Only draw cross-H diagnostics when the selected results contain several H."""
    if frame.H.nunique() < 2:
        return 0
    count = 0
    for delta, rows in frame.groupby("delta"):
        fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharex=True)
        for ax, norm in zip(axes, NORMS):
            metric = f"msfem_{norm}_error"
            for kind in KINDS_TO_PLOT:
                selected = rows.loc[rows.corrector_kind.eq(kind)].sort_values("H")
                if not selected.empty:
                    ax.plot(selected.H, selected[metric], marker=KINDS[kind][1],
                            color=KINDS[kind][0](0.8), label=KIND_LABELS[kind],
                            **MODE_STYLES[kind])
            ax.set(xlabel=AXIS_LABELS["H"], ylabel=Y_LABELS[metric])
            ax.set_xscale("log", base=2)
            ax.set_yscale("log")
            ax.set_xticks(sorted(rows.H.unique()),
                          [power_two_label(H) for H in sorted(rows.H.unique())])
            ax.grid(alpha=0.25)
        axes[0].legend(fontsize=8)
        fig.suptitle(f"Fitted-time MsFEM error; $\\delta={delta:g}$")
        fig.tight_layout()
        save_figure(fig, directory / f"sampled_H_{tag}_delta{delta:g}.png")
        count += 1
    for norm in NORMS:
        metric = f"msfem_{norm}_error"
        pivot = frame.pivot_table(index=["H", "delta"], columns="corrector_kind",
                                  values=metric, aggfunc="first")
        if not all(kind in pivot for kind in KINDS_TO_PLOT):
            continue
        ratio = pivot["modified"].div(pivot["elliptic"].where(pivot["elliptic"] > 0))
        grid = ratio.unstack("delta")
        if grid.shape[0] < 2 or grid.shape[1] < 2 or not grid.notna().any().any():
            continue
        fig, ax = plt.subplots(figsize=(9, 5))
        values = grid.to_numpy(dtype=float)
        colors = ax.imshow(np.ma.masked_invalid(values), aspect="auto",
                           origin="lower", cmap="RdBu_r",
                           norm=TwoSlopeNorm(vmin=0, vcenter=1,
                                             vmax=max(2, float(np.nanmax(values)))))
        ax.set_xticks(range(len(grid.columns)), [f"{delta:g}" for delta in grid.columns], rotation=90)
        ax.set_yticks(range(len(grid.index)), [power_two_label(H) for H in grid.index])
        ax.set(xlabel=AXIS_LABELS["delta"], ylabel=AXIS_LABELS["H"],
               title=f"Fitted-time / elliptic {norm} error")
        fig.colorbar(colors, ax=ax, label="error ratio (1 = equal)")
        fig.tight_layout()
        save_figure(fig, directory / f"sampled_H_delta_ratio_{norm}_{tag}.png")
        count += 1
    return count


def make_sampled_plots(table, figures):
    """Plot fitted-time runs with their matching elliptic baselines."""
    selected = table.loc[table.time_selection.eq("sampled-best")]
    if selected.empty:
        return 0
    keys = ("problem", "epsilon", "N_H", "N_h", "assembly_type")
    pairing_keys = ["problem", "epsilon", "N_H", "N_h", "assembly_type", "delta"]
    baselines = table.loc[table.corrector_kind.eq("elliptic")]
    baselines = baselines.merge(selected[pairing_keys].drop_duplicates(), on=pairing_keys)
    paired = pd.concat((selected, baselines), ignore_index=True)
    output = figures / "sampled-best"
    output.mkdir(parents=True, exist_ok=True)
    count = 0
    for values, rows in _groups(paired, keys):
        if not rows.time_selection.eq("sampled-best").any():
            continue
        tag = facet_id(values)
        if rows.delta.nunique() > 1:
            for prefix in ("msfem", "corrector"):
                _metric_panels(rows, output, tag, prefix)
                count += 1 + _ratio_panels(rows, output, tag, prefix)
        count += _time_selection(rows, output, tag)
    H_keys = ("problem", "epsilon", "N_h", "assembly_type")
    for values, rows in _groups(paired, H_keys):
        count += _H_comparisons(rows, output, facet_id(values))
    return count
