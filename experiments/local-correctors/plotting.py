"""Fixed-H time/buffer heatmaps, best-time comparisons, and time curves."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patheffects
from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from .experiment_config import delta_values, expand_runs, load_snapshot, time_values
from .experiment_data import completed_run_ids


NORMS = ("l2", "h1_semi", "h1")
LABELS = {
    "l2": r"$E^\alpha_{\chi,\|\cdot\|_{L^2}}$",
    "h1_semi": r"$E^\alpha_{\chi,|\cdot|_{H^1}}$",
    "h1": r"$E^\alpha_{\chi,\|\cdot\|_{H^1}}$",
}
STYLES = {
    "elliptic": dict(color="tab:blue", linestyle="--", label=r"$\alpha=\mathrm{ell}$"),
    "modified": dict(color="tab:green", linestyle="-.", label=r"$\alpha=\mathrm{mod}$"),
}


def _id(value):
    return f"{float(value):g}".replace(".", "p").replace("-", "m")


def _tag(row):
    return f"e{_id(1 / row.epsilon)}_h{int(row.N_h)}_H{int(row.N_H)}"


def _save(fig, path):
    try:
        fig.savefig(path, dpi=180, bbox_inches="tight", pad_inches=0.2)
    finally:
        plt.close(fig)


def _edges(values, log=False):
    values = np.asarray(values, dtype=float)
    if log:
        if len(values) == 1:
            return values[0] * np.array([1 / 1.1, 1.1])
        logs = np.log(values)
        mids = (logs[:-1] + logs[1:]) / 2
        return np.exp(np.r_[2 * logs[0] - mids[0], mids, 2 * logs[-1] - mids[-1]])
    if len(values) == 1:
        half = max(abs(values[0]) * 0.1, 1e-6)
        return np.array([max(0, values[0] - half), values[0] + half])
    mids = (values[:-1] + values[1:]) / 2
    return np.r_[max(0, values[0] - (mids[0] - values[0])), mids,
                 values[-1] + (values[-1] - mids[-1])]


def select_best_times(table, times):
    """Choose each metric's grid minimum; ties choose the smallest physical T."""
    records = []
    modified = table.loc[table.corrector_kind.eq("modified")].sort_values("T")
    for _, group in modified.groupby(["epsilon", "N_h", "N_H", "delta"], sort=True):
        for norm in NORMS:
            best = group.loc[group[f"total_{norm}"].idxmin()]
            records.append(dict(
                epsilon=best.epsilon, N_h=int(best.N_h), N_H=int(best.N_H),
                H=best.H, h=best.h, delta=best.delta, metric=norm,
                best_T=best["T"], minimum_error=best[f"total_{norm}"],
                run_id=best.run_id, tested_time_count=len(group),
                time_grid_complete=len(group) == len(times),
                at_time_grid_boundary=(best["T"] == min(times)
                                       or best["T"] == max(times)),
            ))
    return pd.DataFrame(records, columns=[
        "epsilon", "N_h", "N_H", "H", "h", "delta", "metric", "best_T",
        "minimum_error", "run_id", "tested_time_count", "time_grid_complete",
        "at_time_grid_boundary",
    ])


def _heatmap_annotations(ax, values, log_ratio, times, deltas):
    """Equality to the same-delta elliptic solve and each row's tested minimum."""
    finite = log_ratio.compressed()
    if (len(times) > 1 and len(deltas) > 1 and finite.size
            and finite.min() <= 0 <= finite.max() and finite.min() < finite.max()):
        boundary = ax.contour(times, deltas, log_ratio, levels=[0], colors="white",
                              linewidths=1.5, corner_mask=False)
        boundary.set_gid("elliptic_equality")
        boundary.set_path_effects([patheffects.Stroke(linewidth=3, foreground="black"),
                                   patheffects.Normal()])
    present = np.isfinite(values).any(axis=1)
    best_index = np.argmin(np.where(np.isfinite(values), values, np.inf), axis=1)
    best_times = np.where(present, np.asarray(times)[best_index], np.nan)
    optimum, = ax.plot(best_times, deltas, "k:o", linewidth=1.2, markersize=3.5,
                       markerfacecolor="white", markeredgecolor="black")
    optimum.set_gid("best_T")
    optimum.set_path_effects([patheffects.Stroke(linewidth=2.7, foreground="white"),
                              patheffects.Normal()])
    ax.legend(handles=[Line2D([], [], color="black", linewidth=2,
                              label=r"$E^{\mathrm{mod}}_\chi=E^{\mathrm{ell}}_\chi$"),
                       Line2D([], [], color="black", linestyle=":", marker="o",
                              markerfacecolor="white", markersize=4,
                              label=r"Best tested $T$")],
              loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2,
              frameon=False, fontsize=9)


def _heatmaps(group, times, deltas, directory, tag, log_time=False):
    modified = group.loc[group.corrector_kind.eq("modified")]
    if modified.empty:
        return 0
    count = 0
    for norm in NORMS:
        pivot = modified.pivot(index="delta", columns="T", values=f"total_{norm}")
        values = pivot.reindex(index=deltas, columns=times).to_numpy(dtype=float)
        # Missing/failed runs remain masked, including holes inside a partial grid.
        logs = np.ma.masked_invalid(np.log10(np.maximum(values, 1e-30)))
        finite = logs.compressed()
        if finite.size == 0:
            continue
        elliptic = group.loc[group.corrector_kind.eq("elliptic")]
        baseline = elliptic.set_index("delta")[f"total_{norm}"].reindex(deltas).to_numpy()
        valid_baseline = np.isfinite(baseline) & (baseline > 0)
        log_baseline = np.full(len(deltas), np.nan)
        log_baseline[valid_baseline] = np.log10(baseline[valid_baseline])
        log_ratio = np.ma.masked_invalid(logs - log_baseline[:, None])
        for suffix, cmap_name in (("heatmap", "viridis"), ("grayscale", "Greys"),
                                  ("relative_grayscale", "Greys")):
            relative = suffix == "relative_grayscale"
            colors = log_ratio if relative else logs
            if colors.count() == 0:
                continue
            if relative:
                contrast = max(float(np.percentile(np.abs(colors.compressed()), 90)), 0.05)
                scale = TwoSlopeNorm(vmin=-contrast, vcenter=0, vmax=contrast)
            else:
                low, high = (np.percentile(finite, [5, 95]) if suffix == "grayscale"
                             else (finite.min(), finite.max()))
                if np.isclose(low, high):
                    low, high = low - 0.5, high + 0.5
                scale = Normalize(low, high)
            cmap = plt.get_cmap(cmap_name).with_extremes(bad="0.85")
            fig, ax = plt.subplots(figsize=(7.8, 5.8), layout="constrained")
            mesh = ax.pcolormesh(_edges(times, log=log_time), _edges(deltas), colors,
                                 shading="flat", cmap=cmap, norm=scale)
            if log_time:
                ax.set_xscale("log")
            _heatmap_annotations(ax, values, log_ratio, times, deltas)
            ax.set(xlabel=r"$T$", ylabel=r"$\delta$",
                   title=rf"Modified corrector, $H=1/{int(group.iloc[0].N_H)}$")
            label = (r"$\log_{10}(E^{\mathrm{mod}}_\chi/E^{\mathrm{ell}}_\chi)$"
                     if relative else r"$\log_{10}$ " + LABELS[norm])
            fig.colorbar(mesh, ax=ax, label=label,
                         extend="neither" if suffix == "heatmap" else "both")
            _save(fig, directory / f"overview_local_correctors_{norm}_{tag}_{suffix}.png")
            count += 1
    return count


def _best_overviews(group, best, directory, tag):
    count = 0
    for selection in ("each_metric", *NORMS):
        if best.empty:
            continue
        fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), layout="constrained")
        for ax, norm in zip(axes, NORMS):
            elliptic = group.loc[group.corrector_kind.eq("elliptic")].sort_values("delta")
            if not elliptic.empty:
                ax.semilogy(elliptic.delta, elliptic[f"total_{norm}"], **STYLES["elliptic"])
            chosen_metric = norm if selection == "each_metric" else selection
            chosen = best.loc[best.metric.eq(chosen_metric)].sort_values("delta")
            selected = group.set_index("run_id").loc[chosen.run_id]
            ax.semilogy(selected.delta, selected[f"total_{norm}"], **STYLES["modified"])
            ax.set(xlabel=r"$\delta$", ylabel=LABELS[norm])
            ax.grid(True, which="both", alpha=0.25)
            ax.legend()
        label = "each panel's own metric" if selection == "each_metric" else selection
        fig.suptitle(f"H=1/{int(group.iloc[0].N_H)}; best T selected by {label}")
        suffix = "each_metric" if selection == "each_metric" else f"by_{selection}"
        _save(fig, directory / f"overview_local_correctors_best_T_{suffix}_{tag}.png")
        count += 1
    return count


def _time_curves(group, times, deltas, directory, tag, log_time=False):
    if not group.corrector_kind.eq("modified").any():
        return 0
    cmap = LinearSegmentedColormap.from_list(
        "delta_greens", plt.get_cmap("Greens")(np.linspace(0.35, 0.95, 256)))
    low, high = min(deltas), max(deltas)
    scale = Normalize(low, high if high > low else low + 1)
    for norm in NORMS:
        fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
        for delta in deltas:
            rows = group.loc[group.delta.eq(delta)]
            modified = rows.loc[rows.corrector_kind.eq("modified")].sort_values("T")
            color = cmap(scale(delta))
            if not modified.empty:
                ax.semilogy(modified["T"], modified[f"total_{norm}"], color=color)
            elliptic = rows.loc[rows.corrector_kind.eq("elliptic")]
            if not elliptic.empty:
                ax.hlines(elliptic.iloc[0][f"total_{norm}"], min(times), max(times),
                          color=color, linestyle="--")
        ax.set(xlabel=r"$T$", ylabel=LABELS[norm],
               title=rf"$H=1/{int(group.iloc[0].N_H)}$")
        if log_time:
            ax.set_xscale("log")
        ax.grid(True, which="both", alpha=0.25)
        ax.legend(handles=[Line2D([], [], color="0.25", label="modified"),
                           Line2D([], [], color="0.25", linestyle="--", label="elliptic")])
        fig.colorbar(ScalarMappable(norm=scale, cmap=cmap), ax=ax, label=r"$\delta$")
        _save(fig, directory / f"local_correctors_{norm}_{tag}.png")
    return len(NORMS)


def _fixed_delta_time_overviews(group, times, deltas, directory, tag, log_time=False):
    if not times:
        return 0
    titles = (r"$L^2$ error", r"$H^1$ seminorm error", r"$H^1$ error")
    count = 0
    for delta in deltas:
        rows = group.loc[group.delta.eq(delta)]
        if rows.empty:
            continue
        modified = rows.loc[rows.corrector_kind.eq("modified")].set_index("T")
        elliptic = rows.loc[rows.corrector_kind.eq("elliptic")]
        fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), sharex=True,
                                  layout="constrained")
        for ax, norm, title in zip(axes, NORMS, titles):
            if not elliptic.empty:
                ax.axhline(elliptic.iloc[0][f"total_{norm}"], **STYLES["elliptic"])
            if not modified.empty:
                # Preserve holes from missing/failed times instead of joining them.
                values = modified[f"total_{norm}"].reindex(times)
                ax.plot(times, values, **STYLES["modified"])
            ax.set_yscale("log")
            if log_time:
                ax.set_xscale("log")
            ax.set(xlabel=r"$T$", ylabel=LABELS[norm], title=title)
            ax.grid(True, which="both", alpha=0.25)
            ax.legend()
        fig.suptitle(rf"$H=1/{int(group.iloc[0].N_H)},\quad\delta={delta:g}$")
        _save(fig, directory / f"local_correctors_T_{tag}_delta{_id(delta)}.png")
        count += 1
    return count


def make_plots(csv_path: Path):
    csv_path = Path(csv_path)
    config = load_snapshot(csv_path.parent / "config.yaml")
    expected = {row["run_id"]: row for row in expand_runs(config)}
    table = pd.read_csv(csv_path, dtype={"run_id": str})
    valid = completed_run_ids(table) & expected.keys()
    table = table.loc[table.run_id.isin(valid)].copy()
    if table.empty:
        return 0
    # CSV float parsing can shift logarithmic times by an ulp. Recover exact
    # grid coordinates via stable run IDs before pivot/reindex and endpoint tests.
    for column in ("T", "delta"):
        table[column] = [expected[run_id][column] for run_id in table.run_id]
    times = time_values(config)
    log_time = (config.get("final_time") or {}).get("spacing", "linear") == "log"
    deltas = sorted(delta_values(config))
    best = select_best_times(table, times)
    temp = csv_path.parent / "best_T.tmp"
    best.to_csv(temp, index=False)
    temp.replace(csv_path.parent / "best_T.csv")
    figures = csv_path.parent / "figures"
    paths = {"overview": figures / "overview",
             "best": figures / "delta" / "best_T", "T": figures / "T"}
    for directory in paths.values():
        directory.mkdir(parents=True, exist_ok=True)
        for path in directory.glob("*.png"):
            if path.name.startswith(("overview_local_correctors_", "local_correctors_")):
                path.unlink()
    count = 0
    for keys, group in table.groupby(["epsilon", "N_h", "N_H"], sort=True):
        tag = _tag(group.iloc[0])
        selected = best.loc[best.epsilon.eq(keys[0]) & best.N_h.eq(keys[1])
                            & best.N_H.eq(keys[2])]
        count += _heatmaps(group, times, deltas, paths["overview"], tag, log_time=log_time)
        count += _best_overviews(group, selected, paths["best"], tag)
        count += _time_curves(group, times, deltas, paths["T"], tag, log_time=log_time)
        count += _fixed_delta_time_overviews(group, times, deltas, paths["T"], tag,
                                             log_time=log_time)
    return count
