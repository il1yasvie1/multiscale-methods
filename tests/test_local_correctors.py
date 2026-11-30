"""Configuration, persistence, and plotting checks independent of an MPI runtime."""

from copy import deepcopy
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml


CONFIG = import_module("experiments.local-correctors.experiment_config")
DATA = import_module("experiments.local-correctors.experiment_data")
PLOT = import_module("experiments.local-correctors.plotting")
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def config():
    config = CONFIG.load_config(ROOT / "configs/local-correctors/smoke-test.yaml")
    # Keep regression cases independent of the user's editable sweep.
    config["mesh"] = {"N_H": [16, 32], "N_h": [512]}
    config["delta"] = [0, 0.25, 0.5]
    config["final_time"] = {"start": 0.0005, "stop": 0.008, "num": 4}
    return config


def _write_config(tmp_path, config):
    path = tmp_path / "smoke-test.yaml"
    path.write_text(yaml.safe_dump(config))
    return path


def _results(config):
    records = []
    for row in CONFIG.expand_runs(config):
        if row["T"] is None:
            l2, semi = 3e-4, 0.03
        else:
            # Distinct minima test each-metric vs common-time selection.
            i = CONFIG.time_values(config).index(row["T"])
            l2 = [1e-4, 2e-4, 3e-4, 4e-4][i] / (1 + row["delta"])
            semi = [0.02, 0.01, 0.03, 0.04][i] / (1 + row["delta"])
        records.append({**row, "status": "completed", "measurement_domain": "K_H",
                        "error_message": "", "total_l2": l2, "total_h1_semi": semi,
                        "total_h1": np.hypot(l2, semi)})
    return pd.DataFrame(records)


def test_physical_times_and_aligned_geometry(config):
    runs = CONFIG.expand_runs(config)
    assert len(runs) == 30
    assert sum(row["T"] is None for row in runs) == 6
    assert len({row["run_id"] for row in runs}) == 30
    for row in runs:
        assert row["n"] * row["h"] == pytest.approx(row["R"])
        assert row["core_n"] * row["h"] == pytest.approx(row["H"])
        assert row["buffer_n"] * row["h"] == pytest.approx(row["delta"] * row["H"])
    assert max(row["T"] for row in runs if row["T"] is not None) == 0.008


def test_reject_misalignment_and_template(config, tmp_path):
    config["delta"] = [0.01]
    with pytest.raises(ValueError, match="align"):
        CONFIG.load_config(_write_config(tmp_path, config))
    config["delta"] = [0.25]
    config["final_time"]["start"] = None
    with pytest.raises(ValueError, match="fill in"):
        CONFIG.load_config(_write_config(tmp_path, config))


def test_log_grid_is_physical_and_linear_remains_compatible(config):
    original_ids = [row["run_id"] for row in CONFIG.expand_runs(config)]
    config["final_time"]["spacing"] = "linear"
    assert [row["run_id"] for row in CONFIG.expand_runs(config)] == original_ids
    actual = deepcopy(config)
    actual["final_time"] = dict(spacing="log", base=2, start=-11, stop=-1, num=21)
    times = np.array(CONFIG.time_values(actual))
    assert len(times) == 21
    assert times[0] == 0.00048828125
    assert times[-1] == 0.5
    np.testing.assert_allclose(times, np.logspace(-11, -1, 21, base=2))
    # An equivalent old geometric grid must keep exactly the same run IDs.
    np.testing.assert_array_equal(times, np.geomspace(2**-11, 2**-1, 21))
    np.testing.assert_allclose(times[1:] / times[:-1], np.sqrt(2))
    assert max(row["T"] for row in CONFIG.expand_runs(actual)
               if row["T"] is not None) == 0.5
    for filename in ("smoke-test.yaml", "final-time.yaml"):
        CONFIG.load_config(ROOT / "configs/local-correctors" / filename)
    config["final_time"]["spacing"] = "invalid"
    with pytest.raises(ValueError, match="spacing"):
        CONFIG.time_values(config)
    config["final_time"] = dict(spacing="log", start=-3, stop=2, num=6)
    np.testing.assert_allclose(CONFIG.time_values(config), [0.001, 0.01, 0.1, 1, 10, 100])
    config["final_time"].update(start=0, stop=0, num=1, base=2)
    assert CONFIG.time_values(config) == [1.0]
    config["final_time"]["base"] = 1
    with pytest.raises(ValueError, match="greater than 1"):
        CONFIG.time_values(config)
    config["final_time"].update(base=2, start=float("nan"))
    with pytest.raises(ValueError, match="finite exponents"):
        CONFIG.time_values(config)
    config["final_time"] = dict(start=0, stop=1, num=2)
    with pytest.raises(ValueError, match="positive"):
        CONFIG.time_values(config)


def test_legacy_snapshot_preserves_grid_and_run_ids(config, tmp_path):
    legacy = deepcopy(config)
    legacy["final_time"] = dict(spacing="log", start=2**-11, stop=2**-1, num=21)
    snapshot = tmp_path / "config.yaml"
    snapshot.write_text(yaml.safe_dump(legacy))
    restored = CONFIG.load_snapshot(snapshot)
    config["final_time"] = dict(spacing="log", base=2, start=-11, stop=-1, num=21)
    assert CONFIG.expand_runs(restored) == CONFIG.expand_runs(config)
    np.testing.assert_array_equal(CONFIG.time_values(restored), np.geomspace(2**-11, 2**-1, 21))
    config["final_time"] = dict(spacing="log", start=-3, stop=2, num=6)
    loaded = CONFIG.load_config(_write_config(tmp_path, config))
    assert loaded["final_time"]["base"] == 10
    np.testing.assert_allclose(CONFIG.time_values(loaded), np.logspace(-3, 2, 6))


def test_delta_grid_and_explicit_list_reuse_the_same_runs(config, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = DATA.prepare_experiment(config)
    _results(config).to_csv(path, index=False)
    old_csv = path.read_bytes()
    old_runs = CONFIG.expand_runs(config)
    config["delta"] = dict(spacing="linear", start=0, stop=0.5, num=3)
    config = CONFIG.load_config(_write_config(tmp_path, config))
    assert CONFIG.delta_values(config) == [0, 0.25, 0.5]
    assert CONFIG.expand_runs(config) == old_runs
    DATA.prepare_experiment(config)
    assert path.read_bytes() == old_csv
    assert len(DATA.completed_run_ids(DATA.load_results(path))) == len(old_runs)
    config["delta"] = dict(spacing="log", base=2, start=-4, stop=-1, num=4)
    grid_runs = CONFIG.expand_runs(CONFIG.load_config(_write_config(tmp_path, config)))
    assert CONFIG.delta_values(config) == [0.0625, 0.125, 0.25, 0.5]
    config["delta"] = [0.0625, 0.125, 0.25, 0.5]
    assert CONFIG.expand_runs(config) == grid_runs


@pytest.mark.parametrize("spec, message", [
    (dict(spacing="log", base=2, start=-11, stop=-1, num=21), "align"),
    (dict(spacing="linear", start=-1, stop=0.5, num=3), "nonnegative"),
    (dict(spacing="log", base=1, start=-4, stop=-1, num=4), "greater than 1"),
    (dict(spacing="linear", start=0, stop=0.5, num=0), "Invalid delta grid"),
])
def test_delta_grids_still_validate_geometry_and_values(config, tmp_path, spec, message):
    config["delta"] = spec
    with pytest.raises(ValueError, match=message):
        CONFIG.load_config(_write_config(tmp_path, config))


def test_atomic_resume_and_config_guard(config, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = DATA.prepare_experiment(config)
    table = _results(config)
    assert len(DATA.completed_run_ids(table)) == 30
    row = table.iloc[0].to_dict()
    row["status"] = "failed"
    table = DATA.save_result(path, table, row)
    assert len(table) == 30
    assert len(DATA.completed_run_ids(DATA.load_results(path))) == 29
    assert not path.with_suffix(".tmp").exists()
    table.loc[1, "total_l2"] = np.nan
    assert len(DATA.completed_run_ids(table)) == 28
    changed = deepcopy(config)
    changed["solver_parameters"]["elliptic"]["ksp_view"] = True
    DATA.prepare_experiment(changed)  # Diagnostics may change on resume.
    changed["solver_parameters"]["modified"]["mass_lumped"] = False
    with pytest.raises(ValueError, match="Numerical solver settings changed"):
        DATA.prepare_experiment(changed)


def test_update_grid_preserves_results_and_archives_snapshot(config, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = DATA.prepare_experiment(config)
    table = _results(config)
    table.to_csv(path, index=False)
    old_csv = path.read_bytes()
    snapshot = path.parent / "config.yaml"
    old_snapshot = snapshot.read_text()
    changed = deepcopy(config)
    changed["delta"].append(1.0)
    changed["final_time"] = dict(spacing="log", base=2, start=-11, stop=-1, num=21)
    assert DATA.prepare_experiment(changed) == path
    assert path.read_bytes() == old_csv
    assert yaml.safe_load(snapshot.read_text()) == changed
    history = list((path.parent / "config_history").glob("*.yaml"))
    assert len(history) == 1
    assert history[0].read_text() == old_snapshot
    ids = {row["run_id"] for row in CONFIG.expand_runs(changed)}
    # All six old elliptic solves survive changing the time grid.
    assert len(ids & DATA.completed_run_ids(DATA.load_results(path))) == 6
    DATA.prepare_experiment(changed)
    assert len(list((path.parent / "config_history").glob("*.yaml"))) == 1
    unsafe = deepcopy(changed)
    unsafe["problem"]["epsilon"] = 1 / 64
    with pytest.raises(ValueError, match="Physical experiment settings changed"):
        DATA.prepare_experiment(unsafe)
    assert yaml.safe_load(snapshot.read_text()) == changed
    assert path.read_bytes() == old_csv


def test_best_times_and_partial_flags(config):
    table = _results(config)
    times = CONFIG.time_values(config)
    best = PLOT.select_best_times(table.sample(frac=1, random_state=7), times)
    assert len(best) == 18
    assert best.loc[best.metric.eq("l2"), "best_T"].eq(times[0]).all()
    assert best.loc[best.metric.eq("h1_semi"), "best_T"].eq(times[1]).all()
    assert best.loc[best.metric.eq("h1"), "best_T"].eq(times[1]).all()
    assert best.time_grid_complete.all()
    table = table.drop(table.loc[table.corrector_kind.eq("modified")].index[0])
    best = PLOT.select_best_times(table, times)
    assert (~best.time_grid_complete).sum() == 3


def test_common_time_panels_use_the_selected_solution(config, tmp_path, monkeypatch):
    table = _results(config)
    group = table.loc[table.N_H.eq(16)]
    best = PLOT.select_best_times(group, CONFIG.time_values(config))
    captured = {}

    def capture(fig, path):
        captured[path.name] = [ax.lines[-1].get_ydata().copy() for ax in fig.axes]
        PLOT.plt.close(fig)

    monkeypatch.setattr(PLOT, "_save", capture)
    assert PLOT._best_overviews(group, best, tmp_path, "test") == 4
    own = captured["overview_local_correctors_best_T_each_metric_test.png"]
    common = captured["overview_local_correctors_best_T_by_l2_test.png"]
    np.testing.assert_allclose(own[0], common[0])
    assert (common[1] > own[1]).all()


def test_all_plot_outputs_and_nonuniform_heatmap_coordinates(config, tmp_path, monkeypatch):
    config["final_time"] = dict(spacing="log", base=2, start=-11, stop=-1, num=4)
    config["delta"] = dict(spacing="linear", start=0, stop=0.5, num=3)
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(config))
    table = _results(config)
    # Exercise incomplete grids as well as a nonuniform delta axis.
    missing = table.loc[table.corrector_kind.eq("modified")].index[0]
    table.loc[missing, "status"] = "failed"
    table.to_csv(tmp_path / "runs.csv", index=False)
    save = PLOT._save
    heatmaps = []

    def checked_save(fig, path):
        if path.parent.name in ("overview", "T"):
            assert fig.axes[0].get_xscale() == "log"
        if path.name.startswith("local_correctors_T_"):
            assert len(fig.axes) == 3
            delta = float(path.stem.split("_delta")[1].replace("p", "."))
            nh = int(path.stem.split("_H")[1].split("_")[0])
            rows = table.loc[table.N_H.eq(nh) & table.delta.eq(delta)
                             & table.status.eq("completed")]
            times = CONFIG.time_values(config)
            modified = rows.loc[rows.corrector_kind.eq("modified")].set_index("T")
            elliptic = rows.loc[rows.corrector_kind.eq("elliptic")].iloc[0]
            for ax, norm in zip(fig.axes, PLOT.NORMS):
                assert ax.get_xscale() == ax.get_yscale() == "log"
                reference, curve = ax.lines
                np.testing.assert_allclose(reference.get_ydata(), elliptic[f"total_{norm}"])
                np.testing.assert_allclose(curve.get_xdata(), times)
                np.testing.assert_allclose(curve.get_ydata(),
                    modified[f"total_{norm}"].reindex(times), equal_nan=True)
        if path.parent.name == "overview":
            heatmaps.append(fig.axes[0].collections[0].get_array().count())
        save(fig, path)

    monkeypatch.setattr(PLOT, "_save", checked_save)
    assert PLOT.make_plots(tmp_path / "runs.csv") == 38
    assert sorted(heatmaps) == [11] * 9 + [12] * 9
    assert len(list((tmp_path / "figures").rglob("*.png"))) == 38
    assert len(list((tmp_path / "figures/T").glob("local_correctors_T_*.png"))) == 6
    assert (tmp_path / "figures/overview/overview_local_correctors_h1_semi_e32_h512_H16_grayscale.png").exists()
    assert len(list((tmp_path / "figures/delta/best_T").glob("*.png"))) == 8
    best = pd.read_csv(tmp_path / "best_T.csv")
    assert (~best.time_grid_complete).sum() == 3
    np.testing.assert_allclose(PLOT._edges([0, 0.25, 1]), [0, 0.125, 0.625, 1.375])
    np.testing.assert_allclose(PLOT._edges([1, 4, 16], log=True), [0.5, 2, 8, 32])


def test_relative_heatmaps_use_same_delta_baseline_and_metric_best_T(config, tmp_path, monkeypatch):
    table = _results(config)
    group = table.loc[table.N_H.eq(16)].copy()
    times = CONFIG.time_values(config)
    # Cross elliptic in T, with different optima and baselines at each delta.
    for delta, baseline in zip(config["delta"], [2e-4, 5e-4, 7e-4]):
        group.loc[group.delta.eq(delta) & group.corrector_kind.eq("elliptic"), "total_l2"] = baseline
    expected = PLOT.select_best_times(group, times)
    captured = {}

    def capture(fig, path):
        ax = fig.axes[0]
        norm = next(n for n in ("h1_semi", "h1", "l2") if f"_{n}_test_" in path.name)
        best = expected.loc[expected.metric.eq(norm)].sort_values("delta")
        line = next(line for line in ax.lines if line.get_gid() == "best_T")
        np.testing.assert_allclose(line.get_xdata(), best.best_T)
        np.testing.assert_allclose(line.get_ydata(), best.delta)
        if path.name.endswith("relative_grayscale.png"):
            rows = group.loc[group.corrector_kind.eq("modified")]
            values = rows.pivot(index="delta", columns="T", values=f"total_{norm}")
            elliptic = group.loc[group.corrector_kind.eq("elliptic")].set_index("delta")
            ratio = values.to_numpy() / elliptic[f"total_{norm}"].to_numpy()[:, None]
            np.testing.assert_allclose(ax.collections[0].get_array(), np.log10(ratio))
            assert ax.collections[0].norm.vcenter == 0
            captured[norm] = any(c.get_gid() == "elliptic_equality" for c in ax.collections)
        PLOT.plt.close(fig)

    monkeypatch.setattr(PLOT, "_save", capture)
    assert PLOT._heatmaps(group, times, config["delta"], tmp_path, "test") == 9
    assert captured["l2"]  # The sampled ratio crosses one.


def test_heatmap_missing_rows_and_single_delta_do_not_invent_annotations(tmp_path, monkeypatch):
    values = np.array([[2.0, 0.5, np.nan], [np.nan, np.nan, np.nan]])
    fig, ax = PLOT.plt.subplots()
    PLOT._heatmap_annotations(ax, values, np.ma.masked_invalid(np.log10(values)),
                              [1, 2, 3], [0, 1])
    best = next(line for line in ax.lines if line.get_gid() == "best_T")
    np.testing.assert_allclose(best.get_xdata(), [2, np.nan], equal_nan=True)
    PLOT.plt.close(fig)
    fig, ax = PLOT.plt.subplots()
    PLOT._heatmap_annotations(ax, values[:1], np.ma.masked_invalid(np.log10(values[:1])),
                              [1, 2, 3], [0])
    assert not any(c.get_gid() == "elliptic_equality" for c in ax.collections)
    PLOT.plt.close(fig)
