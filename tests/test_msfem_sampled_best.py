"""Recommended-time MsFEM configuration checks without a PDE runtime."""

from copy import deepcopy
from pathlib import Path

import pytest

from experiments.msfem.experiment_config import (
    delta_values, expand_runs, load_config, recommended_time, validate_snapshot,
)


CONFIG = Path(__file__).resolve().parents[1] / "configs/msfem/periodic-best-T.yaml"


def test_recommended_time_expands_paired_runs():
    config = load_config(CONFIG)
    runs = list(expand_runs(config))
    assert len(runs) == len({run["run_id"] for run in runs}) == 50
    assert delta_values(config) == [index / 16 for index in range(25)]
    for delta in delta_values(config):
        pair = [run for run in runs if run["delta"] == delta]
        assert {run["corrector_kind"] for run in pair} == {"elliptic", "modified"}
        selected = next(run for run in pair if run["corrector_kind"] == "modified")
        assert selected["time_selection"] == "sampled-best"
        assert selected["final_time"] == pytest.approx((3 + 13.40 * delta) / 1024)
        assert selected["assembly_type"] == "petrov_galerkin"
    assert recommended_time(1 / 32, 1 / 8, 1) == pytest.approx((3 + 26.8) / 1024)


def test_omitting_method_preserves_legacy_run_ids_and_snapshot():
    current = load_config(CONFIG)
    legacy = deepcopy(current)
    legacy["method"] = "msfem"
    assert [run["run_id"] for run in expand_runs(current)] == [
        run["run_id"] for run in expand_runs(legacy)
    ]
    validate_snapshot(legacy, current)


@pytest.mark.parametrize("setting", [
    {"sampled-best": 1}, {"sampled-best": False},
    {"sampled-best": True, "final_time": 0.01},
])
def test_reject_invalid_sampled_best_settings(setting):
    config = load_config(CONFIG)
    config["modified_settings"] = [setting]
    with pytest.raises(ValueError, match="modified_settings"):
        list(expand_runs(config))


def test_reject_sampled_best_for_nonperiodic_problem():
    config = load_config(CONFIG)
    config["problem"] = {"name": "constant"}
    with pytest.raises(ValueError, match="periodic"):
        list(expand_runs(config))
