"""Atomic incremental results and guarded configuration snapshots."""

from copy import deepcopy
from hashlib import sha256

import numpy as np
import yaml

from experiments.correctors.experiment_data import (
    load_results, results_path, save_result,
)
from experiments.solver_config import numerical_solver_settings

METRICS = ("total_l2", "total_h1_semi", "total_h1")


def _fixed_settings(config):
    """Sweep coordinates may change; the meaning of each cached solve may not."""
    fixed = deepcopy(config)
    for key in ("delta", "final_time", "corrector_kind", "solver_parameters"):
        fixed.pop(key, None)
    mesh = fixed.get("mesh", {})
    for key in ("N_H", "N_h"):
        mesh.pop(key, None)
    if not mesh:
        fixed.pop("mesh", None)
    return fixed


def prepare_experiment(config):
    """Retain cached runs when a sweep changes and archive previous snapshots."""
    csv_path = results_path(config)
    snapshot = csv_path.parent / "config.yaml"
    new_text = yaml.safe_dump(config, sort_keys=False)
    if snapshot.exists():
        old_text = snapshot.read_text(encoding="utf-8")
        previous = yaml.safe_load(old_text)
        if _fixed_settings(previous) != _fixed_settings(config):
            raise ValueError("Physical experiment settings changed; use a new experiment_name")
        if numerical_solver_settings(previous, default_modified_mass_lumped=True) != (
                numerical_solver_settings(config, default_modified_mass_lumped=True)):
            raise ValueError("Numerical solver settings changed; use a new experiment_name")
        if previous == config:
            return csv_path
        history = csv_path.parent / "config_history"
        history.mkdir(exist_ok=True)
        archived = history / f"{sha256(old_text.encode()).hexdigest()}.yaml"
        if not archived.exists():
            archived.write_text(old_text, encoding="utf-8")
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = snapshot.with_suffix(".tmp")
    temporary.write_text(new_text, encoding="utf-8")
    temporary.replace(snapshot)
    return csv_path


def completed_run_ids(table):
    if table.empty:
        return set()
    values = table.reindex(columns=METRICS).to_numpy(dtype=float)
    valid = (np.isfinite(values) & (values >= 0)).all(axis=1)
    valid &= table.status.eq("completed").to_numpy()
    valid &= table.reindex(columns=["measurement_domain"]).eq("K_H").iloc[:, 0].to_numpy()
    return set(table.loc[valid, "run_id"])
