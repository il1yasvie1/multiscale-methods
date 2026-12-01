"""Read and expand the small YAML schema used by batch experiments."""

from hashlib import sha256
from itertools import product
import json
from math import isfinite
from pathlib import Path
import re

import numpy as np
import yaml

from experiments.solver_config import (
    numerical_solver_settings,
    solver_parameters as grouped_solver_parameters,
)


def load_config(path: str | Path) -> dict:
    path = Path(path)
    with open(path, encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError("Experiment YAML must contain a mapping")
    name = config.get("experiment_name", path.stem)
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise ValueError("experiment_name must contain only letters, digits, '_' or '-'")
    if name != path.stem:
        raise ValueError("experiment_name must match the YAML filename")
    config["experiment_name"] = name
    if config.get("experiment") != "msfem":
        raise ValueError("experiment must be 'msfem' for experiments/msfem")
    if config.get("method", "msfem") != "msfem":
        raise ValueError("Only the msfem method is currently supported")
    problem = config.get("problem")
    if not isinstance(problem, dict) or problem.get("name") not in (
        "constant", "nonconstant", "periodic", "random"
    ):
        raise ValueError("problem.name must be constant, nonconstant, periodic or random")
    for key in ("N_H", "N_h"):
        if key not in config.get("mesh", {}):
            raise ValueError(f"mesh.{key} is required")
    grouped_solver_parameters(config, default_modified_mass_lumped=False)
    return config


def validate_snapshot(previous: dict, current: dict) -> None:
    """Keep one experiment directory tied to one method and problem family."""
    if (previous.get("experiment", "msfem") != current["experiment"] or
            previous.get("method", "msfem") != current.get("method", "msfem") or
            previous.get("problem", {}).get("name") != current["problem"]["name"]):
        raise ValueError(
            "An existing experiment directory uses a different method or problem; "
            "choose a new experiment_name"
        )
    if numerical_solver_settings(previous, default_modified_mass_lumped=False,
                                 legacy_snapshot=True) != numerical_solver_settings(
                                     current, default_modified_mass_lumped=False
                                 ):
        raise ValueError("Numerical solver settings changed; use a new experiment_name")


def _choices(value, label: str) -> list:
    values = value if isinstance(value, list) else [value]
    if not values or any(item is None for item in values):
        raise ValueError(f"{label} must be a nonempty value or list")
    return values


def delta_values(config: dict) -> list[float]:
    """Accept explicit ratios or the linear grid used by local-correctors."""
    spec = config["delta"]
    if isinstance(spec, dict):
        if spec.get("spacing", "linear") != "linear" or set(spec) - {"spacing", "start", "stop", "num"}:
            raise ValueError("delta grid needs linear spacing, start, stop, and num")
        start, stop, num = spec.get("start"), spec.get("stop"), spec.get("num")
        if (type(start) not in (int, float) or type(stop) not in (int, float)
                or not isfinite(start) or not isfinite(stop) or start < 0
                or stop < start or type(num) is not int or num < 1
                or (num == 1 and start != stop) or (num > 1 and start == stop)):
            raise ValueError("Invalid delta linear grid")
        values = np.linspace(start, stop, num).tolist()
    else:
        values = _choices(spec, "delta")
    if any(type(value) not in (int, float) or not isfinite(value) or value < 0
           for value in values) or len(set(values)) != len(values):
        raise ValueError("delta must contain distinct finite nonnegative ratios")
    return [float(value) for value in values]


def recommended_time(epsilon: float, H: float, delta: float) -> float:
    """Empirical periodic recommendation; the H extension remains to be tested."""
    return 3 * epsilon**2 + 6.70 * epsilon * delta * H


def expand_runs(config: dict):
    problem = config["problem"]
    random_settings = {}
    if problem["name"] == "random":
        model = problem.get("model", "lognormal")
        micro_size = problem.get("micro_size", 16)
        seed = problem.get("seed", 42)
        length = problem.get("correlation_length", 0.125)
        std = problem.get("log_std", 0.75)
        low, high = problem.get("low", 1.0), problem.get("high", 9.0)
        if (model not in ("lognormal", "checkerboard") or
                type(micro_size) is not int or micro_size < 2 or
                type(seed) is not int or
                not isinstance(length, (int, float)) or length <= 0 or
                not isinstance(std, (int, float)) or std < 0 or
                not isinstance(low, (int, float)) or
                not isinstance(high, (int, float)) or not 0 < low < high):
            raise ValueError("Invalid random problem parameters")
        random_settings = dict(random_model=model, micro_size=micro_size,
                               seed=seed, correlation_length=float(length),
                               log_std=float(std), low=float(low), high=float(high))
    epsilons = _choices(problem["epsilon"], "problem.epsilon") if "epsilon" in problem else [None]
    if problem["name"] != "periodic" and epsilons != [None]:
        raise ValueError("epsilon is only supported for the periodic problem")
    if problem["name"] == "periodic" and any(
        value is None or float(value) <= 0 for value in epsilons
    ):
        raise ValueError("periodic problems require positive epsilon")
    mesh = config["mesh"]
    settings = config.get("parabolic_settings", [])
    if not isinstance(settings, list) or any(
        not isinstance(setting, dict) or
        not {"final_time", "num_time_steps"} <= setting.keys()
        for setting in settings
    ):
        raise ValueError(
            "parabolic_settings must be a list of mappings with "
            "final_time and num_time_steps"
        )
    modified_settings = config.get("modified_settings", [])
    if not isinstance(modified_settings, list):
        raise ValueError("modified_settings must be a list")
    for setting in modified_settings:
        if not isinstance(setting, dict):
            raise ValueError("modified_settings entries must be mappings")
        if setting.keys() == {"final_time"}:
            T = setting["final_time"]
            if type(T) not in (int, float) or not isfinite(T) or T <= 0:
                raise ValueError("modified final_time must be finite and positive")
        elif setting.keys() == {"sampled-best"} and type(setting["sampled-best"]) is bool and setting["sampled-best"]:
            if problem["name"] != "periodic":
                raise ValueError("sampled-best is supported only for periodic problems")
        else:
            raise ValueError("modified_settings needs final_time or sampled-best: true")
    settings_by_kind = {"elliptic": [None], "parabolic": settings, "modified": modified_settings}
    for epsilon, N_H, N_h, delta, assembly, kind in product(
        epsilons,
        _choices(mesh["N_H"], "mesh.N_H"),
        _choices(mesh["N_h"], "mesh.N_h"),
        delta_values(config),
        _choices(config.get("assembly_type", "petrov_galerkin"), "assembly_type"),
        _choices(config.get("corrector_kind", "elliptic"), "corrector_kind"),
    ):
        if type(N_H) is not int or type(N_h) is not int or N_H <= 0 or N_h < N_H:
            raise ValueError("N_H and N_h must be positive integers with N_h >= N_H")
        ratio = N_h // N_H
        if N_h % N_H or ratio & (ratio - 1):
            raise ValueError("N_h/N_H must be a power of two")
        if random_settings and N_h % random_settings["micro_size"]:
            raise ValueError("random micro_size must divide N_h so material edges align")
        if float(delta) < 0:
            raise ValueError("delta must be nonnegative")
        if assembly not in ("petrov_galerkin", "galerkin"):
            raise ValueError(f"Unknown assembly_type: {assembly}")
        if not isinstance(kind, str) or kind not in settings_by_kind:
            raise ValueError(f"Unknown corrector_kind: {kind}")
        times = settings_by_kind[kind]
        if not times:
            raise ValueError(f"{kind}_settings is required for {kind} runs")
        for setting in times:
            if kind == "parabolic":
                T = setting["final_time"]
                Nt = setting["num_time_steps"]
                if not isfinite(float(T)) or float(T) <= 0 or type(Nt) is not int or Nt <= 0:
                    raise ValueError("final_time and num_time_steps must be positive")
            elif kind == "modified":
                T = (recommended_time(float(epsilon), 1 / N_H, delta)
                     if "sampled-best" in setting else float(setting["final_time"]))
                Nt = None
            else:
                T = Nt = None
            params = dict(
                experiment_name=config["experiment_name"], method="msfem",
                problem=problem["name"], epsilon=epsilon,
                N_H=N_H, N_h=N_h, H=1 / N_H, h=1 / N_h,
                delta=float(delta), assembly_type=assembly,
                corrector_kind=kind, final_time=T, num_time_steps=Nt,
                time_step=None if Nt is None else T / Nt,
            )
            if kind == "modified" and "sampled-best" in setting:
                params["time_selection"] = "sampled-best"
            params.update(random_settings)
            encoded = json.dumps(params, sort_keys=True, separators=(",", ":"))
            params["run_id"] = sha256(encoded.encode()).hexdigest()[:12]
            yield params
