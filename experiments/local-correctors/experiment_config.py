"""Configuration for fixed-core local corrector experiments (physical times)."""

from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path
import re

import numpy as np
import yaml

from experiments.solver_config import solver_parameters as grouped_options


def _positive(value, label):
    if (type(value) not in (int, float) or not math.isfinite(value) or value <= 0):
        raise ValueError(f"{label} must be a finite positive number")
    return float(value)


def _choices(value, label):
    values = value if isinstance(value, list) else [value]
    if not values or len(set(values)) != len(values):
        raise ValueError(f"{label} must contain distinct values")
    return values


def _integer(value, label):
    integer = round(value)
    if integer < 0 or not math.isclose(value, integer, rel_tol=0, abs_tol=1e-9):
        raise ValueError(f"{label} must be an integer so core and patch align with h")
    return integer


def _grid_values(spec, label, *, allow_zero=False, preserve_geometric_grid=False):
    if not isinstance(spec, dict):
        raise ValueError(f"{label} needs start, stop, num")
    spacing = spec.get("spacing", "linear")
    if spacing not in ("linear", "log"):
        raise ValueError(f"{label}.spacing must be 'linear' or 'log'")
    if spacing == "log":
        start, stop = spec.get("start"), spec.get("stop")
        if any(type(v) not in (int, float) or not math.isfinite(v) for v in (start, stop)):
            raise ValueError(f"{label}.start and stop must be finite exponents")
        base = _positive(spec.get("base", 10), f"{label}.base")
        if base <= 1:
            raise ValueError(f"{label}.base must be greater than 1")
    else:
        endpoints = []
        for key in ("start", "stop"):
            value = spec.get(key)
            if allow_zero:
                if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                    raise ValueError(f"{label}.{key} must be finite and nonnegative")
                endpoints.append(float(value))
            else:
                endpoints.append(_positive(value, f"{label}.{key} (fill in the physical time)"))
        start, stop = endpoints
    num = spec.get("num")
    if type(num) is not int or num < 1 or stop < start or (num == 1 and start != stop):
        raise ValueError(f"Invalid {label} grid")
    if num > 1 and start == stop:
        raise ValueError(f"{label} grid must contain distinct values")
    if spacing == "log":
        try:
            first = _positive(base ** start, f"{label} first generated value")
            last = _positive(base ** stop, f"{label} last generated value")
        except OverflowError as error:
            raise ValueError(f"{label} log grid must produce finite positive values") from error
        # Keep old T grids bit-for-bit identical for cached run IDs.
        values = (np.geomspace(first, last, num) if preserve_geometric_grid
                  else np.logspace(start, stop, num, base=base))
    else:
        values = np.linspace(start, stop, num)
    return values.tolist()


def time_values(config):
    """Physical T values; log grids use base**linspace(start, stop, num)."""
    spec = config.get("final_time")
    if spec is None and "modified" not in config["corrector_kind"]:
        return []
    return _grid_values(spec, "final_time", preserve_geometric_grid=True)


def delta_values(config):
    """Expand explicit values or a linear/logarithmic grid of ratios."""
    spec = config.get("delta")
    values = (_grid_values(spec, "delta", allow_zero=True) if isinstance(spec, dict)
              else _choices(spec, "delta"))
    if any(type(d) not in (int, float) or not math.isfinite(d) or d < 0 for d in values):
        raise ValueError("delta must contain finite nonnegative numbers")
    return _choices(values, "delta")


def solver_parameters(config):
    options = grouped_options(config, default_modified_mass_lumped=True)
    if "parabolic" in options:
        raise ValueError("local-correctors currently supports elliptic and modified only")
    return options


def load_snapshot(path):
    """Read snapshots, including the earlier log grid with physical endpoints."""
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    spec = config.get("final_time") or {}
    if spec.get("spacing") == "log" and "base" not in spec:
        spec.update(base=2, start=math.log2(spec["start"]), stop=math.log2(spec["stop"]))
    return config


def load_config(path):
    path = Path(path)
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or config.get("experiment") != "local-correctors":
        raise ValueError("experiment must be 'local-correctors'")
    name = config.get("experiment_name", path.stem)
    if name != path.stem or not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise ValueError("experiment_name must match the YAML filename")
    config["experiment_name"] = name
    problem = config.get("problem", {})
    if problem.get("name") != "periodic":
        raise ValueError("local-correctors requires problem.name: periodic")
    epsilon = _positive(problem.get("epsilon"), "problem.epsilon")
    kinds = config.get("corrector_kind")
    if (not isinstance(kinds, list) or not kinds or len(set(kinds)) != len(kinds)
            or any(kind not in ("elliptic", "modified") for kind in kinds)):
        raise ValueError("corrector_kind must be a subset of elliptic, modified")
    mesh = config.get("mesh", {})
    for label in ("N_H", "N_h"):
        values = _choices(mesh.get(label), f"mesh.{label}")
        if any(type(n) is not int or n < 1 for n in values):
            raise ValueError(f"mesh.{label} must contain positive integers")
    deltas = delta_values(config)
    time_values(config)
    if (config.get("final_time") or {}).get("spacing") == "log":
        # Distinguish new snapshots from legacy grids with physical endpoints.
        config["final_time"].setdefault("base", 10)
    solver_parameters(config)
    # Validate geometry before creating a result snapshot or entering MPI solves.
    for nh, nf, delta in product(_choices(mesh["N_H"], "N_H"),
                                 _choices(mesh["N_h"], "N_h"), deltas):
        _integer(nf / nh, "H/h")
        _integer(delta * nf / nh, "delta*H/h")
        _integer(1 / (nh * epsilon), "H/epsilon")
        if nf < nh:
            raise ValueError("N_h must be >= N_H")
    return config


def expand_runs(config):
    options = solver_parameters(config)
    times = time_values(config)
    mesh = config["mesh"]
    runs = []
    for nh, nf, delta in product(_choices(mesh["N_H"], "N_H"),
                                 _choices(mesh["N_h"], "N_h"),
                                 delta_values(config)):
        H, h = 1 / nh, 1 / nf
        core_n = _integer(H / h, "H/h")
        buffer_n = _integer(delta * H / h, "delta*H/h")
        for kind in config["corrector_kind"]:
            for T in ([None] if kind == "elliptic" else times):
                row = dict(experiment_name=config["experiment_name"],
                           problem="periodic", epsilon=config["problem"]["epsilon"],
                           N_H=nh, N_h=nf, H=H, h=h, delta=float(delta),
                           R=(1 + 2 * delta) * H, n=core_n + 2 * buffer_n,
                           core_n=core_n, buffer_n=buffer_n,
                           corrector_kind=kind, T=T)
                if kind == "modified":
                    row["mass_lumped"] = options.get("modified", {}).get("mass_lumped", True)
                encoded = json.dumps(row, sort_keys=True, separators=(",", ":"))
                row["run_id"] = sha256(encoded.encode()).hexdigest()[:12]
                runs.append(row)
    return runs
