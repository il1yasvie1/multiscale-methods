"""Solve square-patch correctors and measure errors on a fixed inner square."""

from pathlib import Path
from time import perf_counter
import traceback

import numpy as np
from mpi4py import MPI

from experiments.solver_config import options_for_kind
from .experiment_config import expand_runs, load_config, solver_parameters
from .experiment_data import (
    completed_run_ids, load_results, prepare_experiment, save_result,
)
from .experiment_metrics import compute_metrics


def run_one(params, grouped_options):
    from dolfinx import mesh
    from multiscale.correctors import create_local_correctors
    from multiscale.problems import PeriodicCoefficientProblem

    comm = MPI.COMM_WORLD
    started = perf_counter()
    R, n = params["R"], params["n"]
    domain = mesh.create_rectangle(
        comm, [np.array([-R / 2, -R / 2]), np.array([R / 2, R / 2])],
        [n, n], cell_type=mesh.CellType.triangle,
    )
    problem = PeriodicCoefficientProblem(epsilon=params["epsilon"])
    exact = problem.periodic_cell_correctors(domain)
    settings = {"kind": params["corrector_kind"]}
    if params["T"] is not None:
        settings["final_time"] = params["T"]
    options = options_for_kind(grouped_options, params["corrector_kind"],
                               default_modified_mass_lumped=True)
    solver = create_local_correctors(domain, ("P", 1), problem.coefficient(domain),
                                     settings, solver_parameters=options)
    setup_seconds = comm.allreduce(perf_counter() - started, op=MPI.MAX)
    started = perf_counter()
    correctors = solver.solve()
    solve_seconds = comm.allreduce(perf_counter() - started, op=MPI.MAX)
    second_max = comm.allreduce(float(np.max(np.abs(correctors[1].x.array), initial=0)),
                                op=MPI.MAX)
    if second_max > 1e-8:
        raise RuntimeError(f"Expected chi_2 = 0; max |chi_2| = {second_max:g}")
    started = perf_counter()
    metrics = compute_metrics(correctors, exact, domain, params["H"])
    if any(not np.isfinite(value) for value in metrics.values()):
        raise RuntimeError("Nonfinite corrector error")
    return dict(num_dofs=solver.function_space.dofmap.index_map.size_global,
                setup_seconds=setup_seconds, solve_seconds=solve_seconds,
                metrics_seconds=comm.allreduce(perf_counter() - started, op=MPI.MAX),
                measurement_domain="K_H", measurement_area=params["H"]**2,
                chi2_max=second_max, **metrics)


def run_config(config_path: str | Path):
    comm = MPI.COMM_WORLD
    state, setup_error = None, None
    if comm.rank == 0:
        try:
            config = load_config(config_path)
            csv_path = prepare_experiment(config)
            table = load_results(csv_path)
            state = (expand_runs(config), csv_path, solver_parameters(config),
                     completed_run_ids(table))
        except Exception:
            setup_error = traceback.format_exc()
    setup_error = comm.bcast(setup_error, root=0)
    if setup_error:
        raise RuntimeError(setup_error)
    runs, csv_path, options, completed = comm.bcast(state, root=0)
    if comm.rank == 0:
        skipped = sum(row["run_id"] in completed for row in runs)
        print(f"Local corrector runs: {skipped}/{len(runs)} already completed; "
              f"{len(runs) - skipped} remaining", flush=True)
    failures = 0
    for params in runs:
        if params["run_id"] in completed:
            continue
        if comm.rank == 0:
            print(f"H={params['H']:g} delta={params['delta']:g} "
                  f"T={params['T']} {params['corrector_kind']}", flush=True)
        error, values = None, {}
        try:
            values = run_one(params, options)
        except Exception:
            error = traceback.format_exc()
        errors = comm.allgather(error)
        write_error = None
        if comm.rank == 0:
            try:
                failed = any(errors)
                failures += int(failed)
                row = {**params, "status": "failed" if failed else "completed",
                       "error_message": "\n".join(e for e in errors if e)}
                if not failed:
                    row.update(values)
                table = save_result(csv_path, table, row)
                print(f"  {row['status']}", flush=True)
            except Exception:
                write_error = traceback.format_exc()
        write_error = comm.bcast(write_error, root=0)
        if write_error:
            raise RuntimeError(write_error)
    failures = comm.bcast(failures if comm.rank == 0 else None, root=0)
    if failures:
        raise RuntimeError(f"{failures} runs failed; see {csv_path}")
    return csv_path
