"""Diagnostics evaluated while the mesh and local correctors are available."""

from __future__ import annotations

import math
from time import perf_counter
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from dolfinx import fem


def solution_errors(solution: fem.Function, exact_solution) -> dict[str, float]:
    import ufl
    from multiscale.fem_utils import error_norms

    dx = ufl.dx(domain=solution.function_space.mesh,
                metadata={"quadrature_degree": 12})
    return {f"{name}_error": value for name, value in
            error_norms((solution - exact_solution,), dx).items()}


def _facet_l2_squared(points, values) -> float:
    """Exact simplex-facet integral of the squared P1 trace, summed by column."""
    points, values = np.asarray(points), np.asarray(values)
    n = len(points)
    edges = points[1:] - points[0]
    measure = math.sqrt(max(0.0, float(np.linalg.det(edges @ edges.T)))) / math.factorial(n - 1)
    # The P1 face mass matrix is |F|/(n(n+1)) * (I + 11^T).
    return float(measure / (n * (n + 1)) * (
        np.sum(np.abs(values)**2) + np.sum(np.abs(values.sum(axis=0))**2)
    ))


def interface_jumps(method, solution) -> dict[str, float]:
    """Collective, unweighted jumps on internal coarse facets only.

    Every rank holds the same COMM_SELF mesh; rank 0 receives patch data one
    rank at a time, avoiding a gathered copy of every rank's arrays.
    P1 traces are integrated exactly on the fine facets subdividing coarse facets.
    """
    domain, V = method.fine_mesh, method.V_multiscale
    count = V.dofmap.index_map.size_local
    if method.comm.rank != 0:
        method.comm.send(method.cell_basis_data, dest=0)
        return {}
    correctors = np.empty((count, domain.geometry.dim), dtype=solution.x.array.dtype)
    coverage = np.zeros(count, dtype=np.int32)

    def add_cells(cells):
        for data in cells.values():
            correctors[data.fine_dofs] = data.corrector_values
            coverage[data.fine_dofs] += 1

    merge_error = None
    for rank in range(method.comm.size):
        cells = method.cell_basis_data if rank == 0 else method.comm.recv(source=rank)
        if merge_error is None:
            try:
                add_cells(cells)
            except (ValueError, IndexError) as error:
                # Receive remaining ranks before reporting malformed data.
                merge_error = error
    if merge_error is not None:
        raise ValueError("Invalid per-cell corrector data") from merge_error
    if not np.all(coverage == 1):
        raise ValueError("Every fine DG dof must have exactly one coarse-cell corrector")
    tdim = domain.topology.dim
    parent = np.full(domain.topology.index_map(tdim).size_local, -1, dtype=np.int32)
    parent[method.coarse_to_fine_meshtag.indices] = method.coarse_to_fine_meshtag.values
    if np.any(parent < 0):
        raise ValueError("Every fine cell must have a coarse parent")
    coordinates = V.tabulate_dof_coordinates()
    domain.topology.create_connectivity(tdim - 1, tdim)
    connectivity = domain.topology.connectivity(tdim - 1, tdim)
    squared = dict(msfem=0.0, corrector=0.0)
    for facet in range(domain.topology.index_map(tdim - 1).size_local):
        cells = connectivity.links(facet)
        if len(cells) != 2 or parent[cells[0]] == parent[cells[1]]:
            continue
        left = V.dofmap.cell_dofs(int(cells[0]))
        right = V.dofmap.cell_dofs(int(cells[1]))
        matches = np.all(np.isclose(coordinates[left, None, :],
                                   coordinates[right][None, :, :],
                                   rtol=0, atol=1e-12), axis=2)
        il, ir = np.nonzero(matches)
        if len(il) != tdim:
            raise ValueError("Expected matching P1 nodes on a simplex facet")
        left, right = left[il], right[ir]
        points = coordinates[left]
        squared["msfem"] += _facet_l2_squared(points, solution.x.array[left] - solution.x.array[right])
        squared["corrector"] += _facet_l2_squared(points, correctors[left] - correctors[right])
    return {f"{name}_jump_l2": math.sqrt(max(0.0, value)) for name, value in squared.items()}


class CorrectorError:
    """Accumulate directional L2 and H1-seminorm errors over coarse cells."""

    def __init__(self, problem):
        self.problem = problem
        self.l2_squared = 0.0
        self.h1_semi_squared = 0.0
        self.seconds = 0.0

    def __call__(self, patch_mesh, coarse_cell_patch_cells, correctors) -> None:
        from dolfinx import mesh
        import ufl

        started = perf_counter()
        cells = np.sort(np.asarray(coarse_cell_patch_cells, dtype=np.int32))
        tags = mesh.meshtags(
            patch_mesh, patch_mesh.topology.dim, cells,
            np.ones(len(cells), dtype=np.int32),
        )
        dx_K = ufl.Measure("dx", domain=patch_mesh, subdomain_data=tags)(
            1, metadata={"quadrature_degree": 12}
        )
        references = self.problem.periodic_cell_correctors(patch_mesh)
        if len(references) != len(correctors):
            raise ValueError("Reference correctors and computed correctors differ in count")
        from multiscale.fem_utils import squared_error_components

        l2_squared, h1_semi_squared = squared_error_components(
            (computed - reference for computed, reference in zip(correctors, references)),
            dx_K,
        )
        self.l2_squared += l2_squared
        self.h1_semi_squared += h1_semi_squared
        self.seconds += perf_counter() - started

    def results(self) -> dict[str, float]:
        from multiscale.fem_utils import norms_from_squared_components

        return {f"corrector_{name}_error": value for name, value in
                norms_from_squared_components(self.l2_squared,
                                              self.h1_semi_squared).items()}
