import math

from dolfinx import mesh, fem
from mpi4py import MPI
import ufl
import numpy as np


def boundary_facets(domain):
    tdim = domain.topology.dim
    fdim = tdim - 1
    domain.topology.create_connectivity(fdim, tdim)
    return mesh.exterior_facet_indices(domain.topology)


def boundary_dofs(V):
    return fem.locate_dofs_topological(
        V, V.mesh.topology.dim - 1, boundary_facets(V.mesh)
    )


def zero_dirichlet_bc(V):
    return fem.dirichletbc(fem.Function(V), boundary_dofs(V))


def squared_error_components(differences, dx) -> tuple[float, float]:
    """Return rank-local squared L2 and H1-seminorm errors on ``dx``."""
    l2_form = 0
    h1_semi_form = 0
    count = 0
    for difference in differences:
        count += 1
        l2_form += ufl.inner(difference, difference) * dx
        h1_semi_form += ufl.inner(ufl.grad(difference), ufl.grad(difference)) * dx
    if count == 0:
        raise ValueError("At least one error difference is required")
    return (
        float(np.real(fem.assemble_scalar(fem.form(l2_form)))),
        float(np.real(fem.assemble_scalar(fem.form(h1_semi_form)))),
    )


def norms_from_squared_components(l2_squared: float,
                                  h1_semi_squared: float) -> dict[str, float]:
    """Finish accumulated squared errors after any required MPI reduction."""
    l2 = math.sqrt(max(0.0, l2_squared))
    h1_semi = math.sqrt(max(0.0, h1_semi_squared))
    return {"l2": l2, "h1_semi": h1_semi, "h1": math.hypot(l2, h1_semi)}


def error_norms(differences, dx) -> dict[str, float]:
    """Return global L2, H1-seminorm, and H1 errors on ``dx``.

    For discontinuous functions, the H1 terms are cellwise and exclude jumps.
    """
    l2_squared, h1_semi_squared = squared_error_components(differences, dx)
    comm = dx.ufl_domain().ufl_cargo().comm
    return norms_from_squared_components(
        comm.allreduce(l2_squared, op=MPI.SUM),
        comm.allreduce(h1_semi_squared, op=MPI.SUM),
    )


def error_norm(uh: fem.Function, u, norm_type: str) -> float:
    """Return one global norm, assembling only the requested form."""
    if norm_type not in ("L2", "H1-semi", "H1"):
        raise ValueError("norm_type must be 'L2', 'H1', or 'H1-semi'")
    difference = uh - u
    l2_term = ufl.inner(difference, difference)
    h1_semi_term = ufl.inner(ufl.grad(difference), ufl.grad(difference))
    integrand = (l2_term if norm_type == "L2" else
                 h1_semi_term if norm_type == "H1-semi" else
                 l2_term + h1_semi_term)
    dx = ufl.dx(domain=uh.function_space.mesh, metadata={"quadrature_degree": 12})
    local_squared = float(np.real(fem.assemble_scalar(fem.form(integrand * dx))))
    squared = uh.function_space.mesh.comm.allreduce(local_squared, op=MPI.SUM)
    return math.sqrt(max(0.0, squared))
