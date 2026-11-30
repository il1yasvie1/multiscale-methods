from abc import ABC, abstractmethod
from contextlib import ExitStack
import math
import numpy as np
from scipy.ndimage import gaussian_filter
from dolfinx.mesh import Mesh 
from dolfinx import fem
from dolfinx.fem import petsc as fem_petsc
import dolfinx
from petsc4py import PETSc

import ufl

from multiscale.fem_utils import boundary_dofs

class EllipticProblemData(ABC):
    @abstractmethod
    def coefficient(self, domain: Mesh):
        raise NotImplementedError

    @abstractmethod
    def source(self, domain: Mesh):
        raise NotImplementedError

    def reference_solution(self, domain: Mesh) -> fem.Function:
        V = fem.functionspace(domain, ("P", 1))
        u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
        dx = ufl.dx(domain=domain, metadata={"quadrature_degree": 12})
        a = ufl.inner(self.coefficient(domain) * ufl.grad(u), ufl.grad(v)) * dx
        L = self.source(domain) * v * dx
        bc = fem.dirichletbc(dolfinx.default_scalar_type(0), boundary_dofs(V), V)
        with ExitStack() as resources:
            matrix = fem_petsc.assemble_matrix(fem.form(a), bcs=[bc])
            resources.callback(matrix.destroy)
            matrix.assemble()
            rhs = fem_petsc.assemble_vector(fem.form(L))
            resources.callback(rhs.destroy)
            rhs.ghostUpdate(addv=PETSc.InsertMode.ADD_VALUES,
                            mode=PETSc.ScatterMode.REVERSE)
            fem_petsc.set_bc(rhs, [bc])
            solver = PETSc.KSP().create(matrix.comm)
            resources.callback(solver.destroy)
            solver.setOperators(matrix)
            solver.setOptionsPrefix("elliptic_problem_")
            solver.setType(PETSc.KSP.Type.PREONLY)
            solver.getPC().setType(PETSc.PC.Type.LU)
            solver.setFromOptions()
            solver.setErrorIfNotConverged(True)
            solution = fem.Function(V)
            solver.solve(rhs, solution.x.petsc_vec)
            solution.x.scatter_forward()
            return solution


class ConstantCoefficientProblem(EllipticProblemData):
    def coefficient(self, domain):
        return 1.0

    def exact_solution(self, domain):
        x = ufl.SpatialCoordinate(domain)
        u_exact = ufl.sin(ufl.pi * x[0]) * ufl.sin(ufl.pi * x[1]) 
        return u_exact

    def source(self, domain: Mesh):
        f = 2 * ufl.pi**2 * self.exact_solution(domain) 
        return f


class NonConstantCoefficientProblem(EllipticProblemData):
    def coefficient(self, domain):
        x = ufl.SpatialCoordinate(domain)
        return 1.0 + x[0]

    def exact_solution(self, domain):
        x = ufl.SpatialCoordinate(domain)
        u_exact = ufl.sin(ufl.pi * x[0]) * ufl.sin(ufl.pi * x[1]) 
        return u_exact

    def source(self, domain: Mesh):
        x = ufl.SpatialCoordinate(domain)
        return (
            2 * ufl.pi**2 * (1.0 + x[0]) * self.exact_solution(domain)
            - ufl.pi * ufl.cos(ufl.pi * x[0]) * ufl.sin(ufl.pi * x[1])
        )


class PeriodicCoefficientProblem(EllipticProblemData):
    def __init__(self, epsilon: float = 0.05):
        self.epsilon = epsilon

    def coefficient(self, domain: Mesh):
        x = ufl.SpatialCoordinate(domain)[0]
        theta = 2 * ufl.pi * x / self.epsilon
        return (1 / (8 * ufl.pi**2)) * ufl.as_matrix(
            [
                [2 / (2 + ufl.cos(theta)), 0],
                [0, 1 + 0.5 * ufl.cos(theta)],
            ]
        )
    def exact_solution(self, domain: Mesh):
        x, y = ufl.SpatialCoordinate(domain)
        return (
            ufl.sin(2 * ufl.pi * x) * ufl.sin(2 * ufl.pi * y)
            + self.epsilon / 2
            * ufl.cos(2 * ufl.pi * x) * ufl.sin(2 * ufl.pi * y)
            * ufl.sin(2 * ufl.pi * x / self.epsilon)
        )

    def source(self, domain: Mesh):
        return -ufl.div(
            self.coefficient(domain) * ufl.grad(self.exact_solution(domain))
        )

    def homogenized_tensor(self) -> np.ndarray:
        return np.eye(2) / (8 * math.pi**2)

    def periodic_cell_correctors(self, domain: Mesh):
        x = ufl.SpatialCoordinate(domain)
        chi = self.epsilon / (4 * ufl.pi) * ufl.sin(
            2 * ufl.pi * x[0] / self.epsilon
        )
        return [chi, 0.0]


class RandomCoefficientProblem(EllipticProblemData):
    def __init__(self, micro_size=16, seed=42, model="lognormal",
                 correlation_length=0.125, log_std=0.75, low=1.0, high=9.0):
        if type(micro_size) is not int or micro_size < 2:
            raise ValueError("micro_size must be an integer >= 2")
        if correlation_length <= 0 or log_std < 0 or low <= 0 or high <= low:
            raise ValueError("Invalid random coefficient parameters")
        self.micro_size = micro_size
        self.seed = seed
        self.model = model
        rng = np.random.default_rng(seed)
        if model == "checkerboard":
            self.values = np.where(rng.integers(0, 2, (micro_size, micro_size)),
                                   high, low).astype(float)
        elif model == "lognormal":
            width = correlation_length * micro_size / math.sqrt(2)
            impulse = np.zeros((micro_size, micro_size))
            impulse[0, 0] = 1
            kernel = gaussian_filter(impulse, width, mode="wrap")
            g = gaussian_filter(rng.standard_normal(impulse.shape),
                                width, mode="wrap") / np.linalg.norm(kernel)
            self.values = np.exp(log_std * g - log_std**2 / 2)
        else:
            raise ValueError("model must be lognormal or checkerboard")

    def sample(self, x):
        indices = np.clip(np.floor(x[:2] * self.micro_size).astype(int),
                          0, self.micro_size - 1)
        return self.values[indices[0], indices[1]]

    def coefficient(self, domain: Mesh):
        V = fem.functionspace(domain, ("DG", 0))
        a = fem.Function(V)
        a.interpolate(self.sample)
        return a * ufl.Identity(2)

    def source(self, domain: Mesh):
        return fem.Constant(domain, dolfinx.default_scalar_type(1))
