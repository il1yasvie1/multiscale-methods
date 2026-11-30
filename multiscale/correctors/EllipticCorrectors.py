from contextlib import ExitStack

from dolfinx import fem
from dolfinx.fem import petsc as fem_petsc
from petsc4py import PETSc
import ufl

from multiscale.fem_utils import zero_dirichlet_bc
from .LocalCorrectors import LocalCorrectors


class EllipticCorrectors(LocalCorrectors):
    def solve(self) -> list[fem.Function]:
        V = self.function_space
        A = self.coefficient
        uj, v = ufl.TrialFunction(V), ufl.TestFunction(V)
        dx = ufl.dx(
            domain=self.mesh,
            metadata={"quadrature_degree": self.quadrature_degree},
        )
        lhs = ufl.inner(A * ufl.grad(uj), ufl.grad(v)) * dx
        zero_bc = zero_dirichlet_bc(V)

        petsc_options = {"ksp_type": "preonly", "pc_type": "lu"}
        petsc_options.update(self.solver_parameters)

        with ExitStack() as resources:
            matrix = fem_petsc.assemble_matrix(fem.form(lhs), bcs=[zero_bc])
            resources.callback(matrix.destroy)
            matrix.assemble()
            solver = PETSc.KSP().create(matrix.comm)
            resources.callback(solver.destroy)
            solver.setOperators(matrix)
            solver.setOptionsPrefix("local_corrector_problem_")
            options = PETSc.Options()
            inserted = []
            try:
                for key, value in petsc_options.items():
                    if key == "ksp_error_if_not_converged":
                        continue
                    options[f"{solver.getOptionsPrefix()}{key}"] = value
                    inserted.append(key)
                solver.setFromOptions()
            finally:
                for key in inserted:
                    del options[f"{solver.getOptionsPrefix()}{key}"]
            solver.setErrorIfNotConverged(True)

            correctors = []
            for j in range(self.gdim):
                ej = ufl.as_vector([int(i == j) for i in range(self.gdim)])
                rhs_form = fem.form(-ufl.inner(A * ej, ufl.grad(v)) * dx)
                rhs = fem_petsc.assemble_vector(rhs_form)
                try:
                    rhs.ghostUpdate(addv=PETSc.InsertMode.ADD_VALUES,
                                    mode=PETSc.ScatterMode.REVERSE)
                    fem_petsc.set_bc(rhs, [zero_bc])
                    corrector = fem.Function(V)
                    solver.solve(rhs, corrector.x.petsc_vec)
                    corrector.x.scatter_forward()
                    correctors.append(corrector)
                finally:
                    rhs.destroy()
            return correctors
