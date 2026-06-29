"""
NSAC simulation class
"""

import dolfin as df
import ufl
from NSAC.helpers import print_once


class NSAC_simulation(object):
    def __init__(self):

        print_once("Init NSAC_simulation...")
        print_once("Set fenics parameter...")
        # Parameters
        df.parameters["allow_extrapolation"] = True
        df.parameters["refinement_algorithm"] = "plaza_with_parent_facets"
        df.parameters["form_compiler"]["quadrature_degree"] = 20
        # To be able to run DG in parallel
        df.parameters["ghost_mode"] = "shared_facet"
        # Form compiler options
        df.parameters["form_compiler"]["optimize"] = True
        df.parameters["form_compiler"]["cpp_optimize"] = True
        df.parameters["std_out_all_processes"] = False

        df.set_log_level(df.LogLevel.PROGRESS)

        print_once("Set default parameter...")
        self.restart_file = None
        # write checkpoints
        self.write_checkpoints = True
        # dont project solution to CG for visualization
        self.project_to_cg = False
        # no sponge zones
        self.sponge = False

        # nondimensional parameter
        self.eps = 1.0
        self.Re = 1.0
        self.Mrf = 1.0
        self.Mw = 1.0
        self.Mp = 1.0

    def mesh(self):
        """
        Redefine this to return a df.mesh.
        """
        raise (NotImplementedError())

    def element(self):
        """
        Redefine this to return a df.MixedElement.
        """
        raise (NotImplementedError())

    def equation_of_state(self):
        """
        Redefine this to return EOS.
        """
        raise (NotImplementedError())

    def initial_values(self):
        """
        Redefine this to return initial data.
        """
        raise (NotImplementedError())

    def boundary_conditions(self):
        """
        Redefine this to return a list of df.DirichletBC objects.
        """
        raise (NotImplementedError())

    def governing_form(self):
        raise (NotImplementedError())

    def setup_simulation(self):
        """
        Set up objects to run simulation.
        """
        print_once("Set up simulation...")
        if not hasattr(self, "_mesh"):
            self.mesh()
        self._element = self.element()
        self._function_space = df.FunctionSpace(self._mesh, self._element)
        self.solution = df.Function(self._function_space)
        self.solution_prev = df.Function(self._function_space)
        self._EOS = self.equation_of_state()
        self.setup_solver()

        if self.restart_file == None:
            self.t = 0.0

        self.DT = df.Constant(self.dt)
        self.dt_max = min(self.dt_max, self.dt_analyze)

    def setup_solver(self):
        """
        Sometimes it is necessary to set up the solver again after breaking
        important references, e.g. after re-meshing.
        """

        self._governing_form = self.governing_form()
        self._boundary_conditions = self.boundary_conditions()

        du = df.TrialFunction(self._function_space)

        self.problem = df.NonlinearVariationalProblem(
            F=self._governing_form,
            u=self.solution,
            bcs=self._boundary_conditions,
            J=df.derivative(form=self._governing_form, u=self.solution, du=du),
        )

        self.solver = df.NonlinearVariationalSolver(self.problem)

        prm = self.solver.parameters
        # Newton
        prm["newton_solver"]["absolute_tolerance"] = 1e-10
        prm["newton_solver"]["relative_tolerance"] = 1e-15
        prm["newton_solver"]["maximum_iterations"] = 100
        # Linear Solver
        prm["newton_solver"]["linear_solver"] = "bicgstab"

        # Krylov Solver
        prm["newton_solver"]["krylov_solver"]["absolute_tolerance"] = 1e-10
        prm["newton_solver"]["krylov_solver"]["relative_tolerance"] = 1e-15
        prm["newton_solver"]["krylov_solver"]["nonzero_initial_guess"] = True
        prm["newton_solver"]["krylov_solver"]["report"] = True

    def solve(self):
        """
        Solve the nonlinear variational problem.
        """
        self.solver.solve()

    """"
    Model related functions
    """

    def viscous_tensor(self, v):
        """
        Viscous stress tensor.

        S = grad(v)+grad(v)^T-div(v)*Id
        """
        return df.grad(v) + df.grad(v).T - df.div(v) * df.Identity(self.dim)

    def h_interpol(self, phi):
        """
        (Nonlinear) phase interpolation function
        needed to obtain correct equilibria.

        if 0 <= phi <= 1:
        h(phi) = 3. * phi**2 - 2.* phi**3
        """
        return df.conditional(
            df.ge(phi, 0.0), 3.0 * phi**2 - 2.0 * phi**3, 0.0
        ) + df.conditional(df.ge(phi, 1), 1.0 - (3.0 * phi**2 - 2.0 * phi**3), 0.0)

    def dh_interpol(self, phi):
        """
        Derviative of h_interpol.

        dhdc    = 6. * phi * (1. - phi)
        """
        return df.conditional(
            ufl.And(df.ge(phi, 0.0), df.le(phi, 1.0)), 6.0 * phi * (1.0 - phi), 0.0
        )

    def d3h_interpol(self, phi):
        """
        Third derviative of h_interpol.

        d3hdc = -12
        """
        return -12.0

    def ddouble_well(self, phi):
        """
        Derivative of double well

        ddouble_well(phi) = Aconst/Mw**2 * 2.* phi * (2. * phi**2 - 3.*phi + 1.)
        """

        return self.Aconst / self.Mw**2 * 2.0 * phi * (2.0 * phi**2 - 3.0 * phi + 1.0)

    def d3double_well(self, phi):
        """
        Third derivative of double double_well

        d3double_well(phi) = Aconst/Mw**2 * 12. * (-1. + 2.*phi)
        """

        return self.Aconst / self.Mw**2 * 12.0 * (-1.0 + 2.0 * phi)


# https://github.com/geo-fluid-dynamics/phaseflow-fenics
class SolutionFile(df.XDMFFile):
    """
    This class extends `df.XDMFFile` with some minor changes for convenience.
    """

    def __init__(self, mpicomm, filepath):
        df.XDMFFile.__init__(self, mpicomm, filepath)

        self.parameters["functions_share_mesh"] = True
        self.parameters["rewrite_function_mesh"] = False
        self.parameters["flush_output"] = True
        # Mimic the file path attribute from a `file` returned by `open`
        self.path = filepath
