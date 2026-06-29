"""
Convergence test
"""

import argparse

import dolfin as df
import h5py
import numpy as np
import pandas as pd
from termcolor import colored

import NSAC
import utils.mansol as mansol
from NSAC.helpers import print_once
from NSAC.simulation import SolutionFile


class convergence_test(NSAC.simulation.NSAC_simulation):
    def __init__(self):
        NSAC.simulation.NSAC_simulation.__init__(self)

        df.set_log_level(30)

        df.parameters["form_compiler"]["quadrature_degree"] = 20

        self.write_checkpoints = False
        self.project_to_cg = False

        self.output_dir = "./delete_me/"

        self.dim = 1
        self.dt = 1.0e-6  # initial time step
        self.dt_analyze = 1.0e-2  # generate output files
        self.dt_max = self.dt
        self.dt_min = self.dt
        self.T = 0.03  # end time
        self.gamma = 1.0e-3  # capillary parameter
        self.Aconst = 100
        self.viscosity_L = 1.0e-3
        self.viscosity_V = 1.0e-3
        self.mobil = 1.0

        class DirichletBoundary(df.SubDomain):
            def inside(self, x, on_boundary):
                return df.near(x[0] * (1.0 - x[0]), 0)

        self.wall = DirichletBoundary()

    def equation_of_state(self):
        # EOS
        pLa = 1.5
        pLb = np.log(2)
        pLc = 0.0
        pVa = 1.0
        pVb = 0.0
        pVc = 0.5

        return NSAC.equation_of_state.stiffened_gas(pLa, pLb, pLc, pVa, pVb, pVc)

    def mesh(self):
        self._mesh = df.UnitIntervalMesh(16)
        self.dx = df.Measure("dx", domain=self._mesh)
        self.ds = df.Measure("ds", domain=self._mesh)
        self.dS = df.Measure("dS", domain=self._mesh)

    def get_manufactured_sol(self):
        params = mansol.Params()
        params.EOS = self.equation_of_state()
        params.viscosity_L = self.viscosity_L
        params.viscosity_V = self.viscosity_V
        params.gamma = self.gamma
        params.Aconst = self.Aconst
        params.mobil = self.mobil
        params.element = self._element.sub_elements()[1].reconstruct(
            degree=self.order + 20
        )

        return mansol.NSAC_mansol(
            params, degree=self.order + 20, domain=self._mesh, t=0.0
        )

    def time_update(self):
        self.source1.t = self.t - 0.5 * self.dt
        self.source2.t = self.t - 0.5 * self.dt
        self.source3.t = self.t - 0.5 * self.dt
        self.rho_exact.t = self.t
        self.v_exact.t = self.t
        self.phi_exact.t = self.t
        self.mu_exact.t = self.t
        self.tau_exact.t = self.t
        self.sigma_exact.t = self.t

        self.rho_exact0.t = self.t - self.dt
        self.v_exact0.t = self.t - self.dt
        self.phi_exact0.t = self.t - self.dt
        self.mu_exact0.t = self.t - self.dt
        self.tau_exact0.t = self.t - self.dt
        self.sigma_exact0.t = self.t - self.dt

        self.rho_exact_mid = 0.5 * (self.rho_exact + self.rho_exact0)
        self.v_exact_mid = 0.5 * (self.v_exact + self.v_exact0)
        self.phi_exact_mid = 0.5 * (self.phi_exact + self.phi_exact0)
        self.mu_exact_mid = 0.5 * (self.mu_exact + self.mu_exact0)
        self.tau_exact_mid = 0.5 * (self.tau_exact + self.tau_exact0)
        self.sigma_exact_mid = 0.5 * (self.sigma_exact + self.sigma_exact0)

    def setup_errorcomputation(self):
        self.compare_mesh = self._mesh

        self.error_rho = 0.0
        self.error_v = 0.0
        self.error_phi = 0.0
        self.error_mu = 0.0
        self.error_tau = 0.0
        self.error_sigma = 0.0

    def write_exactsolution(self, solutionfile):
        plot_mesh = df.UnitIntervalMesh(8192)
        ME_plot = df.FunctionSpace(plot_mesh, self._element)
        self.exact_solution = df.Function(ME_plot)
        self.sources = df.Function(ME_plot)

        for t in np.append(np.arange(0.0, self.T, self.dt_analyze), self.T):
            print_once("writing exact solution, t= ", t)
            self.rho_exact.t = t
            self.v_exact.t = t
            self.phi_exact.t = t
            self.mu_exact.t = t
            self.tau_exact.t = t
            self.sigma_exact.t = t
            self.source1.t = t
            self.source2.t = t
            self.source3.t = t

            df.assign(
                self.exact_solution.sub(0),
                df.interpolate(self.rho_exact, ME_plot.sub(0).collapse()),
            )
            df.assign(
                self.exact_solution.sub(1),
                df.interpolate(self.v_exact, ME_plot.sub(1).collapse()),
            )
            df.assign(
                self.exact_solution.sub(2),
                df.interpolate(self.phi_exact, ME_plot.sub(2).collapse()),
            )
            df.assign(
                self.exact_solution.sub(3),
                df.interpolate(self.mu_exact, ME_plot.sub(3).collapse()),
            )
            df.assign(
                self.exact_solution.sub(4),
                df.interpolate(self.tau_exact, ME_plot.sub(4).collapse()),
            )
            df.assign(
                self.exact_solution.sub(5),
                df.interpolate(self.sigma_exact, ME_plot.sub(5).collapse()),
            )
            df.assign(
                self.sources.sub(0),
                df.interpolate(self.source1, ME_plot.sub(0).collapse()),
            )
            df.assign(
                self.sources.sub(1),
                df.interpolate(self.source2, ME_plot.sub(1).collapse()),
            )
            df.assign(
                self.sources.sub(2),
                df.interpolate(self.source3, ME_plot.sub(2).collapse()),
            )

            rho_exact, v_exact, phi_exact, mu_exact, tau_exact, sigma_exact = (
                self.exact_solution.split()
            )

            source1, source2, source3, a, b, c = self.sources.split()
            source1.rename("source1", "source1")
            source2.rename("source2", "source2")
            source3.rename("source3", "source3")

            rho_exact.rename("rho_exact", "exact density")
            v_exact.rename("v_exact", "exact velocity")
            phi_exact.rename("phi_exact", "exact phasefield")
            sigma_exact.rename("sigma_exact", "exact phasefield")
            mu_exact.rename("mu_exact", "exact phasefield")
            tau_exact.rename("tau_exact", "exact phasefield")

            for var in [
                rho_exact,
                v_exact,
                phi_exact,
                mu_exact,
                tau_exact,
                sigma_exact,
                source1,
                source2,
                source3,
            ]:
                solutionfile.write(var, t)

    def compute_error(self, deg_rise=5):
        error_rho = df.errornorm(
            self.rho_exact,
            self.solution.sub(0),
            degree_rise=deg_rise,
            mesh=self.compare_mesh,
        )
        error_v = df.errornorm(
            self.v_exact,
            self.solution.sub(1),
            degree_rise=deg_rise,
            mesh=self.compare_mesh,
        )
        error_phi = df.errornorm(
            self.phi_exact,
            self.solution.sub(2),
            degree_rise=deg_rise,
            mesh=self.compare_mesh,
        )
        error_mu = df.errornorm(
            self.mu_exact,
            self.solution.sub(3),
            degree_rise=deg_rise,
            mesh=self.compare_mesh,
        )
        error_tau = df.errornorm(
            self.tau_exact,
            self.solution.sub(4),
            degree_rise=deg_rise,
            mesh=self.compare_mesh,
        )
        error_sigma = df.errornorm(
            self.sigma_exact,
            self.solution.sub(5),
            degree_rise=deg_rise,
            mesh=self.compare_mesh,
        )

        self.error_rho = max(self.error_rho, error_rho)
        self.error_v = max(self.error_v, error_v)
        self.error_phi = max(self.error_phi, error_phi)
        self.error_mu = max(self.error_mu, error_mu)
        self.error_tau = max(self.error_tau, error_tau)
        self.error_sigma = max(self.error_sigma, error_sigma)

    def get_error(self):
        return (
            self.error_rho,
            self.error_v,
            self.error_phi,
            self.error_mu,
            self.error_tau,
            self.error_sigma,
        )

    def write_checkpoint(self):
        """
        Write the checkpoint file (with solution and time).
        """
        filepath = self.output_dir + "/final_checkpoint.h5"

        with df.HDF5File(self._mesh.mpi_comm(), filepath, "w") as h5:
            h5.write(self.solution.function_space().mesh(), "mesh")
            h5.write(self.solution, "solution")

        if df.MPI.rank(df.MPI.comm_world) == 0:
            with h5py.File(filepath, "r+") as h5:
                h5.create_dataset("t", data=self.t)

    def initial_values(self):
        u_init = df.Function(self._function_space)

        df.assign(
            u_init.sub(0),
            df.interpolate(self.rho_exact, self._function_space.sub(0).collapse()),
        )
        df.assign(
            u_init.sub(1),
            df.interpolate(self.v_exact, self._function_space.sub(1).collapse()),
        )
        df.assign(
            u_init.sub(2),
            df.interpolate(self.phi_exact, self._function_space.sub(2).collapse()),
        )
        df.assign(
            u_init.sub(3),
            df.interpolate(self.mu_exact, self._function_space.sub(3).collapse()),
        )
        df.assign(
            u_init.sub(4),
            df.interpolate(self.tau_exact, self._function_space.sub(4).collapse()),
        )
        df.assign(
            u_init.sub(5),
            df.interpolate(self.sigma_exact, self._function_space.sub(5).collapse()),
        )

        return u_init

    def governing_form(self):
        """
        Return governing form for NSAC problem
        """
        # Measures
        dx = self.dx
        ds = self.ds
        dS = self.dS

        # Mesh-related functions
        n = df.FacetNormal(self._mesh)
        h = df.CellDiameter(self._mesh)

        self.DT = df.Constant(self.dt, name="DT")

        rho, v, phi, mu, tau, sigma = df.split(self.solution)
        rho0, v0, phi0, mu0, tau0, sigma0 = df.split(self.solution_prev)

        # Intermediate values
        rho_mid = 0.5 * (rho + rho0)
        v_mid = 0.5 * (v + v0)
        phi_mid = 0.5 * (phi + phi0)
        mu_mid = 0.5 * (mu + mu0)
        tau_mid = 0.5 * (tau + tau0)
        sigma_mid = 0.5 * (sigma + sigma0)

        # Test functions
        (q, w, ch_q, ch_w, mu_q, mu_w) = df.TestFunctions(self._function_space)

        inner = df.inner
        outer = df.outer
        grad = df.grad
        div = df.div
        jump = df.jump
        avg = df.avg
        tensor_jump = NSAC.helpers.tensor_jump

        F1_time = inner(rho - rho0, q) * dx
        F1 = inner(div(rho_mid * v_mid), q) * dx
        F1_fac = -jump(rho_mid * v_mid, n) * avg(q) * dS

        # boundary condition
        F1 = (
            F1
            - (inner(rho_mid * v_mid - self.rho_exact_mid * self.v_exact_mid, n) * q)
            * ds
        )

        if hasattr(self, "source1"):
            F1 = F1 - inner(self.source1, q) * dx

        F2_time = inner(rho_mid * (v - v0), w) * dx
        F2 = (
            inner(
                div(rho_mid * outer(v_mid, v_mid))
                - div(rho_mid * v_mid) * v_mid
                - 0.5 * rho_mid * grad(inner(v_mid, v_mid))
                + rho_mid * grad(tau_mid)
                - mu_mid * grad(phi_mid),
                w,
            )
            * dx
        )

        F2_fac = (
            -(
                inner(jump(tau_mid, n), avg(rho_mid * w))
                - inner(jump(phi_mid, n), avg(mu_mid * w))
            )
            * dS
        )

        # boundary condition
        F2 = (
            F2
            - (
                inner(
                    (tau_mid - self.tau_exact_mid) * n,
                    0.5 * (self.rho_exact_mid + rho_mid) * w,
                )
                - inner(
                    (phi_mid - self.phi_exact_mid) * n,
                    0.5 * (self.mu_exact_mid + mu_mid) * w,
                )
            )
            * ds
        )

        # phase field dependent viscosity parameter
        visco_param = (
            self.h_interpol(phi=phi_mid) * self.viscosity_L
            + (1.0 - self.h_interpol(phi=phi_mid)) * self.viscosity_V
        )

        # Discretization of viscous stress tensor with symmetric interior penalty
        F2_B = (
            inner(visco_param * self.viscous_tensor(v_mid), grad(w)) * dx
            - inner(avg(visco_param * self.viscous_tensor(v_mid)), tensor_jump(w, n))
            * dS
            - inner(avg(visco_param * self.viscous_tensor(w)), tensor_jump(v_mid, n))
            * dS
            + self.alpha / avg(h) * inner(tensor_jump(v_mid, n), tensor_jump(w, n)) * dS
        )
        # boundary condition
        F2_B = (
            F2_B
            - inner(
                visco_param
                * (self.viscous_tensor(v_mid) - self.viscous_tensor(self.v_exact_mid)),
                outer(w, n),
            )
            * ds
            - inner(
                visco_param * self.viscous_tensor(w), outer(v_mid - self.v_exact_mid, n)
            )
            * ds
            + self.alpha
            / h
            * inner(outer(v_mid - self.v_exact_mid, n), outer(w, n))
            * ds
        )

        if hasattr(self, "source2"):
            F2 = F2 - inner(self.source2, w) * dx

        F3_time = inner(phi - phi0, ch_q) * dx
        F3 = (
            inner(inner(grad(phi_mid), v_mid) + self.mobil * mu_mid / rho_mid, ch_q)
            * dx
        )

        F3_fac = -inner(jump(phi_mid, n), avg(ch_q * v_mid)) * dS

        # boundary condition
        F3 = (
            F3
            - inner(
                (phi_mid - self.phi_exact_mid) * n,
                ch_q * 0.5 * (self.v_exact_mid + v_mid),
            )
            * ds
        )

        if hasattr(self, "source3"):
            F3 = F3 - inner(self.source3, ch_q) * dx

        # Exact reformulation of difference quotient for better conditioning
        dWdc = (
            self.ddouble_well(phi=phi_mid)
            + 1.0 / 24.0 * self.d3double_well(phi=phi_mid) * (phi - phi0) ** 2
        )
        dhdc = (
            self.dh_interpol(phi=phi_mid)
            + 1.0 / 24.0 * self.d3h_interpol(phi=phi_mid) * (phi - phi0) ** 2
        )
        dpsidc = dhdc * (self._EOS.rhof_L(rho_mid) - self._EOS.rhof_V(rho_mid))

        F4 = inner(mu_mid - dWdc - dpsidc + self.gamma * div(sigma_mid), ch_w) * dx

        F4_fac = -self.gamma * inner(jump(sigma_mid, n), avg(ch_w)) * dS

        # boundary condition
        F4 = (
            F4
            - self.gamma
            * inner(inner((sigma_mid - self.sigma_exact_mid), n), ch_w)
            * ds
        )

        # Approximating reformulation of difference quotient for better conditioning
        diff_tol = 5.0e-7
        # Choose approximation if abs(rho-rho0) < diff_tol
        dfL = df.conditional(
            df.le(abs(rho - rho0), diff_tol),
            self._EOS.drhof_L(rho_mid)
            + 1.0 / 24.0 * self._EOS.d3rhof_L(rho_mid) * (rho - rho0) ** 2
            + 1.0 / 1920.0 * self._EOS.d5rhof_L(rho_mid) * (rho - rho0) ** 4,
            (self._EOS.rhof_L(rho) - self._EOS.rhof_L(rho0)) / (rho - rho0),
        )

        dfV = df.conditional(
            df.le(abs(rho - rho0), diff_tol),
            self._EOS.drhof_V(rho_mid)
            + 1.0 / 24.0 * self._EOS.d3rhof_V(rho_mid) * (rho - rho0) ** 2
            + 1.0 / 1920.0 * self._EOS.d5rhof_V(rho_mid) * (rho - rho0) ** 4,
            (self._EOS.rhof_V(rho) - self._EOS.rhof_V(rho0)) / (rho - rho0),
        )

        dpsidrho = (
            self.h_interpol(phi=phi_mid) * dfL
            + (1.0 - self.h_interpol(phi=phi_mid)) * dfV
        )

        F5 = inner(tau_mid - dpsidrho - 0.25 * (inner(v, v) + inner(v0, v0)), mu_q) * dx

        F6 = inner(sigma - grad(phi), mu_w) * dx
        # F6     = inner(sigma ,mu_w) * dx
        F6_fac = inner(jump(phi, n), avg(mu_w)) * dS

        # boundary condition
        F6 = F6 + inner((phi - self.phi_exact) * n, mu_w) * ds

        # stabilization terms
        F1 = F1 + self.alpha1 * (jump(tau_mid) * jump(q)) * dS
        F1 = F1 + self.alpha12 * (tau_mid - self.tau_exact_mid) * q * ds
        F3 = F3 + self.alpha2 * (jump(mu_mid) * jump(ch_q)) * dS
        F3 = F3 + self.alpha22 * (mu_mid - self.mu_exact_mid) * ch_q * ds

        # Combine terms
        F = (
            F1_time
            + F2_time
            + F3_time
            + self.DT * (F1 + F1_fac + F2 + F2_fac + F2_B + F3 + F3_fac)
            + F4
            + F4_fac
            + F5
            + F6
            + F6_fac
        )

        return F

    def boundary_conditions(self):

        self.bcrho = df.DirichletBC(
            self._function_space.sub(0), self.rho_exact, self.wall, "pointwise"
        )
        self.bcv = df.DirichletBC(
            self._function_space.sub(1), self.v_exact, self.wall, "pointwise"
        )
        self.bcphi = df.DirichletBC(
            self._function_space.sub(2), self.phi_exact, self.wall, "pointwise"
        )
        self.bcmu = df.DirichletBC(
            self._function_space.sub(3), self.mu_exact, self.wall, "pointwise"
        )
        self.bctau = df.DirichletBC(
            self._function_space.sub(4), self.tau_exact, self.wall, "pointwise"
        )
        self.bcsigma = df.DirichletBC(
            self._function_space.sub(5), self.sigma_exact, self.wall, "pointwise"
        )

        return [
             self.bcrho,
             self.bcv,
             self.bcphi,
             self.bcmu,
             self.bctau,
             self.bcsigma
        ]

    def element(self):
        """
        Return mixed element.
        """
        D1 = df.FiniteElement("DG", self._mesh.ufl_cell(), self.order)
        VD1 = df.VectorElement("DG", self._mesh.ufl_cell(), self.order)

        return df.MixedElement([D1, VD1, D1, D1, D1, VD1])

    def assign_initial_values(self):
        """
        Set values of all solutions from self.initial_values()
        """
        initial_values = self.initial_values()
        self.solution.assign(initial_values)
        self.solution_prev.assign(initial_values)

    def setup_simulation(self):
        """
        Set up objects to run simulation.
        """
        print_once("Set up simulation...")
        if not hasattr(self, "_mesh"):
            print("calling mesh")
            self.mesh()

        self._element = self.element()

        self._function_space = df.FunctionSpace(self._mesh, self._element)
        self.solution = df.Function(self._function_space)
        self.solution_prev = df.Function(self._function_space)
        self._EOS = self.equation_of_state()
        (
            self.rho_exact,
            self.v_exact,
            self.phi_exact,
            self.mu_exact,
            self.tau_exact,
            self.sigma_exact,
            self.source1,
            self.source2,
            self.source3,
        ) = self.get_manufactured_sol()
        (
            self.rho_exact0,
            self.v_exact0,
            self.phi_exact0,
            self.mu_exact0,
            self.tau_exact0,
            self.sigma_exact0,
            self.source1,
            self.source2,
            self.source3,
        ) = self.get_manufactured_sol()

        self.rho_exact_mid = 0.5 * (self.rho_exact + self.rho_exact0)
        self.v_exact_mid = 0.5 * (self.v_exact + self.v_exact0)
        self.phi_exact_mid = 0.5 * (self.phi_exact + self.phi_exact0)
        self.mu_exact_mid = 0.5 * (self.mu_exact + self.mu_exact0)
        self.tau_exact_mid = 0.5 * (self.tau_exact + self.tau_exact0)
        self.sigma_exact_mid = 0.5 * (self.sigma_exact + self.sigma_exact0)

        self.setup_errorcomputation()
        self.setup_solver()

        if self.restart_file is None:
            self.t = 0.0

        self.DT = df.Constant(self.dt)
        self.dt_max = min(self.dt_max, self.dt_analyze)

    # adapted from https://github.com/geo-fluid-dynamics/phaseflow-fenics
    def write_solution_to_xdmf(self, file):
        """
        Project the (macro-)solution u onto CG space,
        write it at corresponding time to disk.
        This is needed to visualize DG solutions appropriately.
        """
        time = self.t

        plot_mesh = df.UnitIntervalMesh(8192)
        ME_plot = df.FunctionSpace(plot_mesh, self._element)
        u_plot = df.Function(ME_plot)
        u_plot = df.interpolate(self.solution, ME_plot)
        rho, v, phi, mu, tau, sigma = u_plot.split()

        # write unknowns to file
        rho.rename("rho", "density")
        v.rename("v", "velocity")
        phi.rename("phi", "phasefield")
        mu.rename("mu", "dfdc")
        tau.rename("tau", "dfdrho")
        sigma.rename("sigma", "gradc")

        for var in [rho, v, phi, mu, tau, sigma]:
            file.write(var, time)

    def run(self):
        """
        Run the simulation.
        """
        self._rank = df.MPI.rank(df.MPI.comm_world)
        self._comm = df.MPI.comm_world

        simtimer = df.Timer("Simulation time")

        self.setup_simulation()
        self.assign_initial_values()

        solution_file = SolutionFile(self._comm, self.output_dir + "solution.xdmf")
        df.info(colored("Write initial condition", "green"))
        self.write_solution_to_xdmf(file=solution_file)

        # ============================================================================
        #
        #  Time-stepping
        #
        # ============================================================================
        write_to_file = True
        loopvar = 0

        df.info(colored("Start time stepping", "green"))

        while self.t < self.T - 1e-12:
            if self.t > 0.0 and not self.restart_file:
                if np.min(rho.vector().get_local()) < 1.0e-10:
                    df.info(
                        colored(
                            "Vacuum occured. rho_min ={}".format(
                                np.min(rho.vector().get_local())
                            ),
                            "red",
                        )
                    )
                    self._comm.Abort()
                    break

            if self.T - self.t < self.dt * (1.0 + 1.0e-4):
                self.dt = self.T - self.t
                self.DT.assign(self.dt)
                self.t = self.T
            else:
                self.t += self.dt

            loopvar += 1
            self.solution_prev.assign(self.solution)
            self.time_update()
            # ============================================================================
            try:
                self.solve()
                self.DT.assign(self.dt)
            except Exception as e:
                df.info(f"Solver failed at t={self.t:.6e}, dt={self.dt:.2e}: {e}")
                raise

            rho, v, phi, mu, tau, sigma = self.solution.split(deepcopy=True)

            if (
                write_to_file == True
                and loopvar % (int(self.dt_analyze / self.dt)) < 1.0e-8
            ):
                self.write_solution_to_xdmf(file=solution_file)

            self.compute_error(deg_rise=5)

            print_once(
                colored(
                    "Calculation running..."
                    + "%3.2f" % (self.t / self.T * 100)
                    + "%"
                    + ",t = "
                    + "%2.5e" % (self.t)
                    + ",dt = "
                    + "%1.1e" % (self.dt),
                    "green",
                ),
                end="\r",
            )

        self.write_solution_to_xdmf(file=solution_file)
        self.write_checkpoint()

        print_once("\nFinished")
        df.info("Elapsed time:" + str(simtimer.elapsed()[0]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--order",
        type=int,
        nargs="+",
        choices=[0, 1, 2, 3],
        default=[0],
        help="Polynomial order to test.",
    )
    args = parser.parse_args()

    N_BY_ORDER = {
        0: [int(2**n) for n in [4, 5, 6, 7, 8, 9, 10, 11, 12, 13]],
        1: [int(2**n) for n in [4, 5, 6, 7, 8, 9, 9.5, 10, 10.5, 11]],
        2: [int(2**n) for n in [4, 5, 5.5, 6, 6.5, 7, 7.5, 8, 8.5, 9]],
        3: [int(2**n) for n in [3, 4, 5, 6, 7]],
    }

    sim = convergence_test()
    sim.write_checkpoints = False

    for order in args.order:
        sim.order = order

        filename = "./conv_test_1DP/P" + str(sim.order) + "/error.csv"
        cols = [
            "Size",
            "errorRho",
            "errorV",
            "errorPhi",
            "errorMu",
            "errorTau",
            "errorSigma",
        ]
        lst = []

        n_gridpoints = N_BY_ORDER[order]

        for N in n_gridpoints:
            # BEST FOR P0
            if order == 0:
                sim.alpha = 1.0e-3
                sim.alpha1 = 0.0
                sim.alpha2 = 0.0

                sim.alpha12 = 0.0
                sim.alpha22 = 0.0

            # BEST FOR P1
            elif order == 1:
                sim.alpha = 1.7e-3
                sim.alpha1 = 1.0e-2
                sim.alpha2 = 0.0

                sim.alpha12 = 2.0e-2
                sim.alpha22 = 1.0e-5

            # BEST FOR P2
            elif order == 2:
                sim.alpha = 7.0e-3
                sim.alpha1 = 1.0e-3
                sim.alpha2 = 0.0

                sim.alpha12 = 5.0e-2
                sim.alpha22 = 4.0e-5

                if N == 2**9:
                    sim.alpha12 = 1.0
                    sim.alpha22 = 0.0

            # BEST FOR P3
            elif order == 3:
                sim.alpha = 2.0e-2
                sim.alpha1 = 1.0e-1
                sim.alpha2 = 0.0

                sim.alpha12 = 1.0e-2
                sim.alpha22 = 1.0e-3

                if N > 2**6:
                    sim.alpha12 = 5.0e-2
                    sim.alpha22 = 9.0e-5

            if order <= 1:
                sim.dt = 10 ** (np.floor(np.log10(1 / N)))
            else:
                sim.dt = 10 ** (np.floor(np.log10(1 / N**2)))

            sim._mesh = df.UnitIntervalMesh(N)
            sim.dx = df.Measure("dx", domain=sim._mesh)
            sim.ds = df.Measure("ds", domain=sim._mesh)
            sim.dS = df.Measure("dS", domain=sim._mesh)

            sim.output_dir = "./conv_test_1DP/P" + str(sim.order) + "/" + str(N) + "/"
            sim.run()
            error_rho, error_v, error_phi, error_mu, error_tau, error_sigma = (
                sim.get_error()
            )
            lst.append(
                [N, error_rho, error_v, error_phi, error_mu, error_tau, error_sigma]
            )

        data = pd.DataFrame(lst, columns=cols)
        EOC_rho = np.concatenate(
            [
                [0.0],
                np.log(data["errorRho"].values[0:-1] / data["errorRho"].values[1:])
                / np.log(data["Size"].values[1:] / data["Size"].values[0:-1]),
            ]
        )
        EOC_v = np.concatenate(
            [
                [0.0],
                np.log(data["errorV"].values[0:-1] / data["errorV"].values[1:])
                / np.log(data["Size"].values[1:] / data["Size"].values[0:-1]),
            ]
        )
        EOC_phi = np.concatenate(
            [
                [0.0],
                np.log(data["errorPhi"].values[0:-1] / data["errorPhi"].values[1:])
                / np.log(data["Size"].values[1:] / data["Size"].values[0:-1]),
            ]
        )
        EOC_mu = np.concatenate(
            [
                [0.0],
                np.log(data["errorMu"].values[0:-1] / data["errorMu"].values[1:])
                / np.log(data["Size"].values[1:] / data["Size"].values[0:-1]),
            ]
        )
        EOC_tau = np.concatenate(
            [
                [0.0],
                np.log(data["errorTau"].values[0:-1] / data["errorTau"].values[1:])
                / np.log(data["Size"].values[1:] / data["Size"].values[0:-1]),
            ]
        )
        EOC_sigma = np.concatenate(
            [
                [0.0],
                np.log(data["errorSigma"].values[0:-1] / data["errorSigma"].values[1:])
                / np.log(data["Size"].values[1:] / data["Size"].values[0:-1]),
            ]
        )
        data = data.assign(
            EOCrho=EOC_rho,
            EOCv=EOC_v,
            EOCphi=EOC_phi,
            EOCmu=EOC_mu,
            EOCtau=EOC_tau,
            EOCsigma=EOC_sigma,
        )

        data["errorRho"] = data["errorRho"].map("{:,.4e}".format)
        data["errorPhi"] = data["errorPhi"].map("{:,.4e}".format)
        data["errorV"] = data["errorV"].map("{:,.4e}".format)
        data["errorTau"] = data["errorTau"].map("{:,.4e}".format)
        data["errorMu"] = data["errorMu"].map("{:,.4e}".format)
        data["errorSigma"] = data["errorSigma"].map("{:,.4e}".format)

        if sim._rank == 0:
            data.to_csv(filename, sep=",", encoding="utf-8", float_format="%.2f")
            print(
                data[
                    [
                        "Size",
                        "errorRho",
                        "errorV",
                        "errorPhi",
                        "EOCrho",
                        "EOCv",
                        "EOCphi",
                    ]
                ]
            )

        sim.output_dir = "./conv_test_1DP/P" + str(sim.order) + "/"
        exactsolution_file = SolutionFile(
            sim._comm, sim.output_dir + "exact_solution.xdmf"
        )
        sim.write_exactsolution(exactsolution_file)
