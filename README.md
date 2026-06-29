# Navier-Stokes-Allen-Cahn Framework

Simulation code accompanying the paper. Implements a discontinuous Galerkin (DG) discretisation of a compressible two-phase Navier–Stokes–Allen–Cahn (NSAC) system in FEniCS (legacy dolfin).

## Requirements

- [FEniCS](https://fenicsproject.org/) (legacy dolfin, tested with `quay.io/fenicsproject/stable`)
- Python packages: `scipy`, `termcolor`, `matplotlib`, `pandas`, `h5py`, `sympy`

## Installation via Docker

Build and start the container with the repository mounted:

```bash
docker build -t nsac .
docker run -it --rm -v $(pwd):/home/fenics/shared nsac
```

Inside the container, install the package and set the Python path:

```bash
pip3 install -e /home/fenics/shared/
export PYTHONPATH=/home/fenics/shared:$PYTHONPATH
```

## Repository structure

```
NSAC/
  simulation.py        # Abstract base class NSACSimulation + SolutionFile
  equation_of_state.py # Stiffened-gas EOS
  helpers.py           # MPI-safe print, DG tensor jump operator
tests/
  convergence_1D.py      # Spatial convergence test (MMS, 1-D unit interval)
  time_convergence_1D.py # Temporal convergence test (MMS, 1-D unit interval)
utils/
  mansol.py            # Manufactured solution (sympy → dolfin Expression)
```

## Running the convergence tests

### Spatial convergence

```bash
cd tests
python convergence_1D.py --order 0      # P0 DG
python convergence_1D.py --order 1      # P1 DG
python convergence_1D.py --order 0 1 2  # multiple orders in one run
```

Available orders: `0`, `1`, `2`, `3`.

Results are written to `./conv_test_1DP/P<order>/error.csv` containing the
mesh size, L∞-in-time L²-in-space errors for all six unknowns (ρ, v, φ, μ, τ, σ),
and the estimated order of convergence (EOC).

Solution snapshots (XDMF) are saved to `./conv_test_1DP/P<order>/<N>/solution.xdmf`.
The exact MMS solution on a fine mesh (8192 cells) is written to
`./conv_test_1DP/P<order>/exact_solution.xdmf` for comparison in Paraview.

To run in parallel (example with 4 MPI ranks):

```bash
mpirun -n 4 python convergence_1D.py --order 0
```

### Temporal convergence

```bash
python time_convergence_1D.py
```

## Physical model

The code solves a compressible two-phase flow model coupling the Navier–Stokes equations with the Allen–Cahn phase-field equation:

| Variable | Meaning |
|----------|---------|
| ρ | mixture density |
| v | velocity |
| φ | phase field (0 = vapour, 1 = liquid) |
| μ | chemical potential |
| τ | generalised pressure / specific enthalpy |
| σ | auxiliary gradient variable (σ ≈ ∇φ) |

The equation of state is a stiffened gas for each phase. The DG discretisation uses symmetric interior penalty (SIPG) for the viscous stress and Crank–Nicolson time integration.

## Manufactured solution

Convergence is verified via the method of manufactured solutions (MMS). The manufactured solution is generated symbolically with `sympy` in `utils/mansol.py` and converted to dolfin `Expression` objects. Source terms are added to each equation to make the prescribed solution exact.
