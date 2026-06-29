# Navier-Stokes-Allen-Cahn Framework

Simulation code of the paper "An Energy-Stable Discontinuous Galerkin Method
for the Compressible Navier–Stokes–Allen–Cahn
System". 

Implements an energy-stable discontinuous Galerkin (DG) discretisation of a compressible two-phase Navier–Stokes–Allen–Cahn (NSAC) system in FEniCS.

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

## Running the convergence tests

### Spatial convergence

```bash
cd tests
python convergence_1D.py --order 0      # P0 DG
python convergence_1D.py --order 1      # P1 DG
python convergence_1D.py --order 0 1 2  # multiple orders in one run
```

Available orders: `0`, `1`, `2`, `3`.

Results are written to `./conv_test_1DP/P<order>/error.csv`.

To run in parallel (example with 4 MPI ranks):

```bash
mpirun -n 4 python convergence_1D.py --order 0
```

### Temporal convergence

```bash
python time_convergence_1D.py
```