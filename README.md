# TDHCF/MVC SECC — Reproducible Reduced-Model Solver

Research software for a **conditional, homogeneous reduced model**, using a
stationary AdS5 Dirichlet-to-Neumann (DtN) response and backward-Euler
convolution quadrature (CQ). This is not an exact moving-brane Einstein–scalar
solver, an observational fit, or evidence for the TDHCF/MVC hypotheses.

## Quick start

Python 3.11 or 3.12 is recommended. From the repository root:

```bash
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell instead:
# .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pytest
python secc_cq.py --steps 400 --out results
```

The command computes trajectories with 400, 800 and 1600 time steps.
For a faster smoke run use `--steps 80`. Smaller step counts are not a
substitute for convergence studies. No internet access is required after
installing the dependencies. The dependency ranges are compatibility bounds,
not an environment lock; record exact versions for published calculations.

## Outputs

- `trajectory.csv`: finest-grid trajectory, including the scale factor,
  canonical scalar, brane trace, Hubble rate, exchange and normal pressure.
- `distances_dimensionless.csv`: redshift, normalized Hubble rate and
  dimensionless transverse and Hubble distances.
- `report.json`: parameters, residual checks, grid comparisons and limitations.
- `diagnostic.png`: model diagnostics; **not a DESI comparison**.

`Htoday_DM_over_c` means H(today) D_M/c, and similarly for D_H.
The code requires its time interval to bracket a=1 to define present-day
observables. Distances are supplied only over the simulated past interval.
Changing parameters may require changing the integration duration.

## Explicit model conventions

Set H_ref=1 and kappa4^2/3=1. Time is proper time in H_ref units.
The order parameter has fixed phase: Phi=q/sqrt(2), with canonical real q.
The brane trace psi is not given an independent brane kinetic term.
The potential and its portal coefficient are defined here by

```text
V(q,psi) = mq2*q^2/2 + lambda*q^4/4
         + M2*psi^2/2 + g*psi*q^2/2
j = M2*psi + g*q^2/2
Q = j*psidot
```

Do not identify `g` numerically with coefficients in other complex-field
normalizations without converting them. The program checks the sufficient
strict boundedness condition lambda - g^2/(2*M2) > 0, with M2 > 0.
It does not include the additional brane matter scalars or gauge sectors
of a more general project action.

The stationary two-sided Laplace-space response is

```text
nu = sqrt(4 + m5^2 L^2)
Sigma(s) = (2/L) [2 - nu - s L K_(nu-1)(sL)/K_nu(sL)], Re(s)>0
Sigma(0) = (2/L)(2 - nu)
```

With the exp(-i omega t) Fourier convention, use s=0+ - i omega.
The ultraviolet behavior is Sigma(s) = -2s + 3/L + O(1/s).
The massless static response is zero. Scaled modified Bessel functions
are used to avoid exponential underflow in their ratio.

CQ weights are computed from the generating function
Sigma((1-zeta)/dt). They approximate the stationary causal response without
replacing the continuum by four fitted poles. Finite FFT size and finite
time steps still introduce numerical errors.

### Initial history

The bulk trace is static before t=0. Its initial value solves the static
junction for the initial q. CQ acts on psi(t)-psi(0), with the static
response added separately. This is a declared choice of initial bulk state,
not a universal zero-memory condition.

### Conditional cosmological closure

The adopted spatially flat, RS-tuned reduced equations are

```text
sigma = 2/L^2; kappa5^2 = 3L; Lambda5 = -6/L^2
H^2 = rho + rho^2/(2 sigma) + W
qdot = u
udot = -3 H u - (mq2 + g psi) q - lambda q^3
Pn = psidot^2/2 + j^2/8 - m5^2 psi^2/2
Wdot + 4 H W = -kappa5^4 (sigma+rho) Q/18 - 2 kappa5^2 H Pn/3
```

rho includes dust, radiation, a constant vacuum contribution, q kinetic
energy and the complete potential V. Surface energy does not duplicate
bulk kinetic energy. Friedmann is imposed algebraically; the Ward and
Raychaudhuri residuals provide additional discrete checks. Their finite-step
values need not be zero and must be studied under refinement.

The reconstructed effective dark-energy density includes the scalar
surface energy, the high-energy rho^2 correction and W. Its reported
w is a diagnostic of this decomposition, not an independently measured
fluid or proof of a fundamental phantom degree of freedom.

## Scope and limitations

1. A stationary AdS kernel applied to FRW is an approximation. The code
   screens HL, but small HL does not by itself establish an error bound,
   including accumulated long-time memory errors.
2. No independent bulk Einstein solution or moving-boundary DtN is computed.
3. CQ and the implicit evolution are first order. Check discretization,
   initial transients, and memory construction before interpreting results.
4. Homogeneous fixed-phase evolution cannot demonstrate spatial vortex
   nucleation or a nonzero winding number.
5. No ghost-stability proof or guaranteed w=-1 crossing is supplied.
6. No DESI, supernova, BBN or CMB data/likelihood is included. No acoustic
   horizon is predicted. Do not label the output an observational fit.
7. Defaults are illustrative, with small exchange. Tests are numerical
   regression/consistency checks, not a validation of the physical theory.
8. The direct history sum is O(n^2); no runtime or MCMC-throughput guarantee
   is made.

## Tests and GitHub Actions

`python -m pytest` runs kernel asymptotic checks, potential and parameter
checks, and reduced-solver regression checks. Passing tests only supports
those specific assertions, not exactness of the cosmological closure.

The workflow runs on pushes, pull requests and manual dispatch. Tests run
on Python 3.11 and 3.12; a smoke demonstration runs on 3.12 and its outputs
are uploaded as workflow artifacts. Once this repository is pushed to
GitHub, select **Actions → Numerical checks → Run workflow** to run it
manually. This package has not itself created or uploaded a GitHub repository.

## Provenance and reuse

This standalone implementation was prepared from the SECC discussion and
its declared reduced equations. No source PDFs or observational datasets
are redistributed. No software license has been selected: before publishing,
the repository owner should choose a license compatible with authorship
and any applicable third-party obligations. Do not infer a reuse grant
from the absence of a license.
