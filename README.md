[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.19395019.svg)](https://doi.org/10.5281/zenodo.19395019)

# WISE Scattering: Minimal Working Example

This repository contains standalone Minimal Working Examples (MWEs) of the **WISE (Weinberg-regularized Iterative Series Expansion)** algorithm for quantum scattering, as described in [the WISE manuscript](https://arxiv.org/abs/2601.01159).
It implements the algorithm for two space-fixed collision systems:

* **Atom–Diatom (`--system co-he`):** rigid rotor + atom scattering ($\text{CO} + \text{He}$).
* **Diatom–Diatom (`--system co-n2`):** rigid rotor + rigid rotor scattering ($\text{CO} + \text{ortho-N}_2$).

**Note:** These are pedagogical, stripped-down implementations designed specifically to reproduce the S-matrix column calculations and algorithmic scaling discussed in the manuscript. The complete, generalized, multi-system orchestration framework used for production calculations will be published in a separate software release.

## Implementations
This repository provides two mathematical formulations of the WISE solver:

1. **Arnoldi Subspace Projection (`run_wise_arnoldi`):** Computes the divergent Weinberg eigenvalues using an iterative Arnoldi solver (ARPACK) and projects them out via a biorthogonal Schmidt process [Eqs. (16)–(21) in the manuscript].
2. **Matrix-Free Contour Integration (`run_wise_contour`):** Evaluates the regularized Born series and divergent wavefunction correction via complex contour integration [Eqs. (26)–(28) in the manuscript].

## Repository structure
* `src/wise_scattering/run_wise_arnoldi.py`: Main entry point for the Arnoldi-based projection solver.
* `src/wise_scattering/run_wise_contour.py`: Main entry point for the contour integration solver.
* `src/wise_scattering/systems.py`: System definitions and router (`co-he` and `co-n2`), assembling a system-agnostic `ScatteringProblem` consumed by both solvers.
* `src/wise_scattering/wise_core.py`: JIT-compiled, system-agnostic matrix-vector operations (**K**, **K†**, Schmidt projection, and contour operators).
* `src/wise_scattering/propagator.py`: Fast 1D Renormalized Numerov propagator for reference Green's function generation.
* `src/wise_scattering/asymptotics.py`: Boundary condition matching and Green's function normalization.
* `src/wise_scattering/physics_utilities.py`: Channel generation, radial potential loaders, non-uniform grid subsampling, and angular momentum coupling (Wigner 3-j, 6-j, and 9-j symbols) for both Atom–Diatom and Diatom–Diatom systems.
* `CO-He-coupling-terms.dat`: Tabulated Legendre expansion coefficients for the $\text{CO}$–$\text{He}$ interaction potential.
* `CO-N2-coupling-terms.dat`: Tabulated bispherical radial coupling terms $A_{\lambda_1,\lambda_2,\lambda_{12}}(R)$ for the $\text{CO}$–$\text{N}_2$ interaction potential.

## Installation

This package requires Python 3.10+ and relies strictly on core scientific libraries (`numpy`, `scipy`, `numba`, and `pywigxjpf`).

It is highly recommended to install the package in an isolated virtual environment to ensure exact dependency matching for the Numba JIT compiler.

```bash
# 1. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate  # On Windows use: .venv\Scripts\activate

# 2. Install the package and its exact dependencies
pip install -e .
```

## Usage

Once installed, the package registers two console scripts: `run_wise_arnoldi` and `run_wise_contour`. Both require explicitly selecting the collision system via `--system {co-he,co-n2}`. Run commands from the repository root directory (where the `.dat` potential files are located).

### 1. Arnoldi projection

#### CO + He (Atom–Diatom)
```bash
run_wise_arnoldi --system co-he
```

Expected output:
```plaintext
Starting WISE Arnoldi MWE for system 'co-he'...
Setting up CO+He (Atom-Diatom) scattering: E_col=8.84506 cm^-1, J=0, parity=+1, j_max=6, grid=[3.0, 20.0] a0 (dr=0.01)
Total channels (open + closed): 7
Target incoming channel (j=0, l=0) mapped to index: 0
Computing reference Green's functions...
Reference Green's functions computed in 0.10 s.
Using uniform dense grid (1701 points per channel).
Searching for 20 largest eigenvalues using ARPACK...
Eigenspace computed in 2.03 seconds.
  Eigenvalue 0: |eta| = 2.864496, eta = -2.819170e+00-5.075597e-01j
  ...
  Eigenvalue 19: |eta| = 0.811541, eta = -8.115319e-01-3.847246e-03j
Found 17 divergent Weinberg eigenvalues with |eta| >= 0.95.
Launching regularized iterative series with physical S-matrix convergence...
S-matrix converged within 1.00e-06 in 89 iterations.

--- Schmidt Process Completed ---
System: CO+He (Atom-Diatom)
Eigenspace time:        2.03 s
Born series time:       0.74 s
Total solver time:      2.76 s
Total wall time:        3.30 s

Final S-matrix probabilities (S_ij):
  S(0,0) (j=0, l=0)                   =  0.020873 + i 0.209299  |  P = 0.044242
  S(0,1) (j=1, l=1)                   = -0.569068 + i 0.794968  |  P = 0.955812

Total open-channel probability: 1.000053 (|sum(P) - 1| = 5.34e-05)
```

#### CO + N₂ (Diatom–Diatom)
```bash
run_wise_arnoldi --system co-n2
```

Expected output:
```plaintext
Starting WISE Arnoldi MWE for system 'co-n2'...
Setting up CO+N2 (Diatom-Diatom) scattering: E_col=6.0 cm^-1, J=0, parity=+1, j1=[0..1:1], j2=[0..2:2], grid=[4.25, 20.05] a0 (dr=0.01)
Total channels (open + closed): 5
Target incoming channel (j1=0, j2=0, j12=0, l=0) mapped to index: 0
Computing reference Green's functions...
Reference Green's functions computed in 0.14 s.
Using uniform dense grid (1581 points per channel).
Searching for 30 largest eigenvalues using ARPACK...
Eigenspace computed in 2.18 seconds.
  Eigenvalue 0: |eta| = 3.508784, eta = -3.080217e+00-1.680426e+00j
  ...
  ... (10 more eigenvalues computed, smallest |eta| = 0.666340)
Found 12 divergent Weinberg eigenvalues with |eta| >= 0.95.
Launching regularized iterative series with physical S-matrix convergence...
S-matrix converged within 1.00e-06 in 88 iterations.

--- Schmidt Process Completed ---
System: CO+N2 (Diatom-Diatom)
Eigenspace time:        2.18 s
Born series time:       0.75 s
Total solver time:      2.92 s
Total wall time:        3.57 s

Final S-matrix probabilities (S_ij):
  S(0,0) (j1=0, j2=0, j12=0, l=0)     = -0.536432 + i-0.415221  |  P = 0.460168
  S(0,1) (j1=1, j2=0, j12=1, l=1)     =  0.640133 + i 0.365102  |  P = 0.543070

Total open-channel probability: 1.003237 (|sum(P) - 1| = 3.24e-03)
```

### 2. Contour integration

Run the matrix-free contour integration pipeline for either system (both presets converge out of the box with default parameters):

```bash
run_wise_contour --system co-he
run_wise_contour --system co-n2
```

Expected output (`--system co-he`):
```plaintext
Starting WISE Contour MWE for system 'co-he'...
Setting up CO+He (Atom-Diatom) scattering: E_col=8.84506 cm^-1, J=0, parity=+1, j_max=6, grid=[3.0, 20.0] a0 (dr=0.01)
Total channels (open + closed): 7
Target incoming channel (j=0, l=0) mapped to index: 0
Computing reference Green's functions...
Reference Green's functions computed in 0.10 s.
Using uniform dense grid (1701 points per channel).

--- Stage 0: Contour Geometry ---
Found eta_max = 2.8645, N_q_outer = 60
Stage 1 Bounds: R_in = 0.950, R_out = 3.864 (N_q = 50)
Stage 2 Bounds: R_in = 1.050, R_out = 3.864 (N_q = 50, x_c_in = 0.1)

--- Stage 1: Regularized Born Series ---
Iter   1 | Delta u_R = 2.29e-02 | BiCGSTAB iters this step: 1138
...
Born Series converged in 60 iterations.

--- Stage 2: Contour Wavefunction Correction ---
Correction computed in 0.89 s | BiCGSTAB iters: 1056

--- Stage 3: S-Matrix Extraction ---

--- Process Completed ---
System: CO+He (Atom-Diatom)
Total solver time:      61.73 s
Total wall time:        62.26 s
Total BiCGSTAB linear solver iterations: 69816

Final S-matrix probabilities (S_ij):
  S(0,0) (j=0, l=0)                   =  0.021080 + i 0.210287  |  P = 0.044665
  S(0,1) (j=1, l=1)                   = -0.568221 + i 0.795156  |  P = 0.955148

Total open-channel probability: 0.999813 (|sum(P) - 1| = 1.87e-04)
```

Expected output (`--system co-n2`):
```plaintext
Starting WISE Contour MWE for system 'co-n2'...
Setting up CO+N2 (Diatom-Diatom) scattering: E_col=6.0 cm^-1, J=0, parity=+1, j1=[0..1:1], j2=[0..2:2], grid=[4.25, 20.05] a0 (dr=0.01)
Total channels (open + closed): 5
Target incoming channel (j1=0, j2=0, j12=0, l=0) mapped to index: 0
Computing reference Green's functions...
Reference Green's functions computed in 0.15 s.
Using uniform dense grid (1581 points per channel).

--- Stage 0: Contour Geometry ---
Found eta_max = 3.5088, N_q_outer = 60
Stage 1 Bounds: R_in = 0.950, R_out = 4.509 (N_q = 50)
Stage 2 Bounds: R_in = 1.050, R_out = 4.509 (N_q = 50, x_c_in = 0.1)

--- Stage 1: Regularized Born Series ---
Iter   1 | Delta u_R = 5.80e-02 | BiCGSTAB iters this step: 1779
...
Born Series converged in 138 iterations.

--- Stage 2: Contour Wavefunction Correction ---
Correction computed in 1.34 s | BiCGSTAB iters: 1567

--- Stage 3: S-Matrix Extraction ---

--- Process Completed ---
System: CO+N2 (Diatom-Diatom)
Total solver time:      299.54 s
Total wall time:        300.23 s
Total BiCGSTAB linear solver iterations: 241066

Final S-matrix probabilities (S_ij):
  S(0,0) (j1=0, j2=0, j12=0, l=0)     = -0.600019 + i-0.347618  |  P = 0.480860
  S(0,1) (j1=1, j2=0, j12=1, l=1)     =  0.653051 + i 0.386264  |  P = 0.575675

Total open-channel probability: 1.056536 (|sum(P) - 1| = 5.65e-02)
```

## Configuration & Tunability

**Note on System Presets:** Both presets default to a **uniform dense radial grid (`--step_multiplier 1`)** to identically match the reference production grids:
* **`co-he` preset:** Corresponds to **Figure 4** in the manuscript ($E_{\text{col}} = 8.84506\text{ cm}^{-1}$, i.e., $5\text{ cm}^{-1}$ kinetic energy above the $j=1$ threshold, $J=0$, $j_{\max}=6$, uniform radial grid $r \in [3.0, 20.0]\text{ a}_0$ with $\Delta r = 0.01\text{ a}_0$, 7 channels: 2 open + 5 closed).
* **`co-n2` preset:** Space-fixed $\text{CO} + \text{ortho-N}_2$ collision ($E_{\text{col}} = 6.0\text{ cm}^{-1}$, $J=0$, $P=+1$, $j_1 \in [0, 1]$ step 1, $j_2 \in [0, 2]$ step 2, uniform radial grid $r \in [4.25, 20.05]\text{ a}_0$ with $\Delta r = 0.01\text{ a}_0$, 5 channels: 2 open + 3 closed). Larger production bases (e.g., `--J_tot 5 --E_col 15.0 --j1_max 2 --j2_max 2`, 30 channels) can be run directly with `run_wise_arnoldi --system co-n2`.

**Accelerating Runs with Non-Uniform Outer Grids:** Because the reference single-channel Green's functions are propagated on the full dense grid first, the iterative WISE operator can safely be evaluated on a coarser grid in the long-range tail ($r > r_{\text{switch}}$) without sacrificing short-range accuracy. Increase `--step_multiplier` (and optionally `--r_switch`) to reduce operator size and runtime:

```bash
run_wise_arnoldi --system co-he --r_switch 6.0 --step_multiplier 20
run_wise_arnoldi --system co-n2 --r_switch 10.0 --step_multiplier 15
```

All presets can be overridden from the command line (run `run_wise_arnoldi --help` or `run_wise_contour --help` for the full list):

* **Collision & Basis Options (shared by both entry points):**
  * `--system {co-he,co-n2}` *(required)*: Select Atom–Diatom or Diatom–Diatom system.
  * `--J_tot`, `--E_col`: Total angular momentum and collision energy (in $\text{cm}^{-1}$).
  * `--j_max` (`co-he`) or `--j1_max`, `--j2_max`, `--j2_step` (`co-n2`): Rotational basis truncation.
  * `--r_min`, `--r_max`, `--step`, `--r_switch`, `--step_multiplier`: Radial grid and non-uniform subsampling controls.
* **Arnoldi-Specific Options (`run_wise_arnoldi`):**
  * `--conv_radius`: Eigenvalue magnitude cutoff for the Schmidt projection (default `0.95`).
  * `--n_eigs`: Fixed number of eigenvalues requested from ARPACK (default: adaptive expansion until $|\eta|_{\min} < \text{conv\_radius}$).
* **Contour-Specific Options (`run_wise_contour`):**
  * `--R_in`, `--x_c`, `--outer_delta`: Inner/outer integration ring geometry [Eqs. (27)–(28)].
  * `--N_q_1`, `--N_q_outer`: Quadrature point counts on the inner and outer rings.
  * `--solver_tol`: Convergence tolerance for the internal BiCGSTAB linear solves.

## Funding

This work was supported by the National Science Centre in Poland through Project No. 2024/53/N/ST2/02090 and by the NSF CAREER award No. PHY-2045681.
