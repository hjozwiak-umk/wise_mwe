"""
WISE Contour Integration Minimal Working Example (MWE)
------------------------------------------------------
Entry point for the matrix-free Weinberg-regularized Iterative Series Expansion
(WISE) framework via complex contour integration.

Supports both Atom-Diatom (``--system co-he``) and Diatom-Diatom
(``--system co-n2``) collision systems via ``wise_scattering.systems``.
"""
import argparse
import time
import numpy as np
from scipy.sparse.linalg import eigs, LinearOperator

from wise_scattering.physics_utilities import init_wigner_symbols
from wise_scattering.systems import add_system_arguments, build_scattering_problem
from wise_scattering.wise_core import (
    apply_K_matvec,
    apply_KH_matvec,
    apply_contour_correction,
    apply_contour_projector,
    compute_U_psi_jit,
)

# NumPy 2.x removed np.trapz in favor of np.trapezoid; support both 1.x and 2.x
_trapezoid = getattr(np, "trapezoid", None) or np.trapz


def main():
    """
    Executes the full contour-projection WISE pipeline.
    
    Steps:
    1. Parse CLI arguments and route to the requested collision system.
    2. Build basis, sparse couplings, and reference Green's functions (via systems.py).
    3. Stage 0: Evaluate the outer contour boundary (largest Weinberg eigenvalue).
    4. Stage 1: Born Series using an origin-centered inner contour.
    5. Stage 2: Divergent Wavefunction Correction (optionally: using a shifted inner contour 
       to safely bypass the singularity at z=1).
    6. Stage 3: S-Matrix column evaluation and unitarity check.
    """
    parser = argparse.ArgumentParser(
        description="WISE Complex Contour Integration Solver (CO+He and CO+N2)."
    )
    add_system_arguments(parser)
    parser.add_argument(
        "--R_in",
        type=float,
        default=0.95,
        help="Inner ring radius for Stage 1 (default: 0.95).",
    )
    parser.add_argument(
        "--N_q_1",
        type=int,
        default=50,
        help="Inner ring quadrature points (default: 50).",
    )
    parser.add_argument(
        "--N_q_outer",
        type=int,
        default=60,
        help="Outer ring quadrature points (default: 60).",
    )
    parser.add_argument(
        "--outer_delta",
        type=float,
        default=1.0,
        help="Safety buffer added to |eta_max| for R_out (default: 1.0).",
    )
    parser.add_argument(
        "--x_c",
        type=float,
        default=0.1,
        help="Stage 2 inner ring center shift (default: 0.1).",
    )
    parser.add_argument(
        "--solver_tol",
        type=float,
        default=1e-5,
        help="Tolerance for BiCGSTAB linear solves at quadrature points (default: 1e-5).",
    )
    parser.add_argument(
        "--max_iter",
        type=int,
        default=1000,
        help="Maximum iterations for Stage 1 Born series (default: 1000).",
    )
    parser.add_argument(
        "--conv_threshold",
        type=float,
        default=1e-6,
        help="Convergence threshold for the regularized wavefunction u_R (default: 1e-6).",
    )
    args = parser.parse_args()

    t_wall_start = time.perf_counter()
    print(f"Starting WISE Contour MWE for system '{args.system}'...")

    # Initialize pywigxjpf tables for 3j, 6j, and 9j symbols
    init_wigner_symbols(max_two_j=1000, wigner_type=9)

    # 1-2. Build the system-specific scattering problem
    problem = build_scattering_problem(args)

    n_channels = problem.n_channels
    grid = problem.grid
    n_points = len(grid)
    sqrt_w = problem.sqrt_w
    prefactor = problem.prefactor
    G_diag = problem.G_diag
    R_ratio = problem.R_ratio
    forward_ratios = problem.forward_ratios
    u_reg_all = problem.u_reg_all
    u_source_symm = problem.u_source_symm
    phase_shifts = problem.phase_shifts
    k_sq_all = problem.k_sq_all
    pot_data = problem.pot_data
    radial_pot = problem.radial_pot
    cent_data = problem.cent_data
    incoming_idx = problem.incoming_idx

    # Contour geometry & solver settings
    max_iter = args.max_iter
    conv_threshold = args.conv_threshold
    solver_tol = args.solver_tol
    outer_delta = args.outer_delta

    N_q_outer = args.N_q_outer
    N_q_1 = args.N_q_1
    R_in_1 = args.R_in

    N_q_2 = args.N_q_1
    x_c_2 = args.x_c
    R_in_2 = R_in_1 + x_c_2

    # Matrix-Free Operator Setup
    size = n_channels * n_points

    def matvec(v):
        return apply_K_matvec(
            v, grid, sqrt_w, prefactor, G_diag, R_ratio, forward_ratios, pot_data, radial_pot, cent_data
        )

    def rmatvec(v):
        return apply_KH_matvec(
            v, grid, sqrt_w, prefactor, G_diag, R_ratio, forward_ratios, pot_data, radial_pot, cent_data
        )

    K_op_shape = (size, size)
    K_op = LinearOperator(K_op_shape, matvec=matvec, rmatvec=rmatvec, dtype=np.complex128)

    print("\n--- Stage 0: Contour Geometry ---")
    t_eig_start = time.perf_counter()
    val_max, _ = eigs(K_op, k=1, which="LM")
    eta_max = np.abs(val_max[0])
    R_out = eta_max + outer_delta

    print(f"Found eta_max = {eta_max:.4f}, N_q_outer = {N_q_outer}")
    print(f"Stage 1 Bounds: R_in = {R_in_1:.3f}, R_out = {R_out:.3f} (N_q = {N_q_1})")
    print(f"Stage 2 Bounds: R_in = {R_in_2:.3f}, R_out = {R_out:.3f} (N_q = {N_q_2}, x_c_in = {x_c_2})")

    print("\n--- Stage 1: Regularized Born Series ---")
    u_R = u_source_symm.copy()
    converged = False
    total_inner_iters = 0
    
    for it in range(max_iter):
        u_R_old = u_R.copy()

        # 1. Evaluate contour integral for projector P_D acting on u_R_old
        P_D_y, inner_iters = apply_contour_projector(
            u_R_old, K_op_shape, R_out, R_in_1, N_q_outer, N_q_1,
            grid, sqrt_w, prefactor, G_diag, R_ratio, forward_ratios, pot_data, radial_pot, cent_data,
            tol=solver_tol,
        )
        total_inner_iters += inner_iters

        # 2. Define the regularized kernel: K_R = K - K * P_D
        u_diff = u_R_old - P_D_y
        K_R_y = matvec(u_diff)

        # 3. Update regularized wavefunction
        u_R = u_source_symm + K_R_y

        delta_u = np.max(np.abs(u_R - u_R_old))
        print(f"Iter {it + 1:3d} | Delta u_R = {delta_u:.2e} | BiCGSTAB iters this step: {inner_iters}")

        if delta_u < conv_threshold:
            converged = True
            print(f"Born Series converged in {it + 1} iterations.")
            break

        if np.isnan(delta_u) or delta_u > 1e2:
            print(f"\n[ERROR] Regularized Born series diverged (Delta u_R = {delta_u:.2e})! Stopping early.")
            break

    if not converged:
        raise RuntimeError(
            f"Contour Born series FAILED to converge within {it + 1} iterations (last Delta u_R = {delta_u:.2e})."
        )

    print("\n--- Stage 2: Contour Wavefunction Correction ---")
    t_corr_start = time.perf_counter()

    full_correction, stage2_iters = apply_contour_correction(
        u_R, K_op_shape, R_out, R_in_2, N_q_outer, N_q_2,
        grid, sqrt_w, prefactor, G_diag, R_ratio, forward_ratios, pot_data, radial_pot, cent_data,
        tol=solver_tol, x_c_in=x_c_2,
    )

    psi_final_symm = u_R + full_correction
    print(f"Correction computed in {time.perf_counter() - t_corr_start:.2f} s | BiCGSTAB iters: {stage2_iters}")

    psi_phys_flat = psi_final_symm / np.repeat(sqrt_w, n_channels)
    psi_phys = psi_phys_flat.reshape((n_points, n_channels)).T

    print("\n--- Stage 3: S-Matrix Extraction ---")
    U_psi = compute_U_psi_jit(psi_phys, grid, prefactor, pot_data, radial_pot, cent_data)
    S_final = np.zeros(n_channels, dtype=np.complex128)

    for j in range(n_channels):
        if k_sq_all[j] <= 0:
            continue
        integrand = u_reg_all[j, :] * U_psi[j, :]
        integral = _trapezoid(integrand, grid)
        delta_ij = 1.0 if j == incoming_idx else 0.0
        norm = (np.sqrt(k_sq_all[incoming_idx]) * np.sqrt(k_sq_all[j])) ** (-0.5)
        phase_factor = np.exp(1j * (phase_shifts[incoming_idx] + phase_shifts[j]))
        S_final[j] = phase_factor * (delta_ij - 2j * norm * integral)

    t_total_end = time.perf_counter()
    print("\n--- Process Completed ---")
    print(f"System: {problem.system_label}")
    print(f"Total solver time:      {t_total_end - t_eig_start:.2f} s")
    print(f"Total wall time:        {t_total_end - t_wall_start:.2f} s")
    print(f"Total BiCGSTAB linear solver iterations: {total_inner_iters}")
    print("\nFinal S-matrix probabilities (S_ij):")
    total_prob = 0.0
    for j in range(n_channels):
        if k_sq_all[j] > 0:
            val = S_final[j]
            prob = np.abs(val) ** 2
            total_prob += prob
            print(
                f"  S({incoming_idx},{j}) {problem.channel_labels[j]:<28s} = "
                f"{val.real: .6f} + i{val.imag: .6f}  |  P = {prob:.6f}"
            )
    print(f"\nTotal open-channel probability: {total_prob:.6f} (|sum(P) - 1| = {abs(total_prob - 1.0):.2e})")


if __name__ == "__main__":
    main()