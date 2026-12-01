"""
WISE Arnoldi Subspace Projection Minimal Working Example (MWE)
--------------------------------------------------------------
Entry point for the matrix-free Weinberg-regularized Iterative Series Expansion
(WISE) framework using Arnoldi (ARPACK) eigenspace projection and the
biorthogonal Schmidt process.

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
    apply_K_P,
    compute_U_psi_jit,
)

# NumPy 2.x removed np.trapz in favor of np.trapezoid; support both 1.x and 2.x
_trapezoid = getattr(np, "trapezoid", None) or np.trapz


def main():
    """
    Executes the full Arnoldi-based WISE scattering pipeline.

    Steps:
    1. Parse CLI arguments and route to the requested collision system.
    2. Build basis, sparse couplings, and reference Green's functions (via systems.py).
    3. Construct the matrix-free Weinberg kernel operator K and its adjoint K†.
    4. Compute the largest Weinberg eigenvalues via ARPACK and build the biorthogonal
       divergent-subspace projector.
    5. Run the regularized Born series until S-matrix convergence.
    6. Print the converged S-matrix column and unitarity diagnostic.
    """
    parser = argparse.ArgumentParser(
        description="WISE Arnoldi Subspace Projection Solver (CO+He and CO+N2)."
    )
    add_system_arguments(parser)
    parser.add_argument(
        "--n_eigs",
        type=int,
        default=None,
        help="Fixed number of ARPACK eigenvalues to compute (default: adaptive expansion).",
    )
    parser.add_argument(
        "--conv_radius",
        type=float,
        default=0.95,
        help="Weinberg eigenvalue magnitude cutoff for divergent modes (default: 0.95).",
    )
    parser.add_argument(
        "--max_iter",
        type=int,
        default=1000,
        help="Maximum regularized Born iterations (default: 1000).",
    )
    parser.add_argument(
        "--conv_threshold",
        type=float,
        default=1e-6,
        help="S-matrix convergence threshold (default: 1e-6).",
    )
    args = parser.parse_args()

    t_wall_start = time.perf_counter()
    print(f"Starting WISE Arnoldi MWE for system '{args.system}'...")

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

    conv_radius = args.conv_radius
    max_iter = args.max_iter
    conv_threshold = args.conv_threshold

    # 3. Matrix-Free Operator Setup
    size = n_channels * n_points

    def matvec(v):
        return apply_K_matvec(
            v, grid, sqrt_w, prefactor, G_diag, R_ratio, forward_ratios, pot_data, radial_pot, cent_data
        )

    def rmatvec(v):
        return apply_KH_matvec(
            v, grid, sqrt_w, prefactor, G_diag, R_ratio, forward_ratios, pot_data, radial_pot, cent_data
        )

    K_op = LinearOperator((size, size), matvec=matvec, rmatvec=rmatvec, dtype=np.complex128)

    # 4. Arnoldi Eigensolver: adaptively find all eigenvalues with |eta| >= conv_radius
    current_k = (
        args.n_eigs
        if args.n_eigs is not None
        else min(size - 2, problem.initial_arnoldi_k)
    )
    t_eigs_total = 0.0
    while True:
        current_k = min(current_k, size - 2)
        print(f"Searching for {current_k} largest eigenvalues using ARPACK...")
        t0 = time.perf_counter()
        eigvals, right_vecs = eigs(K_op, k=current_k, which="LM")
        left_eigvals_conj, left_vecs_conj = eigs(K_op.H, k=current_k, which="LM")
        t1 = time.perf_counter()
        t_eigs_total += t1 - t0
        print(f"Eigenspace computed in {t1 - t0:.2f} seconds.")

        min_abs = np.min(np.abs(eigvals))
        if args.n_eigs is None and min_abs >= conv_radius and current_k < (size - 2):
            next_k = min(size - 2, current_k + 20)
            print(
                f"  -> Smallest |eta| = {min_abs:.4f} >= {conv_radius}. "
                f"Expanding search space ({current_k} -> {next_k})..."
            )
            current_k = next_k
        else:
            break

    # Sort eigenvalues by descending magnitude for readable display
    display_order = np.argsort(-np.abs(eigvals))
    n_display = min(20, len(eigvals))
    for rank in range(n_display):
        val = eigvals[display_order[rank]]
        print(f"  Eigenvalue {rank}: |eta| = {np.abs(val):.6f}, eta = {val:.6e}")
    if len(eigvals) > n_display:
        print(
            f"  ... ({len(eigvals) - n_display} more eigenvalues computed, "
            f"smallest |eta| = {np.min(np.abs(eigvals)):.6f})"
        )

    # Filter for divergent eigenvalues
    bad_indices = np.where(np.abs(eigvals) >= conv_radius)[0]
    n_D = len(bad_indices)
    print(f"Found {n_D} divergent Weinberg eigenvalues with |eta| >= {conv_radius}.")

    if n_D > 0:
        matched_eigvals = eigvals[bad_indices]
        u_T = right_vecs[:, bad_indices].T

        # Match left eigenvectors by minimum distance to complex conjugate
        match_idx = [np.argmin(np.abs(left_eigvals_conj - np.conj(ev))) for ev in matched_eigvals]
        v_vecs = np.conj(left_vecs_conj[:, match_idx])

        # Enforce biorthogonality: M_ij = <v_i | u_j>
        overlap_matrix = np.matmul(v_vecs.T.conj(), right_vecs[:, bad_indices])
        inverse_overlap = np.linalg.inv(overlap_matrix)
        v_T = np.ascontiguousarray((v_vecs @ inverse_overlap.conj().T).T)
    else:
        matched_eigvals, u_T, v_T = [], [], []

    # 5. Regularized Born Series with Physical S-Matrix Convergence
    print("Launching regularized iterative series with physical S-matrix convergence...")

    u_R = u_source_symm.copy()
    converged = False
    S_old = None

    t0 = time.perf_counter()
    for it in range(max_iter):
        u_R_old = u_R.copy()

        # Apply kernel K and subtract divergent-subspace projection K_D
        K_y = matvec(u_R_old)
        if n_D > 0:
            K_D_y = apply_K_P(u_R_old, matched_eigvals, u_T, v_T)
            u_R = u_source_symm + K_y - K_D_y
        else:
            u_R = u_source_symm + K_y

        # Reconstruct full physical wavefunction
        psi_current_symm = u_R.copy()
        if n_D > 0:
            for alpha in range(n_D):
                overlap = np.vdot(v_T[alpha], np.ascontiguousarray(u_R))
                c_alpha = overlap / (1.0 - matched_eigvals[alpha])
                psi_current_symm += c_alpha * matched_eigvals[alpha] * u_T[alpha]

        psi_phys_flat = psi_current_symm / np.repeat(sqrt_w, n_channels)
        psi_phys = psi_phys_flat.reshape((n_points, n_channels)).T

        # Compute S-Matrix column
        U_psi = compute_U_psi_jit(psi_phys, grid, prefactor, pot_data, radial_pot, cent_data)
        S_current = np.zeros(n_channels, dtype=np.complex128)

        for j in range(n_channels):
            if k_sq_all[j] <= 0:
                continue

            integrand = u_reg_all[j, :] * U_psi[j, :]
            integral = _trapezoid(integrand, grid)
            delta_ij = 1.0 if j == incoming_idx else 0.0

            norm = (np.sqrt(k_sq_all[incoming_idx]) * np.sqrt(k_sq_all[j])) ** (-0.5)
            phase_factor = np.exp(1j * (phase_shifts[incoming_idx] + phase_shifts[j]))
            S_current[j] = phase_factor * (delta_ij - 2j * norm * integral)

        if S_old is not None:
            delta_S = np.max(np.abs(S_current[k_sq_all > 0] - S_old[k_sq_all > 0]))
            if delta_S < conv_threshold:
                converged = True
                S_old = S_current
                print(f"S-matrix converged within {conv_threshold:.2e} in {it + 1} iterations.")
                break

        S_old = S_current

    t_born_total = time.perf_counter() - t0
    t_wall_total = time.perf_counter() - t_wall_start
    if not converged:
        print(f"Warning: Reached max_iter ({max_iter}) without full convergence.")

    # 6. Final Output
    print("\n--- Schmidt Process Completed ---")
    print(f"System: {problem.system_label}")
    print(f"Eigenspace time:        {t_eigs_total:.2f} s")
    print(f"Born series time:       {t_born_total:.2f} s")
    print(f"Total solver time:      {t_eigs_total + t_born_total:.2f} s")
    print(f"Total wall time:        {t_wall_total:.2f} s")
    print("\nFinal S-matrix probabilities (S_ij):")
    total_prob = 0.0
    for j in range(n_channels):
        if k_sq_all[j] > 0:
            val = S_old[j]
            prob = np.abs(val) ** 2
            total_prob += prob
            print(
                f"  S({incoming_idx},{j}) {problem.channel_labels[j]:<28s} = "
                f"{val.real: .6f} + i{val.imag: .6f}  |  P = {prob:.6f}"
            )
    print(f"\nTotal open-channel probability: {total_prob:.6f} (|sum(P) - 1| = {abs(total_prob - 1.0):.2e})")


if __name__ == "__main__":
    main()