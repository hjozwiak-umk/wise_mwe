"""
System Definitions and Routing for WISE Scattering MWEs
-------------------------------------------------------
Encapsulates physical constants, basis construction, potential precomputation,
single-channel reference Green's function generation, and optional grid
subsampling for each supported scattering system:

- ``co-he``: Atom-Diatom scattering (CO + He, rigid rotor + atom)
- ``co-n2``: Diatom-Diatom scattering (CO + N2, rigid rotor + rigid rotor)

Both ``run_wise_arnoldi`` and ``run_wise_contour`` route through
``build_scattering_problem`` and operate on the system-agnostic
``ScatteringProblem`` container returned here.
"""
from dataclasses import dataclass
import argparse
import time
import numpy as np

from wise_scattering.asymptotics import (
    get_inward_initial_ratio,
    process_asymptotics_and_greens,
)
from wise_scattering.physics_utilities import (
    compute_atom_diatom_diagonal_potential_jit,
    compute_diatom_diatom_diagonal_potential_jit,
    generate_atom_diatom_channels,
    generate_diatom_diatom_channels,
    load_atom_diatom_radial_potential,
    load_diatom_diatom_radial_potential,
    precompute_atom_diatom_centrifugal_sparsity,
    precompute_atom_diatom_potential_sparsity,
    precompute_diatom_diatom_centrifugal_sparsity,
    precompute_diatom_diatom_potential_sparsity,
    subsample_grid,
)
from wise_scattering.propagator import renormalized_numerov

# Physical unit conversions (NIST CODATA)
ATOMIC_MASS_UNIT_TO_ELECTRON_MASS = 1822.8884862
HARTREE_TO_INVERSE_CM = 2.1947463136314e5

AVAILABLE_SYSTEMS = ("co-he", "co-n2")


@dataclass
class ScatteringProblem:
    """System-agnostic data container consumed by WISE solvers (Arnoldi & Contour)."""

    system_name: str
    system_label: str
    n_channels: int
    channel_labels: list[str]
    incoming_idx: int
    grid: np.ndarray
    sqrt_w: np.ndarray
    prefactor: float
    G_diag: np.ndarray
    R_ratio: np.ndarray
    forward_ratios: np.ndarray
    u_reg_all: np.ndarray
    u_source_symm: np.ndarray
    phase_shifts: np.ndarray
    k_sq_all: np.ndarray
    pot_data: tuple
    radial_pot: np.ndarray
    cent_data: tuple
    initial_arnoldi_k: int


def add_system_arguments(parser: argparse.ArgumentParser) -> None:
    """Registers the required ``--system`` router flag and optional physics/grid overrides."""
    parser.add_argument(
        "--system",
        type=str,
        required=True,
        choices=AVAILABLE_SYSTEMS,
        help="Collision system to simulate: 'co-he' (atom-diatom) or 'co-n2' (diatom-diatom).",
    )
    parser.add_argument(
        "--J_tot",
        type=int,
        default=None,
        help="Total angular momentum J (defaults to system preset: 0 for co-he, 0 for co-n2).",
    )
    parser.add_argument(
        "--E_col",
        type=float,
        default=None,
        help="Collision energy in cm^-1 (defaults to system preset: 8.84506 for co-he, 6.0 for co-n2).",
    )
    parser.add_argument(
        "--j_max",
        type=int,
        default=None,
        help="[co-he] Max CO rotational quantum number j_max (preset: 6).",
    )
    parser.add_argument(
        "--j1_max",
        type=int,
        default=None,
        help="[co-n2] Max CO rotational quantum number j1_max (preset: 1).",
    )
    parser.add_argument(
        "--j2_max",
        type=int,
        default=None,
        help="[co-n2] Max N2 rotational quantum number j2_max (preset: 2).",
    )
    parser.add_argument(
        "--j2_step",
        type=int,
        default=None,
        help="[co-n2] Step for N2 rotational states (preset: 2 for ortho-N2).",
    )
    parser.add_argument(
        "--r_min",
        type=float,
        default=None,
        help="Inner radial grid boundary in Bohr (defaults to system preset).",
    )
    parser.add_argument(
        "--r_max",
        type=float,
        default=None,
        help="Outer radial grid boundary in Bohr (defaults to system preset).",
    )
    parser.add_argument(
        "--step",
        type=float,
        default=None,
        help="Dense radial grid step size in Bohr (defaults to system preset: 0.01).",
    )
    parser.add_argument(
        "--r_switch",
        type=float,
        default=None,
        help="Switching radius for sparse outer grid in Bohr when step_multiplier > 1 (preset: 6.0 for co-he, 10.0 for co-n2).",
    )
    parser.add_argument(
        "--step_multiplier",
        type=int,
        default=None,
        help="Subsampling stride for r > r_switch (default: 1 = uniform dense grid; increase e.g. to 10-20 for faster sparse outer grid).",
    )
    parser.add_argument(
        "--pot_file",
        type=str,
        default=None,
        help="Path to the radial coupling terms .dat file (defaults to system preset).",
    )


def _solve_reference_greens_and_assemble(
    *,
    system_name: str,
    system_label: str,
    channel_l: np.ndarray,
    channel_E: np.ndarray,
    channel_labels: list[str],
    incoming_idx: int,
    E_total: float,
    prefactor: float,
    grid: np.ndarray,
    step: float,
    r_switch: float,
    step_multiplier: int,
    pot_data: tuple,
    cent_data: tuple,
    radial_pot: np.ndarray,
    diag_pot_fn,
    initial_arnoldi_k: int,
) -> ScatteringProblem:
    """
    Shared single-channel Renormalized Numerov propagation, Green's function
    assembly, optional sparse grid subsampling, and source vector construction.
    """
    n_channels = len(channel_l)
    n_points = len(grid)

    print("Computing reference Green's functions...")
    t0 = time.perf_counter()
    G_diag = np.zeros((n_channels, n_points), dtype=np.complex128)
    R_ratio = np.zeros((n_channels, n_points), dtype=np.complex128)
    u_reg_all = np.zeros((n_channels, n_points), dtype=np.complex128)
    phase_shifts = np.zeros(n_channels)
    k_sq_all = np.zeros(n_channels)

    for c in range(n_channels):
        l_c = channel_l[c]
        k_sq = prefactor * (E_total - channel_E[c])
        k_sq_all[c] = k_sq

        V_ii = diag_pot_fn(c)
        W_r = prefactor * V_ii - k_sq + (l_c * (l_c + 1)) / (grid ** 2)

        Q_out = renormalized_numerov(W_r, step, direction=1, initial_ratio=0)
        ratio_inward_start = get_inward_initial_ratio(k_sq, l_c, grid[-1], step)
        Q_in = renormalized_numerov(W_r, step, direction=-1, initial_ratio=ratio_inward_start)

        delta, u_reg_all[c, :], G_diag[c, :] = process_asymptotics_and_greens(
            k_sq, l_c, grid, Q_out, Q_in
        )
        phase_shifts[c] = delta
        R_ratio[c, :] = Q_out + 0.0j

    print(f"Reference Green's functions computed in {time.perf_counter() - t0:.2f} s.")

    if step_multiplier > 1 and r_switch < grid[-1]:
        print(f"Subsampling grid (r > {r_switch} a0, keep every {step_multiplier}th point)...")
        grid, G_diag, R_ratio, u_reg_all, radial_pot, sqrt_w, _ = subsample_grid(
            grid, G_diag, R_ratio, u_reg_all, radial_pot, r_switch, step_multiplier
        )
        n_points = len(grid)
        print(f"Operator size reduced to {n_points} points per channel.")
    else:
        weights = np.ones_like(grid) * step
        weights[0] = weights[-1] = 0.5 * step
        sqrt_w = np.sqrt(weights)
        print(f"Using uniform dense grid ({n_points} points per channel).")

    forward_ratios = np.zeros((n_channels, n_points), dtype=np.complex128)
    forward_ratios[:, 1:] = (G_diag[:, 1:] / G_diag[:, :-1]) * R_ratio[:, 1:]

    u_0 = np.zeros((n_channels, n_points), dtype=np.complex128)
    u_0[incoming_idx, :] = u_reg_all[incoming_idx, :]
    u_source_symm = u_0.T.flatten() * np.repeat(sqrt_w, n_channels)

    return ScatteringProblem(
        system_name=system_name,
        system_label=system_label,
        n_channels=n_channels,
        channel_labels=channel_labels,
        incoming_idx=incoming_idx,
        grid=grid,
        sqrt_w=sqrt_w,
        prefactor=prefactor,
        G_diag=G_diag,
        R_ratio=R_ratio,
        forward_ratios=forward_ratios,
        u_reg_all=u_reg_all,
        u_source_symm=u_source_symm,
        phase_shifts=phase_shifts,
        k_sq_all=k_sq_all,
        pot_data=pot_data,
        radial_pot=radial_pot,
        cent_data=cent_data,
        initial_arnoldi_k=initial_arnoldi_k,
    )


def build_co_he_problem(args: argparse.Namespace) -> ScatteringProblem:
    """
    Constructs the Atom-Diatom scattering problem for CO + He.
    Preset corresponds to Figure 4 in the WISE manuscript.
    """
    # Physical parameters
    mass_co = 28.0101 * ATOMIC_MASS_UNIT_TO_ELECTRON_MASS
    mass_he = 4.002602 * ATOMIC_MASS_UNIT_TO_ELECTRON_MASS
    reduced_mass = (mass_co * mass_he) / (mass_co + mass_he)
    prefactor = 2.0 * reduced_mass
    B_rot = 1.922521 / HARTREE_TO_INVERSE_CM

    # Resolved configuration
    J_tot = 0 if args.J_tot is None else args.J_tot
    E_col_cm1 = 8.84506 if args.E_col is None else args.E_col
    j_max = 6 if args.j_max is None else args.j_max
    lambda_max = 20
    r_min = 3.0 if args.r_min is None else args.r_min
    r_max = 20.0 if args.r_max is None else args.r_max
    step = 0.01 if args.step is None else args.step
    r_switch = 6.0 if args.r_switch is None else args.r_switch
    step_multiplier = 1 if args.step_multiplier is None else args.step_multiplier
    pot_file = "CO-He-coupling-terms.dat" if args.pot_file is None else args.pot_file

    incoming_j = 0
    incoming_l = J_tot
    parity = int((-1) ** (incoming_j + incoming_l))

    grid = np.arange(r_min, r_max + step / 2.0, step)

    print(
        f"Setting up CO+He (Atom-Diatom) scattering: "
        f"E_col={E_col_cm1} cm^-1, J={J_tot}, parity={parity:+d}, j_max={j_max}, "
        f"grid=[{r_min}, {r_max}] a0 (dr={step})"
    )

    channel_j, channel_l, channel_E = generate_atom_diatom_channels(
        total_J=J_tot,
        parity=parity,
        j_max=j_max,
        B_rot=B_rot,
    )
    n_channels = len(channel_j)
    channel_labels = [f"(j={j}, l={l})" for j, l in zip(channel_j, channel_l)]
    print(f"Total channels (open + closed): {n_channels}")

    try:
        incoming_idx = next(
            i
            for i, (j, l) in enumerate(zip(channel_j, channel_l))
            if j == incoming_j and l == incoming_l
        )
        print(f"Target incoming channel {channel_labels[incoming_idx]} mapped to index: {incoming_idx}")
    except StopIteration:
        raise ValueError(
            f"Incoming channel (j={incoming_j}, l={incoming_l}) not found in the generated basis set."
        )

    E_total = channel_E[incoming_idx] + E_col_cm1 / HARTREE_TO_INVERSE_CM

    radial_pot = load_atom_diatom_radial_potential(
        filepath=pot_file,
        r_grid=grid,
        lambda_max=lambda_max,
        header_lines=16,
        points_per_lambda=9941,
    )
    pot_data = precompute_atom_diatom_potential_sparsity(
        channel_j, channel_l, J_tot, lambda_max, offdiag_only=True
    )
    cent_data = precompute_atom_diatom_centrifugal_sparsity(
        channel_j, channel_l, offdiag_only=True
    )

    def diag_pot_fn(c: int) -> np.ndarray:
        return compute_atom_diatom_diagonal_potential_jit(
            J_tot, channel_j[c], channel_l[c], lambda_max, radial_pot
        )

    initial_arnoldi_k = max(20, int(n_channels * 1.5))

    return _solve_reference_greens_and_assemble(
        system_name="co-he",
        system_label="CO+He (Atom-Diatom)",
        channel_l=channel_l,
        channel_E=channel_E,
        channel_labels=channel_labels,
        incoming_idx=incoming_idx,
        E_total=E_total,
        prefactor=prefactor,
        grid=grid,
        step=step,
        r_switch=r_switch,
        step_multiplier=step_multiplier,
        pot_data=pot_data,
        cent_data=cent_data,
        radial_pot=radial_pot,
        diag_pot_fn=diag_pot_fn,
        initial_arnoldi_k=initial_arnoldi_k,
    )


def build_co_n2_problem(args: argparse.Namespace) -> ScatteringProblem:
    """
    Constructs the Diatom-Diatom scattering problem for CO + ortho-N2.
    """
    # Physical parameters (CO + N2)
    mass_co = 28.0101 * ATOMIC_MASS_UNIT_TO_ELECTRON_MASS
    mass_n2 = 28.0200 * ATOMIC_MASS_UNIT_TO_ELECTRON_MASS
    reduced_mass = (mass_co * mass_n2) / (mass_co + mass_n2)
    prefactor = 2.0 * reduced_mass

    B_rot_co = 1.922521 / HARTREE_TO_INVERSE_CM
    D_rot_co = 6.1193e-6 / HARTREE_TO_INVERSE_CM
    B_rot_n2 = 1.98905 / HARTREE_TO_INVERSE_CM
    D_rot_n2 = 5.76e-6 / HARTREE_TO_INVERSE_CM

    # Resolved configuration (Option B: 5 channels = 2 open + 3 closed, works with both Arnoldi & Contour)
    J_tot = 0 if args.J_tot is None else args.J_tot
    E_col_cm1 = 6.0 if args.E_col is None else args.E_col
    j1_min, j1_step = 0, 1
    j1_max = 1 if args.j1_max is None else args.j1_max
    j2_min = 0
    j2_max = 2 if args.j2_max is None else args.j2_max
    j2_step = 2 if args.j2_step is None else args.j2_step
    exch_sym = 0  # Heteronuclear molecules (CO != N2)

    r_min = 4.25 if args.r_min is None else args.r_min
    r_max = 20.05 if args.r_max is None else args.r_max
    step = 0.01 if args.step is None else args.step
    r_switch = 10.0 if args.r_switch is None else args.r_switch
    step_multiplier = 1 if args.step_multiplier is None else args.step_multiplier
    pot_file = "CO-N2-coupling-terms.dat" if args.pot_file is None else args.pot_file

    incoming_j1 = 0
    incoming_j2 = 0
    incoming_j12 = 0
    incoming_l = J_tot
    parity = int((-1) ** (incoming_j1 + incoming_j2 + incoming_l))

    grid = np.arange(r_min, r_max + step / 2.0, step)

    print(
        f"Setting up CO+N2 (Diatom-Diatom) scattering: "
        f"E_col={E_col_cm1} cm^-1, J={J_tot}, parity={parity:+d}, "
        f"j1=[{j1_min}..{j1_max}:{j1_step}], j2=[{j2_min}..{j2_max}:{j2_step}], "
        f"grid=[{r_min}, {r_max}] a0 (dr={step})"
    )

    ch_j1, ch_j2, ch_j12, ch_l, ch_E = generate_diatom_diatom_channels(
        total_J=J_tot,
        parity=parity,
        j1_min=j1_min,
        j1_max=j1_max,
        j1_step=j1_step,
        j2_min=j2_min,
        j2_max=j2_max,
        j2_step=j2_step,
        B_rot1=B_rot_co,
        B_rot2=B_rot_n2,
        D_rot1=D_rot_co,
        D_rot2=D_rot_n2,
    )
    n_channels = len(ch_j1)
    channel_labels = [
        f"(j1={j1}, j2={j2}, j12={j12}, l={l})"
        for j1, j2, j12, l in zip(ch_j1, ch_j2, ch_j12, ch_l)
    ]
    print(f"Total channels (open + closed): {n_channels}")

    try:
        incoming_idx = next(
            i
            for i, (j1, j2, j12, l) in enumerate(zip(ch_j1, ch_j2, ch_j12, ch_l))
            if j1 == incoming_j1
            and j2 == incoming_j2
            and j12 == incoming_j12
            and l == incoming_l
        )
        print(f"Target incoming channel {channel_labels[incoming_idx]} mapped to index: {incoming_idx}")
    except StopIteration:
        raise ValueError(
            f"Incoming channel (j1={incoming_j1}, j2={incoming_j2}, j12={incoming_j12}, l={incoming_l}) "
            f"not found in the generated basis set."
        )

    E_total = ch_E[incoming_idx] + E_col_cm1 / HARTREE_TO_INVERSE_CM

    radial_pot, triplets = load_diatom_diatom_radial_potential(
        filepath=pot_file,
        r_grid=grid,
        header_lines=16,
        points_per_term=230,
    )
    pot_data = precompute_diatom_diatom_potential_sparsity(
        ch_j1, ch_j2, ch_j12, ch_l, J_tot, triplets, exch_sym=exch_sym, offdiag_only=True
    )
    cent_data = precompute_diatom_diatom_centrifugal_sparsity(
        ch_j1, ch_j2, ch_j12, ch_l, offdiag_only=True
    )

    def diag_pot_fn(c: int) -> np.ndarray:
        return compute_diatom_diatom_diagonal_potential_jit(
            J_tot, ch_j1[c], ch_j2[c], ch_j12[c], ch_l[c], triplets, radial_pot, exch_sym=exch_sym
        )

    initial_arnoldi_k = max(30, int(n_channels * 4))

    return _solve_reference_greens_and_assemble(
        system_name="co-n2",
        system_label="CO+N2 (Diatom-Diatom)",
        channel_l=ch_l,
        channel_E=ch_E,
        channel_labels=channel_labels,
        incoming_idx=incoming_idx,
        E_total=E_total,
        prefactor=prefactor,
        grid=grid,
        step=step,
        r_switch=r_switch,
        step_multiplier=step_multiplier,
        pot_data=pot_data,
        cent_data=cent_data,
        radial_pot=radial_pot,
        diag_pot_fn=diag_pot_fn,
        initial_arnoldi_k=initial_arnoldi_k,
    )


SYSTEM_BUILDERS = {
    "co-he": build_co_he_problem,
    "co-n2": build_co_n2_problem,
}


def build_scattering_problem(args: argparse.Namespace) -> ScatteringProblem:
    """Routes to the requested scattering system builder."""
    if args.system not in SYSTEM_BUILDERS:
        raise ValueError(
            f"Unknown system '{args.system}'. Supported systems: {', '.join(AVAILABLE_SYSTEMS)}"
        )
    return SYSTEM_BUILDERS[args.system](args)
