import numpy as np
from numba import njit
from numba.core.typing import cffi_utils as cffi_support
import pywigxjpf_ffi
from scipy.interpolate import CubicSpline

# Register the ultra-fast Wigner symbol C-library
cffi_support.register_module(pywigxjpf_ffi)
nb_wig3jj = pywigxjpf_ffi.lib.wig3jj
nb_wig6jj = pywigxjpf_ffi.lib.wig6jj
nb_wig9jj = pywigxjpf_ffi.lib.wig9jj

def init_wigner_symbols(max_two_j=1000, wigner_type=9):
    """
    Allocates memory for the pywigxjpf C-backend to compute Wigner symbols.
    
    Parameters
    ----------
    max_two_j : int, optional
        Maximum 2*j value expected in the calculation (default: 1000).
    wigner_type : int, optional
        Wigner symbol type: 3 for 3j, 6 for 6j, 9 for 3j+6j+9j (default: 9).
    """
    try:
        pywigxjpf_ffi.lib.wig_table_free()
        pywigxjpf_ffi.lib.wig_temp_free()
    except Exception:
        pass
    pywigxjpf_ffi.lib.wig_table_init(max_two_j, wigner_type)
    pywigxjpf_ffi.lib.wig_temp_init(max_two_j)

# --- 1. Utility Functions ---
@njit(cache=True)
def matrix_to_flat(i, j):
    """
    Maps 2D symmetric matrix indices to a 1D flattened lower-triangle array index.

    Parameters
    ----------
    i : int
        Row index.
    j : int
        Column index.

    Returns
    -------
    int
        The 1D flattened index corresponding to the lower triangle position.
    """
    if i < j:
        i, j = j, i
    return (i * (i + 1)) // 2 + j

@njit(cache=True)
def flat_to_matrix_coords(pos):
    """
    Inverse of matrix_to_flat. Recovers the 2D matrix indices from a 1D flattened index.

    Parameters
    ----------
    pos : int
        The 1D flattened index.

    Returns
    -------
    tuple[int, int]
        The (row, column) indices of the symmetric matrix.
    """
    row = int(np.floor((np.sqrt(8 * pos + 1) - 1) / 2))
    col = pos - (row * (row + 1)) // 2
    return row, col

# --- 2. Channel Generation (Atom-Diatom) ---
def generate_atom_diatom_channels(total_J: int, parity: int, j_max: int, B_rot: float):
    """
    Generates scattering channels for an Atom + Rigid Rotor system (space-fixed representation).

    Builds the basis set |j, l> constrained by angular momentum coupling 
    and strict parity conservation.

    Parameters
    ----------
    total_J : int
        The total angular momentum of the collision complex.
    parity : int
        The total spatial parity of the system (+1 or -1).
    j_max : int
        The maximum rigid rotor angular momentum state to include in the basis.
    B_rot : float
        The rotational constant of the rigid rotor (in cm^-1 or target energy units).

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        Arrays containing the rotor angular momentum (j), orbital angular 
        momentum (l), and asymptotic channel energies (E) respectively.
    """
    channels = []
    
    for j in range(j_max + 1):
        # Triangle inequality for angular momentum: |J - j| <= l <= J + j
        for l in range(abs(j - total_J), j + total_J + 1):
            
            # Check if this combination matches the requested spatial parity
            if ((-1)**(j + l)) == parity:
                # Asymptotic energy of the rigid rotor: E = B * j * (j + 1)
                E_asymp = B_rot * j * (j + 1)
                channels.append({'j': j, 'l': l, 'E': E_asymp})
                
    # Sort by asymptotic energy
    channels.sort(key=lambda x: x['E'])
    
    # Return as fast NumPy arrays for Numba
    channel_j = np.array([ch['j'] for ch in channels], dtype=np.int64)
    channel_l = np.array([ch['l'] for ch in channels], dtype=np.int64)
    channel_E = np.array([ch['E'] for ch in channels], dtype=np.float64)
    
    return channel_j, channel_l, channel_E

# Backward compatibility alias
generate_space_fixed_channels = generate_atom_diatom_channels

# --- 3. Potential Matrix Precomputation (Atom-Diatom) ---
@njit(cache=True)
def get_allowed_atom_diatom_lambdas_jit(j_bra, l_bra, j_ket, l_ket, lambda_max):
    """
    Determines which Legendre multipole terms (lambda) non-trivially couple two scattering channels.
    
    Enforces angular momentum triangle rules and parity selection rules for the 
    intermolecular potential expansion.

    Parameters
    ----------
    j_bra, l_bra : int
        Angular momentum quantum numbers of the bra state.
    j_ket, l_ket : int
        Angular momentum quantum numbers of the ket state.
    lambda_max : int
        The truncation limit of the potential multipole expansion.

    Returns
    -------
    np.ndarray
        An array of allowed lambda integers.
    """
    low_j  = abs(j_bra - j_ket)
    high_j = j_bra + j_ket
    low_l  = abs(l_bra - l_ket)
    high_l = l_bra + l_ket

    low  = max(low_j, low_l)
    high = min(high_j, high_l, lambda_max)

    c = 0
    for lam in range(low, high + 1):
        if ((j_bra + j_ket + lam) % 2 == 0) and ((l_bra + l_ket + lam) % 2 == 0):
            c += 1

    out = np.empty(c, dtype=np.int64)
    i = 0
    for lam in range(low, high + 1):
        if ((j_bra + j_ket + lam) % 2 == 0) and ((l_bra + l_ket + lam) % 2 == 0):
            out[i] = lam
            i += 1
    return out

get_allowed_lambdas_jit = get_allowed_atom_diatom_lambdas_jit

@njit(fastmath=True)
def compute_atom_diatom_coefficients_jit(J, j_bra, l_bra, j_ket, l_ket, lambdas):
    """
    Evaluates the exact angular coupling coefficients using Wigner 3-j and 6-j symbols.

    Parameters
    ----------
    J : int
        Total angular momentum.
    j_bra, l_bra : int
        Quantum numbers of the bra state.
    j_ket, l_ket : int
        Quantum numbers of the ket state.
    lambdas : np.ndarray
        Array of allowed multipole expansion indices.

    Returns
    -------
    np.ndarray
        The angular coupling coefficients corresponding to each allowed lambda.
    """
    n = lambdas.shape[0]
    coefficients = np.empty(n, dtype=np.float64)

    # double values expected by wigxjpf
    d_j_bra = 2 * j_bra
    d_j_ket = 2 * j_ket
    d_l_bra = 2 * l_bra
    d_l_ket = 2 * l_ket
    d_J     = 2 * J
    
    phase_exp = J + j_bra + j_ket
    phase = -1.0 if (phase_exp & 1) else 1.0
    
    prod = float(d_j_bra + 1) * float(d_j_ket + 1) * float(d_l_bra + 1) * float(d_l_ket + 1)
    sqrt_term = np.sqrt(prod)

    for i in range(n):
        lam = lambdas[i]
        d_lam = 2 * lam
        
        # Calculate Wigner symbols
        threej_j = nb_wig3jj(d_j_bra, d_lam, d_j_ket, 0, 0, 0)
        threej_l = nb_wig3jj(d_l_bra, d_lam, d_l_ket, 0, 0, 0)
        sixj_val = nb_wig6jj(d_j_bra, d_l_bra, d_J, d_l_ket, d_j_ket, d_lam)
        
        coefficients[i] = phase * sqrt_term * threej_j * threej_l * sixj_val
    
    return coefficients

compute_coefficients_jit = compute_atom_diatom_coefficients_jit

@njit(fastmath=True)
def precompute_atom_diatom_potential_sparsity(channel_j, channel_l, J, lambda_max, offdiag_only=True):
    """
    Scans the basis set and precomputes the sparse memory mapping for the potential matrix.

    Parameters
    ----------
    channel_j, channel_l : np.ndarray
        The basis set quantum numbers.
    J : int
        Total angular momentum.
    lambda_max : int
        Maximum multipole expansion term.
    offdiag_only : bool, optional
        If True, only maps the off-diagonal elements (used for matrix-free sweeps).

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        - flat_positions: 1D matrix coordinates for the non-zero couplings.
        - terms_per_element: Number of lambda terms contributing to each coordinate.
        - lambda_indices: The specific lambda values for each term.
        - coefficients: The computed angular coefficients.
    """
    num_channels = channel_j.shape[0]

    # PASS 1: Count elements to allocate arrays
    nz_elements = 0
    total_lambda_terms = 0

    for bra in range(num_channels):
        limit = bra if offdiag_only else (bra + 1)
        for ket in range(limit):
            allowed_lambdas = get_allowed_lambdas_jit(channel_j[bra], channel_l[bra], channel_j[ket], channel_l[ket], lambda_max)
            if allowed_lambdas.shape[0] > 0:
                nz_elements += 1
                total_lambda_terms += allowed_lambdas.shape[0]

    # Allocate outputs
    flat_positions = np.empty(nz_elements, dtype=np.int32)
    terms_per_element = np.empty(nz_elements, dtype=np.int32)
    lambda_indices = np.empty(total_lambda_terms, dtype=np.int32)
    coefficients = np.empty(total_lambda_terms, dtype=np.float64)

    # PASS 2: Fill arrays
    elem_idx = 0
    term_idx = 0

    for bra in range(num_channels):
        limit = bra if offdiag_only else (bra + 1)
        for ket in range(limit):
            lambdas = get_allowed_lambdas_jit(channel_j[bra], channel_l[bra], channel_j[ket], channel_l[ket], lambda_max)
            
            n_lambdas = lambdas.shape[0]
            if n_lambdas == 0:
                continue

            coeff_vec = compute_coefficients_jit(J, channel_j[bra], channel_l[bra], channel_j[ket], channel_l[ket], lambdas)

            flat_positions[elem_idx] = np.int32(matrix_to_flat(bra, ket))
            terms_per_element[elem_idx] = np.int32(n_lambdas)

            for q in range(n_lambdas):
                lambda_indices[term_idx + q] = np.int32(lambdas[q]) # The index maps directly to the lambda value!
                coefficients[term_idx + q] = coeff_vec[q]

            elem_idx += 1
            term_idx += n_lambdas

    return flat_positions, terms_per_element, lambda_indices, coefficients

precompute_potential_sparsity = precompute_atom_diatom_potential_sparsity

# --- 4. Centrifugal Matrix Precomputation ---
@njit(cache=True, fastmath=True)
def precompute_atom_diatom_centrifugal_sparsity(channel_j, channel_l, offdiag_only=True):
    """
    Precomputes the sparse memory mapping for the centrifugal potential in Atom-Diatom scattering.

    Parameters
    ----------
    channel_j, channel_l : np.ndarray
        The basis set quantum numbers.
    offdiag_only : bool, optional
        If True, only maps off-diagonal elements (which are always zero for centrifugal terms).

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        - flat_positions: 1D matrix coordinates.
        - coefficients: The evaluated l(l+1) terms.
    """
    num_channels = channel_j.shape[0]
    
    nz_count = 0
    for bra in range(num_channels):
        limit = bra if offdiag_only else (bra + 1)
        for ket in range(limit):
            if (channel_j[bra] == channel_j[ket] and channel_l[bra] == channel_l[ket]):
                nz_count += 1

    flat_positions = np.empty(nz_count, dtype=np.int32)
    coefficients = np.empty(nz_count, dtype=np.float64)

    write_idx = 0
    for bra in range(num_channels):
         limit = bra if offdiag_only else (bra + 1)
         for ket in range(limit):
            if (channel_j[bra] == channel_j[ket] and channel_l[bra] == channel_l[ket]):
                l_val = channel_l[bra]
                flat_positions[write_idx] = matrix_to_flat(bra, ket)
                coefficients[write_idx] = l_val * (l_val + 1)
                write_idx += 1
                
    return flat_positions, coefficients

precompute_centrifugal_sparsity = precompute_atom_diatom_centrifugal_sparsity

@njit(cache=True, fastmath=True)
def precompute_diatom_diatom_centrifugal_sparsity(channel_j1, channel_j2, channel_j12, channel_l, offdiag_only=True):
    """
    Precomputes the sparse memory mapping for the centrifugal potential in Diatom-Diatom scattering.
    Since the space-fixed basis diagonalizes the centrifugal term, off-diagonal elements are zero.
    """
    num_channels = channel_j1.shape[0]
    
    nz_count = 0
    for bra in range(num_channels):
        limit = bra if offdiag_only else (bra + 1)
        for ket in range(limit):
            if (channel_j1[bra] == channel_j1[ket] and channel_j2[bra] == channel_j2[ket] and 
                channel_j12[bra] == channel_j12[ket] and channel_l[bra] == channel_l[ket]):
                nz_count += 1

    flat_positions = np.empty(nz_count, dtype=np.int32)
    coefficients = np.empty(nz_count, dtype=np.float64)

    write_idx = 0
    for bra in range(num_channels):
        limit = bra if offdiag_only else (bra + 1)
        for ket in range(limit):
            if (channel_j1[bra] == channel_j1[ket] and channel_j2[bra] == channel_j2[ket] and 
                channel_j12[bra] == channel_j12[ket] and channel_l[bra] == channel_l[ket]):
                l_val = channel_l[bra]
                flat_positions[write_idx] = matrix_to_flat(bra, ket)
                coefficients[write_idx] = l_val * (l_val + 1)
                write_idx += 1
                
    return flat_positions, coefficients

@njit(fastmath=True)
def compute_atom_diatom_diagonal_potential_jit(J, j_channel, l_channel, lambda_max, radial_pot_matrix):
    """
    Computes the diagonal interaction potential V_ii(r) for a single Atom-Diatom channel.
    """
    n_points = radial_pot_matrix.shape[0]
    V_ii = np.zeros(n_points, dtype=np.float64)
    
    # Get allowed lambdas for the diagonal (bra == ket)
    lambdas = get_allowed_atom_diatom_lambdas_jit(j_channel, l_channel, j_channel, l_channel, lambda_max)
    
    if lambdas.shape[0] == 0:
        return V_ii
        
    # Get the angular coefficients
    coeffs = compute_atom_diatom_coefficients_jit(J, j_channel, l_channel, j_channel, l_channel, lambdas)
    
    # Sum the potential terms: V_ii(r) = sum( c_lambda * V_lambda(r) )
    for i in range(lambdas.shape[0]):
        lam = lambdas[i]
        c = coeffs[i]
        for r_idx in range(n_points):
            V_ii[r_idx] += c * radial_pot_matrix[r_idx, lam]
            
    return V_ii

compute_diagonal_potential_jit = compute_atom_diatom_diagonal_potential_jit

def load_atom_diatom_radial_potential(filepath: str, r_grid: np.ndarray, lambda_max: int, 
                                      header_lines: int = 16, points_per_lambda: int = 9941):
    """
    Reads CO-He radial potential terms from a file and interpolates them onto the solver's grid.
    The potential terms were computed from the He+CO PES of Peterson and McBane 
    [J. Chem. Phys. 123 (8) (2005), http://dx.doi.org/10.1063/1.1947194.]
    as explained in the Methods section.

    Parameters
    ----------
    filepath : str
        Path to the multi-column interaction potential .dat file.
    r_grid : np.ndarray
        The 1D NumPy array of radial grid points used by the solver (in Bohr).
    lambda_max : int
        The maximum lambda (Legendre term) required by the chosen basis set.
    header_lines : int, optional
        Number of header lines to skip at the top of the file.
    points_per_lambda : int, optional
        The number of data points provided in the file per lambda term block.
        
    Returns
    -------
    np.ndarray
        A 2D dense array of shape (len(r_grid), lambda_max + 1) representing 
        the radial potential V(r) evaluated in atomic units (Hartree).
    """
    HARTREE_TO_INVERSE_CM = 2.1947463136314e5
    
    # Initialize the output matrix with zeros (handles any missing lambdas safely)
    n_points = len(r_grid)
    V_matrix = np.zeros((n_points, lambda_max + 1), dtype=np.float64)
    
    with open(filepath, 'r') as f:
        # Skip the header
        for _ in range(header_lines):
            next(f)
            
        while True:
            try:
                line = next(f).strip()
                if not line:
                    continue
                
                # Read the lambda value (e.g., "0", "1", "2")
                lam = int(line)
                
                # Pre-allocate arrays for the raw file data
                r_raw = np.zeros(points_per_lambda)
                v_raw = np.zeros(points_per_lambda)
                
                # Read the grid points and potential values
                for i in range(points_per_lambda):
                    parts = next(f).split()
                    r_raw[i] = float(parts[0])
                    v_raw[i] = float(parts[1]) / HARTREE_TO_INVERSE_CM  # Convert cm-1 to Hartree
                    
                # If this lambda term is needed for our basis set, interpolate it!
                if lam <= lambda_max:
                    spline = CubicSpline(r_raw, v_raw)
                    # Evaluate the spline exactly at the solver's grid points
                    V_matrix[:, lam] = spline(r_grid)
                    
            except StopIteration:
                break # End of file
                
    return V_matrix

load_radial_potential = load_atom_diatom_radial_potential


# ==============================================================================
# --- 5. Diatom-Diatom (Rigid Rotor + Rigid Rotor) Scattering Utilities ---
# ==============================================================================

def generate_diatom_diatom_channels(
    total_J: int,
    parity: int,
    j1_min: int,
    j1_max: int,
    j1_step: int,
    j2_min: int,
    j2_max: int,
    j2_step: int,
    B_rot1: float,
    B_rot2: float,
    D_rot1: float,
    D_rot2: float,
):
    """
    Generates scattering channels for a Diatom + Diatom system in space-fixed representation.

    Coupling Scheme:
        j1 + j2 -> j12
        j12 + l -> J
        Total parity: (-1)^(j1 + j2 + l) == parity
        Asymptotic Energy:
            [B_rot1 * j1*(j1 + 1) - D_rot1 * (j1*(j1 + 1))^2]
          + [B_rot2 * j2*(j2 + 1) - D_rot2 * (j2*(j2 + 1))^2]

    Parameters
    ----------
    total_J : int
        The total angular momentum of the collision complex.
    parity : int
        The total spatial parity of the system (+1 or -1).
    j1_min, j1_max, j1_step : int
        Rotor 1 angular momentum range and step.
    j2_min, j2_max, j2_step : int
        Rotor 2 angular momentum range and step (e.g. step=2 for homonuclear ortho/para).
    B_rot1, B_rot2 : float
        Rotational constants for rotor 1 and rotor 2 (in target energy units).
    D_rot1, D_rot2 : float
        Quartic centrifugal distortion constants for rotor 1 and rotor 2 (in target energy units).
        Pass 0.0 for pure rigid rotors.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        (channel_j1, channel_j2, channel_j12, channel_l, channel_E)
    """
    channels = []
    for j1 in range(j1_min, j1_max + 1, j1_step):
        j1_term = j1 * (j1 + 1)
        E_rot1 = B_rot1 * j1_term - D_rot1 * (j1_term ** 2)
        for j2 in range(j2_min, j2_max + 1, j2_step):
            j2_term = j2 * (j2 + 1)
            E_rot2 = B_rot2 * j2_term - D_rot2 * (j2_term ** 2)
            E_asymp = E_rot1 + E_rot2
            j12_min = abs(j1 - j2)
            j12_max = j1 + j2
            for j12 in range(j12_min, j12_max + 1):
                l_min = abs(total_J - j12)
                l_max = total_J + j12
                for l in range(l_min, l_max + 1):
                    if ((-1) ** (j1 + j2 + l)) == parity:
                        channels.append({'j1': j1, 'j2': j2, 'j12': j12, 'l': l, 'E': E_asymp})

    channels.sort(key=lambda x: (x['E'], x['j1'], x['j2'], x['j12'], x['l']))

    channel_j1 = np.array([ch['j1'] for ch in channels], dtype=np.int64)
    channel_j2 = np.array([ch['j2'] for ch in channels], dtype=np.int64)
    channel_j12 = np.array([ch['j12'] for ch in channels], dtype=np.int64)
    channel_l = np.array([ch['l'] for ch in channels], dtype=np.int64)
    channel_E = np.array([ch['E'] for ch in channels], dtype=np.float64)

    return channel_j1, channel_j2, channel_j12, channel_l, channel_E

@njit(fastmath=True)
def check_diatom_diatom_rules_jit(N1, N2, N12, l, N1p, N2p, N12p, lp, lam1, lam2, lam12):
    """Checks triangle inequalities and parity conservation for diatom-diatom coupling."""
    if abs(N1 - N1p) > lam1 or lam1 > (N1 + N1p): return False
    if abs(N2 - N2p) > lam2 or lam2 > (N2 + N2p): return False
    if abs(N12 - N12p) > lam12 or lam12 > (N12 + N12p): return False
    if abs(l - lp) > lam12 or lam12 > (l + lp): return False

    if ((N1 + N1p + lam1) & 1) != 0: return False
    if ((N2 + N2p + lam2) & 1) != 0: return False
    if ((l + lp + lam12) & 1) != 0: return False
    if ((lam1 + lam2 + lam12) & 1) != 0: return False

    return True

@njit(fastmath=True)
def compute_diatom_diatom_element_jit(J, N1, N2, N12, l, N1p, N2p, N12p, lp, lam1, lam2, lam12):
    """
    Computes the matrix element for Diatom-Diatom in Space-Fixed frame.
    Coupling: < (N1 N2) N12 l J | A_{lam1, lam2, lam12} | (N1' N2') N12' l' J >
    """
    dN1, dN2, dN12, dl = 2*N1, 2*N2, 2*N12, 2*l
    dN1p, dN2p, dN12p, dlp = 2*N1p, 2*N2p, 2*N12p, 2*lp
    dlam1, dlam2, dlam12 = 2*lam1, 2*lam2, 2*lam12
    dJ = 2*J

    phase_exp = N1 + N2 + N12p + J
    phase = -1.0 if (phase_exp & 1) else 1.0

    norm_factor = (4.0 * np.pi) ** (-1.5)

    prod_states = float(dN1 + 1) * float(dN1p + 1) * \
                  float(dN2 + 1) * float(dN2p + 1) * \
                  float(dN12 + 1) * float(dN12p + 1) * \
                  float(dl + 1) * float(dlp + 1)

    term_lam = np.sqrt(float(dlam1 + 1) * float(dlam2 + 1)) * float(dlam12 + 1)
    prefactor = phase * norm_factor * np.sqrt(prod_states) * term_lam

    w3_1 = nb_wig3jj(dlam1, dN1p, dN1, 0, 0, 0)
    w3_2 = nb_wig3jj(dlam2, dN2p, dN2, 0, 0, 0)
    w3_12 = nb_wig3jj(dlam12, dlp, dl, 0, 0, 0)
    w6 = nb_wig6jj(dlp, dl, dlam12, dN12, dN12p, dJ)
    w9 = nb_wig9jj(dN12p, dN2p, dN1p, 
                   dN12,  dN2,  dN1, 
                   dlam12, dlam2, dlam1)

    return prefactor * w3_1 * w3_2 * w3_12 * w6 * w9

@njit(fastmath=True)
def precompute_diatom_diatom_potential_sparsity(
    channel_j1, channel_j2, channel_j12, channel_l, J, triplets, exch_sym=0, offdiag_only=True
):
    """
    Precomputes the sparse memory mapping for Diatom-Diatom potential matrix.
    triplets: array of shape (N_terms, 3) where each row is (lam1, lam2, lam12).
    """
    num_channels = channel_j1.shape[0]
    num_triplets = triplets.shape[0]

    # PASS 1: Count elements to allocate arrays
    nz_elements = 0
    total_active_terms = 0

    for bra in range(num_channels):
        limit = bra if offdiag_only else (bra + 1)
        for ket in range(limit):
            has_coupling = False
            terms_for_pair = 0
            for t in range(num_triplets):
                lam1 = triplets[t, 0]
                lam2 = triplets[t, 1]
                lam12 = triplets[t, 2]

                v_dir = check_diatom_diatom_rules_jit(
                    channel_j1[bra], channel_j2[bra], channel_j12[bra], channel_l[bra],
                    channel_j1[ket], channel_j2[ket], channel_j12[ket], channel_l[ket],
                    lam1, lam2, lam12
                )
                v_exc = False
                if exch_sym != 0:
                    v_exc = check_diatom_diatom_rules_jit(
                        channel_j1[bra], channel_j2[bra], channel_j12[bra], channel_l[bra],
                        channel_j2[ket], channel_j1[ket], channel_j12[ket], channel_l[ket],
                        lam1, lam2, lam12
                    )
                if v_dir or v_exc:
                    has_coupling = True
                    terms_for_pair += 1

            if has_coupling:
                nz_elements += 1
                total_active_terms += terms_for_pair

    # Allocate outputs
    flat_positions = np.empty(nz_elements, dtype=np.int32)
    terms_per_element = np.empty(nz_elements, dtype=np.int32)
    term_indices = np.empty(total_active_terms, dtype=np.int32)
    coefficients = np.empty(total_active_terms, dtype=np.float64)

    # PASS 2: Fill arrays
    elem_idx = 0
    item_idx = 0

    for bra in range(num_channels):
        limit = bra if offdiag_only else (bra + 1)
        for ket in range(limit):
            pair_count = 0
            for t in range(num_triplets):
                lam1 = triplets[t, 0]
                lam2 = triplets[t, 1]
                lam12 = triplets[t, 2]

                v_dir = check_diatom_diatom_rules_jit(
                    channel_j1[bra], channel_j2[bra], channel_j12[bra], channel_l[bra],
                    channel_j1[ket], channel_j2[ket], channel_j12[ket], channel_l[ket],
                    lam1, lam2, lam12
                )
                v_exc = False
                if exch_sym != 0:
                    v_exc = check_diatom_diatom_rules_jit(
                        channel_j1[bra], channel_j2[bra], channel_j12[bra], channel_l[bra],
                        channel_j2[ket], channel_j1[ket], channel_j12[ket], channel_l[ket],
                        lam1, lam2, lam12
                    )

                if v_dir or v_exc:
                    val = 0.0
                    if v_dir:
                        val += compute_diatom_diatom_element_jit(
                            J,
                            channel_j1[bra], channel_j2[bra], channel_j12[bra], channel_l[bra],
                            channel_j1[ket], channel_j2[ket], channel_j12[ket], channel_l[ket],
                            lam1, lam2, lam12
                        )
                    if v_exc:
                        exc_term = compute_diatom_diatom_element_jit(
                            J,
                            channel_j1[bra], channel_j2[bra], channel_j12[bra], channel_l[bra],
                            channel_j2[ket], channel_j1[ket], channel_j12[ket], channel_l[ket],
                            lam1, lam2, lam12
                        )
                        exc_phase = exch_sym * (-1)**(channel_j1[ket] + channel_j2[ket] - channel_j12[ket] + channel_l[ket])
                        val += exc_phase * exc_term

                    if exch_sym != 0:
                        norm_bra = 1.0 / np.sqrt(2.0) if channel_j1[bra] == channel_j2[bra] else 1.0
                        norm_ket = 1.0 / np.sqrt(2.0) if channel_j1[ket] == channel_j2[ket] else 1.0
                        val *= (norm_bra * norm_ket)

                    term_indices[item_idx] = t
                    coefficients[item_idx] = val
                    item_idx += 1
                    pair_count += 1

            if pair_count > 0:
                flat_positions[elem_idx] = np.int32(matrix_to_flat(bra, ket))
                terms_per_element[elem_idx] = np.int32(pair_count)
                elem_idx += 1

    return flat_positions, terms_per_element, term_indices, coefficients

@njit(fastmath=True)
def compute_diatom_diatom_diagonal_potential_jit(J, j1, j2, j12, l, triplets, radial_pot_matrix, exch_sym=0):
    """
    Computes the diagonal interaction potential V_ii(r) across the grid for a single Diatom-Diatom channel.
    """
    n_points = radial_pot_matrix.shape[0]
    V_ii = np.zeros(n_points, dtype=np.float64)
    num_triplets = triplets.shape[0]

    for t in range(num_triplets):
        lam1 = triplets[t, 0]
        lam2 = triplets[t, 1]
        lam12 = triplets[t, 2]

        v_dir = check_diatom_diatom_rules_jit(j1, j2, j12, l, j1, j2, j12, l, lam1, lam2, lam12)
        v_exc = False
        if exch_sym != 0:
            v_exc = check_diatom_diatom_rules_jit(j1, j2, j12, l, j2, j1, j12, l, lam1, lam2, lam12)

        if v_dir or v_exc:
            val = 0.0
            if v_dir:
                val += compute_diatom_diatom_element_jit(J, j1, j2, j12, l, j1, j2, j12, l, lam1, lam2, lam12)
            if v_exc:
                exc_term = compute_diatom_diatom_element_jit(J, j1, j2, j12, l, j2, j1, j12, l, lam1, lam2, lam12)
                exc_phase = exch_sym * (-1)**(j1 + j2 - j12 + l)
                val += exc_phase * exc_term

            if exch_sym != 0:
                norm_c = 1.0 / np.sqrt(2.0) if j1 == j2 else 1.0
                val *= (norm_c * norm_c)

            for r_idx in range(n_points):
                V_ii[r_idx] += val * radial_pot_matrix[r_idx, t]

    return V_ii

def load_diatom_diatom_radial_potential(
    filepath: str,
    r_grid: np.ndarray,
    header_lines: int,
    points_per_term: int,
):
    """
    Reads Diatom-Diatom radial potential terms from a tabulated coupling-terms file
    and spline-interpolates them onto the solver's radial grid.

    Parameters
    ----------
    filepath : str
        Path to the radial coupling terms file (e.g. CO-N2-coupling-terms.dat).
    r_grid : np.ndarray
        1D array of radial grid points in Bohr.
    header_lines : int
        Number of header lines to skip before the first (lam1, lam2, lam12) block.
    points_per_term : int
        Number of tabulated (R, V) rows per angular coupling term.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        - V_matrix: shape (len(r_grid), num_terms) dense potential in Hartree.
        - triplets: shape (num_terms, 3) int32 array of (lam1, lam2, lam12).
    """
    HARTREE_TO_INVERSE_CM = 2.1947463136314e5
    triplets = []
    raw_r = np.zeros(points_per_term)
    raw_v = np.zeros(points_per_term)
    V_splines = []

    with open(filepath, 'r') as f:
        for _ in range(header_lines):
            next(f)

        while True:
            header_line = f.readline()
            if not header_line:
                break
            parts = header_line.strip().split()
            if len(parts) == 3:
                lam1, lam2, lam12 = int(parts[0]), int(parts[1]), int(parts[2])
                triplets.append((lam1, lam2, lam12))
                for p in range(points_per_term):
                    r_val, v_val = f.readline().split()
                    raw_r[p] = float(r_val)
                    raw_v[p] = float(v_val) / HARTREE_TO_INVERSE_CM
                cs = CubicSpline(raw_r, raw_v)
                V_splines.append(cs(r_grid))

    V_matrix = np.column_stack(V_splines)
    triplets = np.array(triplets, dtype=np.int32)
    return V_matrix, triplets

def subsample_grid(grid, G_diag, R_ratio, u_reg_all, radial_pot, r_switch, step_multiplier):
    """
    Subsamples the dense physical arrays to create a non-uniform grid.
    Uses dense spacing for r <= r_switch, and sparse spacing (every step_multiplier point) for r > r_switch.
    """
    N = len(grid)
    
    # 1. Create the index mask
    idx = []
    current_dense = True
    last_sparse_i = 0
    for i in range(N):
        if grid[i] <= r_switch:
            idx.append(i)
        else:
            if current_dense:
                idx.append(i)
                current_dense = False
                last_sparse_i = i
            else:
                if (i - last_sparse_i) == step_multiplier:
                    idx.append(i)
                    last_sparse_i = i
                    
    idx = np.array(idx)
    N_red = len(idx)
    
    # 2. Extract arrays
    grid_red = grid[idx]
    G_diag_red = G_diag[:, idx]
    u_reg_all_red = u_reg_all[:, idx]
    radial_pot_red = radial_pot[idx]
    
    # 3. Integration weights (trapezoidal rule for non-uniform grid)
    weights = np.zeros(N_red)
    weights[0] = (grid_red[1] - grid_red[0]) / 2.0
    weights[-1] = (grid_red[-1] - grid_red[-2]) / 2.0
    for k in range(1, N_red - 1):
        weights[k] = (grid_red[k+1] - grid_red[k-1]) / 2.0
    sqrt_w_red = np.sqrt(weights)
    
    # 4. Multiply R_ratio over the skipped intervals
    C = R_ratio.shape[0]
    R_ratio_red = np.ones((C, N_red), dtype=np.complex128)
    for k in range(1, N_red):
        start_idx = idx[k-1]
        end_idx = idx[k]
        
        prod = np.ones(C, dtype=np.complex128)
        for m in range(start_idx + 1, end_idx + 1):
            prod *= R_ratio[:, m]
        R_ratio_red[:, k] = prod
        
    return grid_red, G_diag_red, R_ratio_red, u_reg_all_red, radial_pot_red, sqrt_w_red, idx