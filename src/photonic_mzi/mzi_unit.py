import numpy as np
from typing import Tuple,  Optional


def embed_2x2_in_nxn(
    block_2x2: np.ndarray, N: int, mode_indices: Tuple[int, int] = (0, 1)
) -> np.ndarray:
    """
    Embeds a 2x2 matrix block into an N x N identity matrix at the specified mode indices.
    
    Parameters:
        block_2x2: The 2x2 transformation matrix.
        N: Full mode space dimension (N >= 2).
        mode_indices: Tuple (i, j) indicating the two optical channels.
    """
    if N < 2:
        raise ValueError("N must be at least 2")
    i, j = mode_indices
    if not (0 <= i < N and 0 <= j < N and i != j):
        raise ValueError(f"Invalid mode_indices ({i}, {j}) for N = {N}")
        
    U = np.eye(N, dtype=complex)
    U[i, i] = block_2x2[0, 0]
    U[i, j] = block_2x2[0, 1]
    U[j, i] = block_2x2[1, 0]
    U[j, j] = block_2x2[1, 1]
    return U


def beam_splitter(
    epsilon: float = 0.0,
    N: int = 2,
    mode_indices: Tuple[int, int] = (0, 1)
) -> np.ndarray:
    """
    Returns the transfer matrix of a directional coupler / beam splitter.
    
    Parameters:
        epsilon: Coupler power imbalance (-1 < epsilon < 1). Ideal coupler has epsilon = 0.
        N: Full matrix dimension (default 2 for standard 2x2 block).
        mode_indices: Tuple of (mode_i, mode_j) channels where the coupler operates.
    """
    t = np.sqrt((1.0 - epsilon) / 2.0)
    k = np.sqrt((1.0 + epsilon) / 2.0)
    bs_2x2 = np.array([[t, 1j * k], [1j * k, t]], dtype=complex)
    
    if N == 2 and mode_indices == (0, 1):
        return bs_2x2
    return embed_2x2_in_nxn(bs_2x2, N, mode_indices)


def single_mzi_matrix(
    theta: float,
    alpha: float = 1.0,
    epsilon: float = 0.0,
    N: int = 2,
    mode_indices: Tuple[int, int] = (0, 1),
) -> np.ndarray:
    """
    Returns the transfer matrix of a single-phase shifter MZI unit (symmetric).
    Supports standard 2x2 output or generalized N x N optical mode embedding.
    
    Parameters:
        theta: Internal phase shift (radians).
        alpha: Insertion power transmission (0 < alpha <= 1).
        epsilon: Coupler imbalance.
        N: Full mode dimension (N >= 2). Default 2.
        mode_indices: Tuple (i, j) of optical channels where the MZI operates.
    """
    bs = beam_splitter(epsilon, N=2)
    phase_loss = np.sqrt(alpha) * np.array([[np.exp(1j * theta), 0.0], [0.0, 1.0]], dtype=complex)
    mzi_2x2 = bs @ phase_loss @ bs
    
    if N == 2 and mode_indices == (0, 1):
        return mzi_2x2
    return embed_2x2_in_nxn(mzi_2x2, N, mode_indices)


def dual_mzi_matrix(
    theta: float,
    phi: float,
    alpha: float = 1.0,
    epsilon: float = 0.0,
    N: int = 2,
    mode_indices: Tuple[int, int] = (0, 1),
) -> np.ndarray:
    """
    Returns the transfer matrix of a dual-phase shifter MZI unit (Type 0 SVD unit).
    Supports standard 2x2 output or generalized N x N optical mode embedding.
    
    Parameters:
        theta: Internal phase shift (radians).
        phi: Outer/external phase shift (radians).
        alpha: Insertion loss.
        epsilon: Coupler imbalance.
        N: Full mode dimension (N >= 2). Default 2.
        mode_indices: Tuple (i, j) of optical channels where the MZI operates.
    """
    mzi_core = single_mzi_matrix(theta, alpha=alpha, epsilon=epsilon, N=2)
    ext_phase = np.array([[np.exp(1j * phi), 0.0], [0.0, 1.0]], dtype=complex)
    mzi_2x2 = ext_phase @ mzi_core
    
    if N == 2 and mode_indices == (0, 1):
        return mzi_2x2
    return embed_2x2_in_nxn(mzi_2x2, N, mode_indices)
