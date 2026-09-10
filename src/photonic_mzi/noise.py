"""
Hardware Noise & Discretization Models
======================================
Provides physical models for:
- Thermal phase noise / voltage driver jitter (Gaussian perturbations).
- Digital-to-Analog Converter (DAC) bit quantization.
- Random foundry fabrication defects (directional coupler splitting imbalance & waveguide loss).
"""

from typing import Optional, Tuple
import numpy as np


def apply_phase_noise(
    thetas: np.ndarray,
    sigma: float,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Applies Gaussian phase noise delta_theta ~ N(0, sigma^2) to phase shifter angles.
    Simulates thermal fluctuations and voltage driver noise.
    
    Parameters:
        thetas: Nominal phase angles in radians.
        sigma: Standard deviation of phase noise in radians.
        rng: Optional NumPy random Generator.
        
    Returns:
        Perturbed phase angles wrapped to [0, 2*pi).
    """
    if sigma <= 0.0:
        return thetas.copy()
    if rng is None:
        rng = np.random.default_rng()
    noise = rng.normal(0.0, sigma, size=thetas.shape)
    return np.mod(thetas + noise, 2.0 * np.pi)


def apply_dac_quantization(
    thetas: np.ndarray,
    bits: int,
    full_scale: float = 2.0 * np.pi,
) -> np.ndarray:
    """
    Discretizes continuous phase angles to finite DAC resolution (b-bit precision).
    
    Parameters:
        thetas: Nominal phase angles in radians.
        bits: DAC bit depth (e.g. 4, 6, 8, 10, 12, 16 bits).
        full_scale: Phase range covered by the DAC (default 2*pi).
        
    Returns:
        Quantized phase angles.
    """
    if bits <= 0:
        raise ValueError("bits must be a positive integer")
    num_levels = 2 ** bits
    step = full_scale / num_levels
    quantized = np.round(np.mod(thetas, full_scale) / step) * step
    return np.mod(quantized, full_scale)


def generate_random_coupler_imperfections(
    num_mzis: int,
    eps_mean: float = 0.0,
    eps_std: float = 0.05,
    alpha_mean: float = 0.94,
    alpha_std: float = 0.02,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generates realistic spatially distributed coupler power imbalances (epsilon)
    and waveguide insertion losses (alpha) for each MZI in the mesh.
    
    Parameters:
        num_mzis: Total number of MZI cells in the mesh.
        eps_mean: Mean coupler power splitting error.
        eps_std: Standard deviation of coupler splitting error.
        alpha_mean: Mean power transmission factor (0.94 ~= 0.27 dB loss).
        alpha_std: Standard deviation of transmission factor.
        rng: Optional NumPy random generator.
        
    Returns:
        (epsilons, alphas) as 1D arrays of length num_mzis.
    """
    if rng is None:
        rng = np.random.default_rng()
    epsilons = rng.normal(eps_mean, eps_std, size=num_mzis)
    epsilons = np.clip(epsilons, -0.45, 0.45)
    
    alphas = rng.normal(alpha_mean, alpha_std, size=num_mzis)
    alphas = np.clip(alphas, 0.01, 1.0)
    return epsilons, alphas


def generate_thermal_crosstalk_matrix(
    num_params: int,
    coupling_strength: float = 0.08,
    decay: float = 1.2,
) -> np.ndarray:
    """
    Generates an inter-heater thermal crosstalk matrix C.
    The actual phase shift on heater i is:
        theta_actual = (I + C) @ theta_applied
    where C_ii = 0 and C_ij decreases with spatial index distance |i - j|.

    Parameters:
        num_params: Number of phase shifters in the mesh.
        coupling_strength: Maximum adjacent heater crosstalk coefficient (e.g. 0.05 - 0.15).
        decay: Exponential decay rate with distance.

    Returns:
        num_params x num_params symmetric crosstalk matrix C.
    """
    C = np.zeros((num_params, num_params), dtype=float)
    for i in range(num_params):
        for j in range(num_params):
            if i != j:
                dist = abs(i - j)
                C[i, j] = coupling_strength * np.exp(-decay * (dist - 1))
    return C


def apply_thermal_crosstalk(
    thetas: np.ndarray,
    crosstalk_matrix: np.ndarray,
) -> np.ndarray:
    """
    Applies thermal crosstalk: theta_actual = (I + C) @ thetas.

    Parameters:
        thetas: Applied phase shifter commands.
        crosstalk_matrix: Crosstalk matrix C with C_ii = 0.

    Returns:
        Actual phase shifts on chip wrapped to [0, 2*pi).
    """
    N_p = len(thetas)
    I = np.eye(N_p, dtype=float)
    thetas_actual = (I + crosstalk_matrix) @ thetas
    return np.mod(thetas_actual, 2.0 * np.pi)


def precompensate_thermal_crosstalk(
    thetas_target: np.ndarray,
    crosstalk_matrix: np.ndarray,
) -> np.ndarray:
    """
    Pre-compensates thermal crosstalk using matrix inversion:
        theta_drive = (I + C)^(-1) @ thetas_target

    Parameters:
        thetas_target: Desired optical phase shifts.
        crosstalk_matrix: Crosstalk matrix C.

    Returns:
        Compensated electrical drive phase values.
    """
    N_p = len(thetas_target)
    I = np.eye(N_p, dtype=float)
    inv_matrix = np.linalg.inv(I + crosstalk_matrix)
    thetas_drive = inv_matrix @ thetas_target
    return thetas_drive


