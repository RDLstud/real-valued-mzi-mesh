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

