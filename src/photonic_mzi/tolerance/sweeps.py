"""
Hardware Sensitivity Sweeps
===========================
Provides statistical and parametric sweep routines for:
- Phase noise / thermal jitter Monte Carlo evaluation.
- DAC quantization bit-depth resolution sweeps.
"""

from typing import Dict, Any, Sequence, Optional
import numpy as np

from ..optimizer import figure_of_merit_corr
from .noise import apply_phase_noise, apply_dac_quantization


def evaluate_phase_noise(
    mesh: Any,
    thetas: np.ndarray,
    target: np.ndarray,
    noise_stds: Sequence[float],
    num_trials: int = 30,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """
    Monte Carlo evaluation of matrix fidelity corr(T, M) against varying levels of phase noise.

    Parameters:
        mesh: MZI mesh instance with forward(thetas) method.
        thetas: Nominal phase angles (1D array).
        target: Target real matrix (N x N).
        noise_stds: Sequence of phase noise standard deviations (in radians).
        num_trials: Number of Monte Carlo samples per noise level.
        seed: Random seed for reproducibility.

    Returns:
        Dictionary containing:
        - 'stds': Array of standard deviations.
        - 'mean_corr': Mean correlation at each noise level.
        - 'std_corr': Standard deviation of correlation.
        - 'min_corr': Minimum correlation.
        - 'max_corr': Maximum correlation.
    """
    rng = np.random.default_rng(seed)
    mean_corrs = []
    std_corrs = []
    min_corrs = []
    max_corrs = []

    for sigma in noise_stds:
        trial_corrs = []
        for _ in range(num_trials):
            noisy_th = apply_phase_noise(thetas, sigma, rng=rng)
            M_actual = mesh.forward(noisy_th)
            c = figure_of_merit_corr(target, M_actual)
            trial_corrs.append(c)
        trial_corrs = np.array(trial_corrs)
        mean_corrs.append(float(np.mean(trial_corrs)))
        std_corrs.append(float(np.std(trial_corrs)))
        min_corrs.append(float(np.min(trial_corrs)))
        max_corrs.append(float(np.max(trial_corrs)))

    return {
        "stds": np.array(noise_stds),
        "mean_corr": np.array(mean_corrs),
        "std_corr": np.array(std_corrs),
        "min_corr": np.array(min_corrs),
        "max_corr": np.array(max_corrs),
    }


def evaluate_dac_resolution(
    mesh: Any,
    thetas: np.ndarray,
    target: np.ndarray,
    bit_depths: Sequence[int] = (4, 5, 6, 7, 8, 10, 12, 14, 16),
) -> Dict[str, np.ndarray]:
    """
    Evaluates matrix correlation across different DAC bit resolutions.

    Parameters:
        mesh: MZI mesh instance with forward(thetas) method.
        thetas: Nominal phase angles (1D array).
        target: Target real matrix (N x N).
        bit_depths: Sequence of DAC bit depths to test.

    Returns:
        Dictionary containing:
        - 'bits': Array of bit depths tested.
        - 'corrs': Array of corresponding correlation values.
    """
    corrs = []
    for b in bit_depths:
        q_th = apply_dac_quantization(thetas, bits=b)
        M_actual = mesh.forward(q_th)
        c = figure_of_merit_corr(target, M_actual)
        corrs.append(c)
    return {
        "bits": np.array(bit_depths),
        "corrs": np.array(corrs),
    }
