"""
Architectural Benchmark Routines
================================
Provides head-to-head performance benchmarks between:
- Conventional Coherent Type 0 SVD Mesh (Shen/Clements: 2N^2 phase shifters, coherent field detection).
- Proposed Incoherent Type 3 Mesh (Wu et al.: N^2 phase shifters, incoherent power subtraction).
"""

from typing import Dict, Any, Sequence
import numpy as np
from scipy.optimize import minimize

from ..mesh_type0 import Type0MZIMesh
from ..mesh_type3 import Type3MZIMesh
from ..optimizer import figure_of_merit_corr, fit_target_matrix
from .noise import apply_phase_noise


def compare_type0_vs_type3_phase_noise(
    target: np.ndarray,
    noise_stds: Sequence[float],
    num_trials: int = 20,
    seed: int = 42,
    include_lo_drift: bool = False,
) -> Dict[str, np.ndarray]:
    """
    Compares the phase noise resilience of Type 0 (Coherent SVD) vs Type 3 (Incoherent).

    Parameters:
        target: Target real matrix (N x N).
        noise_stds: Sequence of phase noise standard deviations (radians).
        num_trials: Monte Carlo iterations per noise level.
        seed: Random seed.
        include_lo_drift: Whether to include optical Local Oscillator (LO) reference path phase drift.

    Returns:
        Dictionary containing:
        - 'stds': Array of standard deviations.
        - 'type0_mean', 'type0_std': Mean and std correlation for Type 0.
        - 'type3_mean', 'type3_std': Mean and std correlation for Type 3.
    """
    rng = np.random.default_rng(seed)
    N = target.shape[0]

    # Setup Type 0: Fit target using SVD-based Clements parameterization
    type0_mesh = Type0MZIMesh(N)
    fit_t0 = type0_mesh.fit_target_matrix(target, max_iter=250, n_restarts=6, seed=seed)
    thetas_t0 = fit_t0["thetas"]
    sigma_svd = fit_t0["sigma"]

    # Setup Type 3: Fit target using Type 3 mesh with multi-start
    type3_mesh = Type3MZIMesh(N)
    fit_t3 = fit_target_matrix(target, mesh_type="type3", method="scipy", max_iter=250, n_restarts=6)
    thetas_t3 = fit_t3["thetas"]

    t0_means, t0_stds = [], []
    t3_means, t3_stds = [], []

    for sigma in noise_stds:
        corrs_0 = []
        corrs_3 = []
        for _ in range(num_trials):
            if sigma > 0.0:
                n_th_0 = apply_phase_noise(thetas_t0, sigma, rng=rng)
                n_th_3 = apply_phase_noise(thetas_t3, sigma, rng=rng)
                lo_noise = float(rng.normal(0.0, sigma)) if include_lo_drift else 0.0
            else:
                n_th_0 = thetas_t0
                n_th_3 = thetas_t3
                lo_noise = 0.0

            # Type 0 forward (coherent detection: real part of field)
            M0_complex = type0_mesh.forward(n_th_0, sigma=sigma_svd, lo_drift=lo_noise)
            M0_real = np.real(M0_complex)
            corrs_0.append(figure_of_merit_corr(target, M0_real))

            # Type 3 forward (incoherent differential power detection)
            M3 = type3_mesh.forward(n_th_3)
            corrs_3.append(figure_of_merit_corr(target, M3))

        t0_means.append(float(np.mean(corrs_0)))
        t0_stds.append(float(np.std(corrs_0)))
        t3_means.append(float(np.mean(corrs_3)))
        t3_stds.append(float(np.std(corrs_3)))

    return {
        "stds": np.array(noise_stds),
        "type0_mean": np.array(t0_means),
        "type0_std": np.array(t0_stds),
        "type3_mean": np.array(t3_means),
        "type3_std": np.array(t3_stds),
    }

