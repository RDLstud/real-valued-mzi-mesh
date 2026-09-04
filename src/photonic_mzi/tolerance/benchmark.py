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
) -> Dict[str, np.ndarray]:
    """
    Compares the phase noise resilience of Type 0 (Coherent SVD) vs Type 3 (Incoherent).

    Parameters:
        target: Target real matrix (N x N).
        noise_stds: Sequence of phase noise standard deviations (radians).
        num_trials: Monte Carlo iterations per noise level.
        seed: Random seed.

    Returns:
        Dictionary containing:
        - 'stds': Array of standard deviations.
        - 'type0_mean', 'type0_std': Mean and std correlation for Type 0.
        - 'type3_mean', 'type3_std': Mean and std correlation for Type 3.
    """
    rng = np.random.default_rng(seed)
    N = target.shape[0]

    # Setup Type 0: SVD decomposition of real matrix T = U @ Sigma @ V^T
    U, s, Vt = np.linalg.svd(target)
    type0_mesh = Type0MZIMesh(N)

    # Fit U and V unitary Clements parameters for Type 0
    def fit_unitary(target_U, max_it=120, n_tries=4):
        def cost(p):
            half = len(p) // 2
            th, ph = p[:half], p[half:]
            U_act = type0_mesh._build_unitary(th, ph)
            return float(np.linalg.norm(target_U - U_act))

        best_p = None
        best_cost = float("inf")
        for _ in range(n_tries):
            init_p = rng.uniform(0, 2 * np.pi, size=2 * (N ** 2))
            res = minimize(cost, init_p, method="L-BFGS-B", options={"maxiter": max_it})
            if res.fun < best_cost:
                best_cost = res.fun
                best_p = res.x
        half = len(best_p) // 2
        return best_p[:half], best_p[half:]

    th_u, ph_u = fit_unitary(U)
    th_v, ph_v = fit_unitary(Vt.T)

    # Setup Type 3: Fit target using Type 3 mesh with multi-start
    type3_mesh = Type3MZIMesh(N)
    fit_t3 = fit_target_matrix(target, mesh_type="type3", method="scipy", max_iter=200, n_restarts=6)
    thetas_t3 = fit_t3["thetas"]

    t0_means, t0_stds = [], []
    t3_means, t3_stds = [], []

    for sigma in noise_stds:
        corrs_0 = []
        corrs_3 = []
        for _ in range(num_trials):
            if sigma > 0.0:
                n_th_u = apply_phase_noise(th_u, sigma, rng=rng)
                n_ph_u = apply_phase_noise(ph_u, sigma, rng=rng)
                n_th_v = apply_phase_noise(th_v, sigma, rng=rng)
                n_ph_v = apply_phase_noise(ph_v, sigma, rng=rng)
                n_th_3 = apply_phase_noise(thetas_t3, sigma, rng=rng)
            else:
                n_th_u, n_ph_u = th_u, ph_u
                n_th_v, n_ph_v = th_v, ph_v
                n_th_3 = thetas_t3

            # Type 0 forward
            M0_complex = type0_mesh.forward(n_th_u, n_ph_u, s, n_th_v, n_ph_v)
            M0_real = np.real(M0_complex)
            corrs_0.append(figure_of_merit_corr(target, M0_real))

            # Type 3 forward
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
