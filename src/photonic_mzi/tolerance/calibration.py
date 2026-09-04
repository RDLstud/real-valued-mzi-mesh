"""
Photonic Benchmark & In-Situ Calibration Routines
=================================================
Provides experimental routines for:
- Statistical Monte Carlo phase noise evaluations.
- DAC resolution sweeps.
- Coupler imbalance open-loop vs. in-situ calibration (Wu et al. Fig. 5A).
- Architectural benchmark: Type 0 (Coherent SVD) vs. Type 3 (Incoherent Simplified).
"""

from typing import Dict, Any, Sequence, Optional
import numpy as np
from scipy.optimize import minimize

from ..mesh_type0 import Type0MZIMesh
from ..mesh_type3 import Type3MZIMesh
from ..optimizer import figure_of_merit_corr, fit_target_matrix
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


def evaluate_coupler_imbalance_robustness(
    target: np.ndarray,
    epsilons: Sequence[float],
    alpha: float = 0.94,
    method: str = "scipy",
    max_iter: int = 150,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """
    Reproduces the central finding of Wu et al. 2023 (Fig. 5A):
    Compares:
    1. Open-loop performance: phases optimized for ideal couplers (eps=0, alpha=1.0)
       deployed directly onto a chip with fabrication errors (eps, alpha).
    2. In-situ calibrated performance: phases optimized directly with the physical
       imperfect mesh (eps, alpha), showing that tuning absorbs the fabrication defect.
    """
    np.random.seed(seed)
    N = target.shape[0]
    
    # 1. Obtain nominal ideal phases (at eps=0, alpha=1.0) with multi-start
    ideal_fit = fit_target_matrix(
        target, mesh_type="type3", method=method, max_iter=max_iter, alpha=1.0, epsilon=0.0, n_restarts=6
    )
    nominal_thetas = ideal_fit["thetas"]
    
    open_loop_corrs = []
    in_situ_corrs = []
    current_thetas = nominal_thetas.copy()
    
    for eps in epsilons:
        # Hardware with imperfection
        physical_mesh = Type3MZIMesh(N, alpha=alpha, epsilon=eps)
        
        # Open-loop test (nominal phases deployed directly onto imperfect hardware)
        M_open = physical_mesh.forward(nominal_thetas)
        open_loop_corrs.append(figure_of_merit_corr(target, M_open))
        
        # In-situ calibration: warm-start tracking from current_thetas to model physical calibration
        insitu_fit = fit_target_matrix(
            target,
            mesh_type="type3",
            method=method,
            max_iter=max_iter,
            alpha=alpha,
            epsilon=eps,
            init_thetas=current_thetas,
        )
        in_situ_corrs.append(insitu_fit["corr"])
        current_thetas = insitu_fit["thetas"].copy()
        
    return {
        "epsilons": np.array(epsilons),
        "open_loop_corrs": np.array(open_loop_corrs),
        "in_situ_corrs": np.array(in_situ_corrs),
    }


def compare_type0_vs_type3_phase_noise(
    target: np.ndarray,
    noise_stds: Sequence[float],
    num_trials: int = 20,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """
    Compares the phase noise resilience of:
    - Conventional Coherent Type 0 SVD Mesh (2N^2 phase shifters, coherent field detection)
    - Proposed Incoherent Type 3 Mesh (N^2 phase shifters, incoherent power subtraction)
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
            # Noisy Type 0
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
