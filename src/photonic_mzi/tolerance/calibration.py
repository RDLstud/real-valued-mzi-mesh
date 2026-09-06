"""
Coupler Imbalance Tolerance & In-Situ Calibration
=================================================
Implements chip-in-the-loop calibration and fabrication tolerance evaluations:
- In-situ tuning on imperfect physical hardware (Wu et al. 2023).
- Directional coupler splitting ratio imbalance robustness (Open-loop vs In-situ comparison, Fig. 5A).
"""

from typing import Dict, Any, Sequence, Optional
import numpy as np
from scipy.optimize import minimize

from ..mesh_type3 import Type3MZIMesh
from ..optimizer import figure_of_merit_corr, fit_target_matrix, ParticleSwarmOptimizer


def calibrate_in_situ(
    chip_mesh: Any,
    target: np.ndarray,
    init_thetas: Optional[np.ndarray] = None,
    method: str = "scipy",
    max_iter: int = 150,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Performs in-situ chip-in-the-loop calibration on an imperfect physical/simulated mesh.

    The optimizer adjusts phase shifters strictly by probing the optical output
    (chip_mesh.forward(thetas)) and measuring the objective function:
        loss = 1 - corr(target, M_measured)
    without requiring prior knowledge of individual coupler imbalances or waveguide losses.
    As demonstrated in Wu et al. 2023, in-situ tuning absorbs static fabrication defects.

    Parameters:
        chip_mesh: Photonic mesh instance representing the physical chip (imperfect couplers, loss).
        target: Target real matrix (N x N).
        init_thetas: Initial phase settings (e.g. nominal theoretical phases). If None, random init.
        method: Optimization algorithm ('scipy' [L-BFGS-B] or 'pso').
        max_iter: Maximum calibration iterations.
        seed: Random seed for reproducibility (used for PSO or random initial guess).

    Returns:
        Dictionary containing:
        - 'thetas': Calibrated optimal phase angles wrapped in [0, 2*pi).
        - 'M_actual': Calibrated output matrix.
        - 'corr': Final cosine correlation metric corr(target, M_actual).
        - 'loss': Final optimization loss (1 - corr).
        - 'scaling_alpha': Least-squares optimal hardware scaling factor.
    """
    num_params = chip_mesh.num_params
    bounds = [(0.0, 2.0 * np.pi) for _ in range(num_params)]

    def chip_loss(th: np.ndarray) -> float:
        M_meas = chip_mesh.forward(th)
        return 1.0 - figure_of_merit_corr(target, M_meas)

    if method == "pso":
        pso = ParticleSwarmOptimizer(num_particles=40, seed=seed)
        best_thetas, best_loss = pso.optimize(chip_loss, num_params, max_iter=max_iter)
    elif init_thetas is not None:
        x0 = np.mod(np.asarray(init_thetas).ravel(), 2.0 * np.pi)
        res = minimize(chip_loss, x0, bounds=bounds, method="L-BFGS-B", options={"maxiter": max_iter})
        best_thetas = res.x
        best_loss = res.fun
    else:
        rng = np.random.default_rng(seed)
        x0 = rng.uniform(0.0, 2.0 * np.pi, size=num_params)
        res = minimize(chip_loss, x0, bounds=bounds, method="L-BFGS-B", options={"maxiter": max_iter})
        best_thetas = res.x
        best_loss = res.fun

    best_thetas = np.mod(best_thetas, 2.0 * np.pi)
    M_calibrated = chip_mesh.forward(best_thetas)
    final_corr = figure_of_merit_corr(target, M_calibrated)

    # Least-squares optimal scaling alpha = Tr(target^T M) / ||M||_F^2
    norm_m_sq = float(np.sum(M_calibrated ** 2))
    scaling_alpha = float(np.trace(target.T @ M_calibrated) / norm_m_sq) if norm_m_sq > 1e-12 else 1.0

    return {
        "thetas": best_thetas,
        "M_actual": M_calibrated,
        "corr": final_corr,
        "loss": 1.0 - final_corr,
        "scaling_alpha": scaling_alpha,
    }


def evaluate_coupler_imbalance_robustness(
    target: np.ndarray,
    epsilons: Sequence[float],
    thetas: Optional[np.ndarray] = None,
    alpha: float = 0.94,
    method: str = "scipy",
    max_iter: int = 150,
    seed: int = 42,
    warm_start_tracking: bool = True,
) -> Dict[str, np.ndarray]:
    """
    Reproduces the central finding of Wu et al. 2023 (Fig. 5A):
    Compares:
    1. Open-loop performance: phases optimized for ideal couplers (eps=0, alpha=1.0)
       deployed directly onto a chip with fabrication errors (eps, alpha).
    2. In-situ calibrated performance: phases optimized directly with the physical
       imperfect mesh (eps, alpha) via chip-in-the-loop tuning.

    Parameters:
        target: Target real matrix (N x N).
        epsilons: Sequence of coupler power splitting imbalances epsilon to evaluate.
        thetas: Optional nominal ideal phase angles. If None, fitted automatically.
        alpha: Waveguide transmission factor (alpha = 0.94 corresponds to ~0.27 dB/MZI).
        method: Optimizer for calibration ('scipy' or 'pso').
        max_iter: Max iterations per calibration run.
        seed: Random seed for reproducibility.
        warm_start_tracking: If True, tracks phases continuously across epsilons.

    Returns:
        Dictionary containing:
        - 'epsilons': Evaluated epsilon values.
        - 'open_loop_corrs': Array of open-loop correlation values.
        - 'in_situ_corrs': Array of in-situ calibrated correlation values.
    """
    np.random.seed(seed)
    N = target.shape[0]

    # 1. Obtain nominal ideal phases (at eps=0, alpha=1.0)
    if thetas is not None:
        nominal_thetas = thetas.copy()
    else:
        ideal_fit = fit_target_matrix(
            target, mesh_type="type3", method=method, max_iter=max_iter, alpha=1.0, epsilon=0.0, n_restarts=6
        )
        nominal_thetas = ideal_fit["thetas"]

    open_loop_corrs = []
    in_situ_corrs = []
    current_thetas = nominal_thetas.copy()

    for eps in epsilons:
        # Hardware instance with physical defects
        physical_mesh = Type3MZIMesh(N, alpha=alpha, epsilon=eps)

        # Open-loop test (nominal phases applied directly to imperfect hardware)
        M_open = physical_mesh.forward(nominal_thetas)
        open_loop_corrs.append(figure_of_merit_corr(target, M_open))

        # In-situ calibration: calibrate directly on the physical_mesh
        calib_res = calibrate_in_situ(
            physical_mesh,
            target,
            init_thetas=current_thetas if warm_start_tracking else nominal_thetas,
            method=method,
            max_iter=max_iter,
            seed=seed,
        )
        in_situ_corrs.append(calib_res["corr"])

        if warm_start_tracking:
            current_thetas = calib_res["thetas"].copy()

    return {
        "epsilons": np.array(epsilons),
        "open_loop_corrs": np.array(open_loop_corrs),
        "in_situ_corrs": np.array(in_situ_corrs),
    }


__all__ = [
    "calibrate_in_situ",
    "evaluate_coupler_imbalance_robustness",
]
