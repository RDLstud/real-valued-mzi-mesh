"""
Photonic Hardware Tolerance & Noise Analysis Module
===================================================
Models physical imperfections, thermal noise, DAC quantization,
and foundry fabrication errors for integrated MZI meshes (Wu et al. 2023).
"""

from typing import Dict, Any, Sequence, Optional, Tuple
import numpy as np
from scipy.optimize import minimize

from .mesh_type0 import Type0MZIMesh
from .mesh_type3 import Type3MZIMesh
from .optimizer import figure_of_merit_corr, fit_target_matrix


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


def apply_thermal_crosstalk(
    thetas: np.ndarray,
    coupling_coeff: float = 0.05,
) -> np.ndarray:
    """
    Models nearest-neighbor thermal crosstalk between adjacent thermo-optic phase shifters:
    theta_i_eff = theta_i + c * (theta_{i-1} + theta_{i+1})
    
    Parameters:
        thetas: Commanded phase angles in radians.
        coupling_coeff: Thermal crosstalk coupling coefficient (typical 0.01 - 0.10).
        
    Returns:
        Effective phase angles after thermal spreading.
    """
    if coupling_coeff <= 0.0 or len(thetas) < 2:
        return thetas.copy()
        
    n = len(thetas)
    eff = thetas.copy()
    
    # Boundary elements have single neighbor
    eff[0] = thetas[0] + coupling_coeff * thetas[1]
    eff[-1] = thetas[-1] + coupling_coeff * thetas[-2]
    
    # Interior elements
    if n > 2:
        eff[1:-1] = thetas[1:-1] + coupling_coeff * (thetas[:-2] + thetas[2:])
        
    return np.mod(eff, 2.0 * np.pi)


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
        mesh: MZI mesh instance (e.g. Type3MZIMesh).
        thetas: Pre-optimized phase angles.
        target: Target matrix T.
        noise_stds: List of noise standard deviations (in radians) to evaluate.
        num_trials: Number of Monte Carlo trials per noise level.
        seed: Random seed for reproducibility.
        
    Returns:
        Dict with keys: 'stds', 'mean_corr', 'std_corr', 'min_corr', 'max_corr'.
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
        mesh: MZI mesh instance.
        thetas: Pre-optimized continuous phase angles.
        target: Target matrix T.
        bit_depths: Sequence of DAC bit resolutions.
        
    Returns:
        Dict with keys: 'bits', 'corrs'.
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


def evaluate_thermal_crosstalk(
    mesh: Any,
    thetas: np.ndarray,
    target: np.ndarray,
    crosstalk_coeffs: Sequence[float],
) -> Dict[str, np.ndarray]:
    """
    Evaluates matrix correlation under varying thermal crosstalk coupling strengths.
    """
    corrs = []
    for c in crosstalk_coeffs:
        ct_th = apply_thermal_crosstalk(thetas, coupling_coeff=c)
        M_actual = mesh.forward(ct_th)
        corrs.append(figure_of_merit_corr(target, M_actual))
    return {
        "coeffs": np.array(crosstalk_coeffs),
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
       
    Parameters:
        target: Target real matrix T.
        epsilons: List of coupler splitting imbalances (e.g. 0.0, 0.05, 0.10, 0.15, 0.20).
        alpha: MZI transmission factor.
        method: Optimizer algorithm ('scipy' or 'pso').
        max_iter: Optimization iterations.
        seed: Random seed.
        
    Returns:
        Dict with keys: 'epsilons', 'open_loop_corrs', 'in_situ_corrs'.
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
    
    Parameters:
        target: Target real matrix T (N x N).
        noise_stds: Sequence of noise standard deviations in radians.
        num_trials: Number of Monte Carlo trials per noise level.
        seed: Random seed.
        
    Returns:
        Dict with keys: 'stds', 'type0_mean', 'type0_std', 'type3_mean', 'type3_std'.
    """
    rng = np.random.default_rng(seed)
    N = target.shape[0]
    
    # Setup Type 0: SVD decomposition of real matrix T = U @ Sigma @ V^T
    U, s, Vt = np.linalg.svd(target)
    type0_mesh = Type0MZIMesh(N)
    
    # We fit U and V unitary Clements parameters for Type 0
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
            # Coherent detection extracts real part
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


def build_thermal_crosstalk_matrix(
    num_shifters: int,
    coupling_coeff: float = 0.05,
    decay: float = 0.3,
) -> np.ndarray:
    """
    Constructs the thermal crosstalk matrix C for integrated thermo-optic phase shifters.
    C_ij represents the thermal coupling from heater j to heater i.
    theta_effective = (I + C) @ theta_commanded.
    """
    if coupling_coeff <= 0.0:
        return np.zeros((num_shifters, num_shifters), dtype=float)
    C = np.zeros((num_shifters, num_shifters), dtype=float)
    for i in range(num_shifters):
        for j in range(num_shifters):
            if i != j:
                dist = abs(i - j)
                C[i, j] = coupling_coeff * (decay ** (dist - 1))
    return C


def compensate_thermal_crosstalk(
    target_thetas: np.ndarray,
    coupling_coeff: float = 0.05,
    decay: float = 0.3,
) -> np.ndarray:
    """
    Computes pre-compensated phase shifter commands theta_command to cancel
    thermal diffusion on chip:
    theta_command = (I + C)^(-1) @ theta_target.
    
    Parameters:
        target_thetas: Desired target phase angles (radians).
        coupling_coeff: Thermal coupling coefficient.
        decay: Decay factor for distant heaters.
        
    Returns:
        Pre-compensated phase angles wrapped to [0, 2*pi).
    """
    if coupling_coeff <= 0.0 or len(target_thetas) < 2:
        return target_thetas.copy()
    n = len(target_thetas)
    C = build_thermal_crosstalk_matrix(n, coupling_coeff=coupling_coeff, decay=decay)
    I_plus_C = np.eye(n) + C
    compensated = np.linalg.solve(I_plus_C, target_thetas)
    return compensated


def compute_optical_loss_and_snr(
    matrix_sizes: Sequence[int] = (4, 8, 16, 32),
    loss_per_mzi_db: float = 0.27,
    p_in_dbm: float = 10.0,
    bandwidth_hz: float = 1e9,
    responsivity: float = 0.8,
    dark_current_na: float = 10.0,
    temperature_k: float = 300.0,
    r_load: float = 50.0,
    p_pi_mw: float = 15.0,
) -> Dict[str, np.ndarray]:
    """
    Calculates optical depth, insertion loss (dB), electrical power,
    and photodetector Signal-to-Noise Ratio (SNR) for Type 0 vs Type 3 meshes.
    
    Physics parameters:
        loss_per_mzi_db: Insertion loss per MZI block (typically 0.25 - 0.35 dB in silicon photonics).
        p_in_dbm: Input laser power in dBm (10 dBm = 10 mW).
        bandwidth_hz: Detection bandwidth in Hz (default 1 GHz).
        responsivity: Photodiode responsivity in A/W (default 0.8 A/W).
        dark_current_na: Photodiode dark current in nA.
        temperature_k: Operating temperature in Kelvin (default 300 K).
        r_load: Load resistance in Ohms (default 50 Ohm).
        p_pi_mw: Power consumption per thermo-optic phase shifter for pi shift (default 15 mW).
    """
    sizes = np.array(matrix_sizes)
    depth_type0 = 2 * sizes + 1
    depth_type3 = sizes + 1
    
    loss_type0_db = depth_type0 * loss_per_mzi_db
    loss_type3_db = depth_type3 * loss_per_mzi_db
    loss_advantage_db = loss_type0_db - loss_type3_db
    
    params_type0 = 2 * (sizes ** 2)
    params_type3 = sizes ** 2
    
    elec_power_type0_w = params_type0 * (0.5 * p_pi_mw * 1e-3)
    elec_power_type3_w = params_type3 * (0.5 * p_pi_mw * 1e-3)
    
    p_in_w = 10.0 ** ((p_in_dbm - 30.0) / 10.0)
    q = 1.602176634e-19
    k_B = 1.380649e-23
    i_dark = dark_current_na * 1e-9
    
    snr_type0_db = []
    snr_type3_db = []
    
    for N, l0_db, l3_db in zip(sizes, loss_type0_db, loss_type3_db):
        p_out_t0 = (p_in_w / N) * (10.0 ** (-l0_db / 10.0))
        p_out_t3 = (p_in_w / N) * (10.0 ** (-l3_db / 10.0))
        
        ip_0 = responsivity * p_out_t0
        ip_3 = responsivity * p_out_t3
        
        sigma_shot_0 = 2.0 * q * (ip_0 + i_dark) * bandwidth_hz
        sigma_shot_3 = 2.0 * q * (ip_3 + i_dark) * bandwidth_hz
        sigma_thermal = (4.0 * k_B * temperature_k * bandwidth_hz) / r_load
        
        var_noise_0 = sigma_shot_0 + sigma_thermal
        var_noise_3 = sigma_shot_3 + sigma_thermal
        
        snr_0 = 10.0 * np.log10(max(1e-12, (ip_0 ** 2) / var_noise_0))
        snr_3 = 10.0 * np.log10(max(1e-12, (ip_3 ** 2) / var_noise_3))
        
        snr_type0_db.append(snr_0)
        snr_type3_db.append(snr_3)
        
    return {
        "sizes": sizes,
        "depth_type0": depth_type0,
        "depth_type3": depth_type3,
        "loss_type0_db": loss_type0_db,
        "loss_type3_db": loss_type3_db,
        "loss_advantage_db": loss_advantage_db,
        "params_type0": params_type0,
        "params_type3": params_type3,
        "elec_power_type0_w": elec_power_type0_w,
        "elec_power_type3_w": elec_power_type3_w,
        "snr_type0_db": np.array(snr_type0_db),
        "snr_type3_db": np.array(snr_type3_db),
    }
