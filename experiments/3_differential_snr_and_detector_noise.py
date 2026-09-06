#!/usr/bin/env python3
"""
Experiment 3: Incoherent Differential Detection Specifics & Photodetector Noise
================================================================================
1. Evaluates the "small difference of large numbers" limitation in Type 3:
   Output SNR vs. element magnitude |T_ij| compared to Type 0 coherent readout.
2. Models realistic photodetector noise:
   - Shot noise: sigma_shot^2 = 2 * q * R * (P_sig + P_ref) * Delta_f
   - Thermal/dark noise: sigma_dark^2 = i_dark^2 * Delta_f
   - Detector path mismatch / common-mode leakage: delta_r
3. Evaluates achievable optical Dynamic Range (DR) vs. input optical power P_in.
4. Evaluates matrix correlation degradation under detector imbalance delta_r.
"""

import sys
import time
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

# Add src to python path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from photonic_mzi import (
    Type0MZIMesh,
    Type3MZIMesh,
    fit_target_matrix,
    figure_of_merit_corr,
)


def run_experiment_3(
    N: int = 4,
    seed: int = 42,
    output_dir: str = "report/Images",
):
    print("=" * 75)
    print("EXPERIMENT 3: INCOHERENT DIFFERENTIAL DETECTION & DETECTOR NOISE MODEL")
    print(f"Matrix Dimension: {N}x{N} | Seed: {seed}")
    print("=" * 75)

    rng = np.random.default_rng(seed)
    T_target = rng.uniform(-0.5, 0.5, size=(N, N))
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # Physical Optoelectronic Constants
    q = 1.602e-19         # Electron charge (C)
    R = 0.90              # Photodiode responsivity (A/W) at 1550 nm
    Delta_f = 10e9        # Receiver bandwidth (10 GHz)
    i_dark_density = 1e-11 # Dark current / TIA noise density: 10 pA / sqrt(Hz)
    sigma_dark = i_dark_density * np.sqrt(Delta_f) # ~1.0 uA RMS thermal noise
    P_LO_mW = 5.0         # Local Oscillator power for Type 0 (5 mW = +7 dBm)
    P_LO = P_LO_mW * 1e-3

    # Nominal Input Power: 1 mW (0 dBm)
    P_in_nom = 1e-3

    # 1. Fit target matrix on both architectures
    print("\n[1/4] Fitting target matrix on Type 0 and Type 3...")
    mesh0 = Type0MZIMesh(N)
    fit_0 = mesh0.fit_target_matrix(T_target, max_iter=250, n_restarts=6, seed=seed)
    thetas_0 = fit_0["thetas"]
    sigma_svd = fit_0["sigma"]

    mesh3 = Type3MZIMesh(N)
    fit_3 = fit_target_matrix(T_target, mesh_type="type3", method="scipy", max_iter=250, n_restarts=6)
    thetas_3 = fit_3["thetas"]

    # =========================================================================
    # PART 1: Output SNR vs. Matrix Element Magnitude |T_ij|
    # =========================================================================
    print("\n[2/4] Evaluating Output SNR vs. Matrix Element Magnitude |T_ij|...")
    # Sweep element magnitude |T| from 1e-3 to 1.0 (log scale)
    mag_sweep = np.logspace(-3, 0, 50)
    
    # In Type 3: P_sig = (|T|/2 + P_bias), P_ref = P_bias
    # For a typical normalized unitary, background unistochastic bias is ~ 1/(N+1) = 0.20
    P_bias = 0.20 * P_in_nom
    
    snr_t3_list = []
    snr_t0_list = []
    rel_err_t3 = []
    rel_err_t0 = []
    
    delta_r = 0.01  # 1% detector responsivity mismatch

    for mag in mag_sweep:
        # --- Type 3 Incoherent Differential ---
        P_sig = (P_bias + 0.5 * mag * P_in_nom)
        P_ref = (P_bias - 0.5 * mag * P_in_nom)
        # Signal photocurrent
        I_sig_3 = R * (P_sig - P_ref)  # = R * P_in * mag
        # Noise variance: shot noise from both arms + 2*thermal noise
        var_shot_3 = 2 * q * R * (P_sig + P_ref) * Delta_f
        var_dark_3 = 2 * (sigma_dark ** 2)
        # Common-mode leakage from path mismatch
        I_leakage_3 = R * delta_r * (P_sig + P_ref)
        var_tot_3 = var_shot_3 + var_dark_3 + (I_leakage_3 ** 2)
        snr_3 = (I_sig_3 ** 2) / var_tot_3
        snr_t3_list.append(10.0 * np.log10(max(snr_3, 1e-12)))
        rel_err_3 = np.sqrt(var_tot_3) / (abs(I_sig_3) + 1e-12)
        rel_err_t3.append(rel_err_3)

        # --- Type 0 Coherent Homodyne ---
        P_s_0 = (mag ** 2) * P_in_nom / N  # optical power per mode
        I_sig_0 = 2 * R * np.sqrt(P_s_0 * P_LO)
        var_shot_0 = 2 * q * R * P_LO * Delta_f  # LO shot noise dominated
        var_dark_0 = 2 * (sigma_dark ** 2)
        var_tot_0 = var_shot_0 + var_dark_0
        snr_0 = (I_sig_0 ** 2) / var_tot_0
        snr_t0_list.append(10.0 * np.log10(max(snr_0, 1e-12)))
        rel_err_0 = np.sqrt(var_tot_0) / (abs(I_sig_0) + 1e-12)
        rel_err_t0.append(rel_err_0)

    # =========================================================================
    # PART 2: Achievable Dynamic Range vs. Input Power P_in
    # =========================================================================
    print("\n[3/4] Evaluating Dynamic Range vs. Input Optical Power P_in...")
    p_in_dbm_sweep = np.linspace(-30, 10, 41)  # -30 dBm (1 uW) to +10 dBm (10 mW)
    p_in_watts = 1e-3 * (10.0 ** (p_in_dbm_sweep / 10.0))

    dr_t3 = []
    dr_t0 = []

    for P_in in p_in_watts:
        # Full-scale signal (|T| = 1.0)
        P_b = 0.20 * P_in
        I_fs_3 = R * P_in
        v_noise_3 = 2 * q * R * (2 * P_b) * Delta_f + 2 * (sigma_dark ** 2)
        snr_fs_3 = (I_fs_3 ** 2) / v_noise_3
        dr_t3.append(10.0 * np.log10(max(snr_fs_3, 1.0)))

        # Type 0 full scale
        P_s_fs = P_in / N
        I_fs_0 = 2 * R * np.sqrt(P_s_fs * P_LO)
        v_noise_0 = 2 * q * R * P_LO * Delta_f + 2 * (sigma_dark ** 2)
        snr_fs_0 = (I_fs_0 ** 2) / v_noise_0
        dr_t0.append(10.0 * np.log10(max(snr_fs_0, 1.0)))

    # =========================================================================
    # PART 3: Sensitivity to Detector Responsivity Imbalance delta_r
    # =========================================================================
    print("\n[4/4] Evaluating Matrix Correlation vs. Detector Responsivity Imbalance delta_r...")
    delta_r_sweep = np.linspace(0.0, 0.05, 11)  # 0% to 5% mismatch
    corr_mismatch_3 = []

    M_coh_3 = mesh3.forward_coherent(thetas_3)
    # Output port powers: P_k = sum_j |a_kj|^2
    for dr in delta_r_sweep:
        # Imperfect subtraction: M_ij = (1 + dr)*|a_{i+1, j}|^2 - (1 - dr)*|a_{1, j}|^2
        M_imp = np.zeros((N, N))
        for i in range(N):
            for j in range(N):
                p_sig = np.abs(M_coh_3[i + 1, j]) ** 2
                p_ref = np.abs(M_coh_3[0, j]) ** 2
                M_imp[i, j] = (1.0 + dr) * p_sig - (1.0 - dr) * p_ref
        corr_val = figure_of_merit_corr(T_target, M_imp)
        corr_mismatch_3.append(corr_val)

    # =========================================================================
    # PLOTTING: 4-Panel Figure
    # =========================================================================
    fig = plt.figure(figsize=(16, 12), dpi=300)

    # Subplot 1: Output SNR vs Element Magnitude
    ax1 = fig.add_subplot(2, 2, 1)
    ax1.plot(mag_sweep, snr_t3_list, color="#1f77b4", lw=2.4, label="Type 3 (Incoherent Balanced BPD)")
    ax1.plot(mag_sweep, snr_t0_list, color="#ff7f0e", lw=2.4, linestyle="--", label="Type 0 (Coherent Homodyne w/ LO)")
    ax1.set_xscale("log")
    ax1.set_title(r"(A) Output SNR vs. Target Element Magnitude $|T_{ij}|$", fontsize=12, fontweight="bold")
    ax1.set_xlabel(r"Matrix Element Magnitude $|T_{ij}|$", fontsize=11)
    ax1.set_ylabel("Output Electrical SNR (dB)", fontsize=11)
    ax1.grid(True, which="both", linestyle=":", alpha=0.6)
    ax1.legend(loc="lower right", framealpha=0.9, fontsize=9.5)

    # Subplot 2: Relative Error vs Element Magnitude (Divergence near zero)
    ax2 = fig.add_subplot(2, 2, 2)
    ax2.plot(mag_sweep, rel_err_t3, color="#1f77b4", lw=2.4, label="Type 3 (Diverges near zero)")
    ax2.plot(mag_sweep, rel_err_t0, color="#ff7f0e", lw=2.4, linestyle="--", label="Type 0 (Flat relative error)")
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_title(r"(B) Relative Estimation Error $\sigma_{noise} / |I_{sig}|$", fontsize=12, fontweight="bold")
    ax2.set_xlabel(r"Matrix Element Magnitude $|T_{ij}|$", fontsize=11)
    ax2.set_ylabel("Relative Error (log scale)", fontsize=11)
    ax2.grid(True, which="both", linestyle=":", alpha=0.6)
    ax2.legend(loc="upper right", framealpha=0.9, fontsize=9.5)

    # Subplot 3: Dynamic Range vs Input Optical Power
    ax3 = fig.add_subplot(2, 2, 3)
    ax3.plot(p_in_dbm_sweep, dr_t3, color="#1f77b4", lw=2.4, label="Type 3 Dynamic Range (dB)")
    ax3.plot(p_in_dbm_sweep, dr_t0, color="#ff7f0e", lw=2.4, linestyle="--", label="Type 0 Dynamic Range (dB)")
    ax3.set_title(r"(C) Achievable Dynamic Range vs. Input Power $P_{in}$", fontsize=12, fontweight="bold")
    ax3.set_xlabel(r"Input Optical Power $P_{in}$ (dBm)", fontsize=11)
    ax3.set_ylabel("Dynamic Range (dB)", fontsize=11)
    ax3.grid(True, alpha=0.4)
    ax3.legend(loc="lower right", framealpha=0.9, fontsize=9.5)

    # Subplot 4: Matrix Correlation vs Responsivity Imbalance
    ax4 = fig.add_subplot(2, 2, 4)
    ax4.plot(delta_r_sweep * 100, corr_mismatch_3, "o-", color="#d62728", lw=2.2, ms=6)
    ax4.axhline(0.99, color="gray", linestyle=":", lw=1.2, label="0.99 high-fidelity threshold")
    ax4.set_title(r"(D) Type 3 Sensitivity to Detector Imbalance $\delta_r$", fontsize=12, fontweight="bold")
    ax4.set_xlabel(r"Photodiode Responsivity Imbalance $\delta_r$ (%)", fontsize=11)
    ax4.set_ylabel(r"Matrix Fidelity $\mathrm{corr}(T, M)$", fontsize=11)
    ax4.set_ylim(0.85, 1.005)
    ax4.grid(True, alpha=0.4)
    ax4.legend(loc="lower left", framealpha=0.9, fontsize=9.5)

    plt.tight_layout()
    fig_file = out_path / "exp3_differential_snr.png"
    plt.savefig(fig_file, bbox_inches="tight")
    plt.close()
    print(f"\n[+] Experiment 3 complete! Plot saved to: {fig_file.resolve()}")

    return {
        "mag_sweep": mag_sweep,
        "snr_t3": snr_t3_list,
        "snr_t0": snr_t0_list,
        "dr_t3": dr_t3,
        "dr_t0": dr_t0,
        "delta_r_sweep": delta_r_sweep,
        "corr_mismatch_3": corr_mismatch_3,
    }


if __name__ == "__main__":
    run_experiment_3()
