#!/usr/bin/env python3
"""
Experiment 1: Crossed Error Heatmaps & Systematic vs. Random Imbalance
======================================================================
1. 2D Heatmap: Phase noise sigma_theta vs. Coupler imbalance epsilon
   for Type 0 (Coherent SVD) vs Type 3 (Simplified Incoherent).
2. 2D Heatmap: DAC bits vs. Phase noise sigma_theta (identifying the
   noise-limited vs. quantization-limited transition).
3. Systematic vs. Random Coupler Imbalance comparison.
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
    apply_phase_noise,
    apply_dac_quantization,
    generate_random_coupler_imperfections,
)


def run_experiment_1(
    N: int = 4,
    seed: int = 42,
    output_dir: str = "report/Images",
    num_trials: int = 15,
):
    print("=" * 75)
    print("EXPERIMENT 1: CROSSED ERROR HEATMAPS & SYSTEMATIC VS RANDOM IMBALANCE")
    print(f"Matrix Dimension: {N}x{N} | Seed: {seed} | Monte Carlo trials: {num_trials}")
    print("=" * 75)

    rng = np.random.default_rng(seed)
    T_target = rng.uniform(-0.5, 0.5, size=(N, N))

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # 1. Fit nominal matrices on ideal hardware
    print("\n[1/3] Compiling target matrix on ideal Type 0 and Type 3 meshes...")
    t0 = time.time()
    mesh0_ideal = Type0MZIMesh(N)
    fit_0 = mesh0_ideal.fit_target_matrix(T_target, max_iter=250, n_restarts=6, seed=seed)
    thetas_0 = fit_0["thetas"]
    sigma_svd = fit_0["sigma"]
    print(f"   Type 0 fit in {time.time()-t0:.2f}s | corr = {fit_0['corr']:.5f}")

    t0 = time.time()
    fit_3 = fit_target_matrix(T_target, mesh_type="type3", method="scipy", max_iter=250, n_restarts=6)
    thetas_3 = fit_3["thetas"]
    print(f"   Type 3 fit in {time.time()-t0:.2f}s | corr = {fit_3['corr']:.5f}")

    # =========================================================================
    # PART 1: 2D Heatmap (Phase Noise sigma vs Coupler Imbalance epsilon)
    # =========================================================================
    print("\n[2/3] Computing 2D Error Heatmaps (sigma_theta vs epsilon)...")
    sigma_vals = np.linspace(0.0, 0.15, 9)       # ~0 to 8.6 degrees
    eps_vals = np.linspace(0.0, 0.16, 9)         # 50:50 to 58:42 split

    grid_t0 = np.zeros((len(sigma_vals), len(eps_vals)))
    grid_t3 = np.zeros((len(sigma_vals), len(eps_vals)))

    for i, sig in enumerate(sigma_vals):
        for j, eps in enumerate(eps_vals):
            mesh0_imp = Type0MZIMesh(N, epsilon=eps)
            mesh3_imp = Type3MZIMesh(N, epsilon=eps)
            
            c0_list = []
            c3_list = []
            for _ in range(num_trials):
                # Type 0 evaluation
                noisy_th0 = apply_phase_noise(thetas_0, sig, rng=rng)
                M0 = mesh0_imp.forward(noisy_th0, sigma=sigma_svd)
                c0_list.append(figure_of_merit_corr(T_target, np.real(M0)))
                
                # Type 3 evaluation
                noisy_th3 = apply_phase_noise(thetas_3, sig, rng=rng)
                M3 = mesh3_imp.forward(noisy_th3)
                c3_list.append(figure_of_merit_corr(T_target, M3))
                
            grid_t0[i, j] = np.mean(c0_list)
            grid_t3[i, j] = np.mean(c3_list)
        print(f"   Completed sigma = {sig*180/np.pi:.2f} deg row...")

    # =========================================================================
    # PART 2: 2D Heatmap (DAC Bits vs Phase Noise sigma) for Type 3
    # =========================================================================
    print("\n[3/3] Computing DAC Bits x Phase Noise Heatmap...")
    dac_bits = np.array([4, 5, 6, 7, 8, 9, 10, 12, 14, 16])
    grid_dac = np.zeros((len(sigma_vals), len(dac_bits)))

    mesh3_ideal = Type3MZIMesh(N)
    for i, sig in enumerate(sigma_vals):
        for j, b in enumerate(dac_bits):
            q_thetas = apply_dac_quantization(thetas_3, bits=int(b))
            c_list = []
            for _ in range(num_trials):
                noisy_q = apply_phase_noise(q_thetas, sig, rng=rng)
                M_out = mesh3_ideal.forward(noisy_q)
                c_list.append(figure_of_merit_corr(T_target, M_out))
            grid_dac[i, j] = np.mean(c_list)

    # =========================================================================
    # PART 3: Systematic vs. Random Imbalance Sweep
    # =========================================================================
    print("\nComputing Systematic vs Random Coupler Imbalance curves...")
    eps_sweep = np.linspace(0.0, 0.20, 9)
    corr_sys_0, corr_sys_3 = [], []
    corr_rnd_0, corr_rnd_3 = [], []

    num_mzis_0 = 2 * (N * (N - 1)) // 2
    num_mzis_3 = N * (N + 1) // 2

    for eps_max in eps_sweep:
        # Systematic: all couplers share identical eps_max
        m0_sys = Type0MZIMesh(N, epsilon=eps_max)
        m3_sys = Type3MZIMesh(N, epsilon=eps_max)
        corr_sys_0.append(figure_of_merit_corr(T_target, np.real(m0_sys.forward(thetas_0, sigma=sigma_svd))))
        corr_sys_3.append(figure_of_merit_corr(T_target, m3_sys.forward(thetas_3)))

        # Random: each coupler gets independent deviation
        c0_rnd_trials, c3_rnd_trials = [], []
        for _ in range(num_trials):
            eps_arr_0 = rng.uniform(-eps_max, eps_max, size=num_mzis_0)
            eps_arr_3 = rng.uniform(-eps_max, eps_max, size=num_mzis_3)
            
            m0_rnd = Type0MZIMesh(N, epsilon=eps_arr_0)
            m3_rnd = Type3MZIMesh(N, epsilon=eps_arr_3)
            c0_rnd_trials.append(figure_of_merit_corr(T_target, np.real(m0_rnd.forward(thetas_0, sigma=sigma_svd))))
            c3_rnd_trials.append(figure_of_merit_corr(T_target, m3_rnd.forward(thetas_3)))
            
        corr_rnd_0.append(np.mean(c0_rnd_trials))
        corr_rnd_3.append(np.mean(c3_rnd_trials))

    # =========================================================================
    # PLOTTING: Comprehensive 4-panel Figure
    # =========================================================================
    fig = plt.figure(figsize=(16, 12), dpi=300)
    sig_deg = sigma_vals * 180.0 / np.pi

    # Subplot 1: Type 0 Heatmap (sigma vs epsilon)
    ax1 = fig.add_subplot(2, 2, 1)
    c1 = ax1.imshow(grid_t0, origin="lower", aspect="auto", cmap="viridis", vmin=0.45, vmax=1.00,
                    extent=[eps_vals[0], eps_vals[-1], sig_deg[0], sig_deg[-1]])
    ax1.set_title("(A) Type 0 (Coherent SVD): Phase Noise vs. Imbalance", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Coupler Splitting Imbalance $\epsilon$", fontsize=11)
    ax1.set_ylabel("Phase Noise $\sigma_\\theta$ (deg)", fontsize=11)
    cb1 = plt.colorbar(c1, ax=ax1)
    cb1.set_label("Matrix Fidelity $\mathrm{corr}(T, M)$", fontsize=10)

    # Subplot 2: Type 3 Heatmap (sigma vs epsilon)
    ax2 = fig.add_subplot(2, 2, 2)
    c2 = ax2.imshow(grid_t3, origin="lower", aspect="auto", cmap="viridis", vmin=0.45, vmax=1.00,
                    extent=[eps_vals[0], eps_vals[-1], sig_deg[0], sig_deg[-1]])
    ax2.set_title("(B) Type 3 (Incoherent): Phase Noise vs. Imbalance", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Coupler Splitting Imbalance $\epsilon$", fontsize=11)
    ax2.set_ylabel("Phase Noise $\sigma_\\theta$ (deg)", fontsize=11)
    cb2 = plt.colorbar(c2, ax=ax2)
    cb2.set_label("Matrix Fidelity $\mathrm{corr}(T, M)$", fontsize=10)

    # Subplot 3: DAC Bits vs Phase Noise Heatmap (Noise-limited vs Quantization-limited)
    ax3 = fig.add_subplot(2, 2, 3)
    c3 = ax3.imshow(grid_dac, origin="lower", aspect="auto", cmap="plasma", vmin=0.60, vmax=1.00,
                    extent=[-0.5, len(dac_bits)-0.5, sig_deg[0], sig_deg[-1]])
    ax3.set_xticks(range(len(dac_bits)))
    ax3.set_xticklabels([str(b) for b in dac_bits])
    ax3.set_title("(C) Type 3: DAC Bits vs. Phase Noise $\sigma_\\theta$ (Resolution Frontier)", fontsize=12, fontweight="bold")
    ax3.set_xlabel("DAC Resolution (Bits)", fontsize=11)
    ax3.set_ylabel("Phase Noise $\sigma_\\theta$ (deg)", fontsize=11)
    ax3.axvline(4, color="white", linestyle="--", linewidth=1.5, label="8-bit Saturation Point")
    ax3.legend(loc="upper right", framealpha=0.9, fontsize=9)
    cb3 = plt.colorbar(c3, ax=ax3)
    cb3.set_label("Matrix Fidelity $\mathrm{corr}(T, M)$", fontsize=10)

    # Subplot 4: Systematic vs Random Imbalance
    ax4 = fig.add_subplot(2, 2, 4)
    ax4.plot(eps_sweep, corr_sys_0, "o--", color="#d62728", lw=2, label="Type 0: Systematic Bias (Worst-case)")
    ax4.plot(eps_sweep, corr_rnd_0, "s-", color="#ff7f0e", lw=2, label="Type 0: Random Independent Error")
    ax4.plot(eps_sweep, corr_sys_3, "^--", color="#1f77b4", lw=2, label="Type 3: Systematic Bias (Worst-case)")
    ax4.plot(eps_sweep, corr_rnd_3, "d-", color="#2ca02c", lw=2.2, label="Type 3: Random Independent Error")
    ax4.axhline(0.95, color="gray", linestyle=":", lw=1.2, label="0.95 acceptable threshold")
    ax4.set_title("(D) Systematic vs. Random Fabrication Imbalance", fontsize=12, fontweight="bold")
    ax4.set_xlabel("Coupler Splitting Imbalance $\epsilon_{max}$", fontsize=11)
    ax4.set_ylabel("Matrix Correlation $\mathrm{corr}(T, M)$", fontsize=11)
    ax4.set_ylim(0.40, 1.02)
    ax4.grid(True, alpha=0.4)
    ax4.legend(loc="lower left", framealpha=0.9, fontsize=8.5)

    plt.tight_layout()
    fig_file = out_path / "exp1_crossed_heatmaps.png"
    plt.savefig(fig_file, bbox_inches="tight")
    plt.close()
    print(f"\n[+] Experiment 1 complete! Plot saved to: {fig_file.resolve()}")
    return {
        "grid_t0": grid_t0,
        "grid_t3": grid_t3,
        "grid_dac": grid_dac,
        "eps_sweep": eps_sweep,
        "corr_sys_0": corr_sys_0,
        "corr_rnd_0": corr_rnd_0,
        "corr_sys_3": corr_sys_3,
        "corr_rnd_3": corr_rnd_3,
    }


if __name__ == "__main__":
    run_experiment_1()
