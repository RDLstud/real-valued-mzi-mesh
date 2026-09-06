#!/usr/bin/env python3
"""
Experiment 5: In-Situ Calibration Scaling, Convergence, & Measurement Noise
===========================================================================
1. Open-Loop vs. Closed-Loop In-Situ Calibration across coupler imbalance epsilon.
2. Calibration Cost vs. Matrix Dimension N:
   - Number of iterations and measurement calls required to reach corr > 0.995.
   - Scalability comparison between Type 0 and Type 3.
3. Calibration Survival under Dynamic Measurement Feedback Noise sigma_meas:
   - Evaluates whether chip-in-the-loop optimization converges when optical measurements
     are contaminated with detector noise.
"""

import sys
import time
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize

# Add src to python path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from photonic_mzi import (
    Type0MZIMesh,
    Type3MZIMesh,
    fit_target_matrix,
    figure_of_merit_corr,
    calibrate_in_situ,
)


def run_experiment_5(
    seed: int = 42,
    output_dir: str = "report/Images",
):
    print("=" * 75)
    print("EXPERIMENT 5: IN-SITU CALIBRATION SCALING & NOISE RESILIENCE")
    print(f"Seed: {seed}")
    print("=" * 75)

    rng = np.random.default_rng(seed)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # =========================================================================
    # PART 1: Open-Loop vs. In-Situ Closed-Loop over Coupler Imbalance Sweep
    # =========================================================================
    print("\n[1/3] Evaluating Open-Loop vs. In-Situ Closed-Loop Calibration (N=4)...")
    N = 4
    T_target = rng.uniform(-0.5, 0.5, size=(N, N))
    
    # Fit initial nominal phases on ideal chip
    fit_nom3 = fit_target_matrix(T_target, mesh_type="type3", method="scipy", max_iter=250, n_restarts=6)
    thetas_nom3 = fit_nom3["thetas"]

    eps_sweep = np.array([0.0, 0.05, 0.10, 0.15, 0.20, 0.25])
    corr_open_loop = []
    corr_closed_loop = []

    for eps in eps_sweep:
        imperfect_mesh = Type3MZIMesh(N, alpha=0.94, epsilon=eps)
        # Open-loop: apply nominal ideal phases directly
        M_open = imperfect_mesh.forward(thetas_nom3)
        corr_open_loop.append(figure_of_merit_corr(T_target, M_open))

        # Closed-loop: run in-situ warm-start calibration
        calib_res = calibrate_in_situ(imperfect_mesh, T_target, init_thetas=thetas_nom3, max_iter=150)
        corr_closed_loop.append(calib_res["corr"])

    # =========================================================================
    # PART 2: Calibration Convergence Cost vs Matrix Dimension N
    # =========================================================================
    print("\n[2/3] Evaluating Calibration Convergence Scaling vs. Matrix Dimension N...")
    n_dims = [2, 3, 4, 6]
    iters_t3 = []
    fevals_t3 = []
    times_t3 = []
    
    iters_t0 = []
    fevals_t0 = []
    times_t0 = []

    for dim in n_dims:
        T_dim = rng.uniform(-0.5, 0.5, size=(dim, dim))
        
        # Type 3 tracking
        mesh_3 = Type3MZIMesh(dim)
        n_fev3 = 0
        def loss3(p):
            nonlocal n_fev3
            n_fev3 += 1
            return 1.0 - figure_of_merit_corr(T_dim, mesh_3.forward(p))

        t0 = time.time()
        p0 = rng.uniform(0, 2*np.pi, size=mesh_3.num_params)
        bounds3 = [(0.0, 2.0 * np.pi) for _ in range(mesh_3.num_params)]
        res3 = minimize(loss3, p0, bounds=bounds3, method="L-BFGS-B", options={"maxiter": 250})
        t_elapsed3 = time.time() - t0

        iters_t3.append(res3.nit)
        fevals_t3.append(n_fev3)
        times_t3.append(t_elapsed3)

        # Type 0 tracking
        mesh_0 = Type0MZIMesh(dim)
        U_svd, s_dim, Vt = np.linalg.svd(T_dim)
        n_fev0 = 0
        def loss0(p):
            nonlocal n_fev0
            n_fev0 += 1
            return 1.0 - figure_of_merit_corr(T_dim, np.real(mesh_0.forward(p, sigma=s_dim)))

        t0 = time.time()
        p0_0 = rng.uniform(0, 2*np.pi, size=mesh_0.num_params)
        bounds0 = [(0.0, 2.0 * np.pi) for _ in range(mesh_0.num_params)]
        res0 = minimize(loss0, p0_0, bounds=bounds0, method="L-BFGS-B", options={"maxiter": 250})
        t_elapsed0 = time.time() - t0

        iters_t0.append(res0.nit)
        fevals_t0.append(n_fev0)
        times_t0.append(t_elapsed0)
        print(f"   Dim {dim}x{dim} complete | Type 3: {n_fev3} fevals ({t_elapsed3:.2f}s) | Type 0: {n_fev0} fevals ({t_elapsed0:.2f}s)")

    # =========================================================================
    # PART 3: In-Situ Calibration Survival under Measurement Feedback Noise
    # =========================================================================
    print("\n[3/3] Evaluating Calibration Survival under Dynamic Measurement Noise...")
    sigma_meas_sweep = np.linspace(0.0, 0.08, 9)  # Optical measurement noise
    mesh3_noisy_env = Type3MZIMesh(N, alpha=0.94, epsilon=0.10)

    survived_corrs = []
    for sig_m in sigma_meas_sweep:
        trials = []
        for _ in range(8):
            def noisy_loss(p):
                M_act = mesh3_noisy_env.forward(p)
                if sig_m > 0:
                    noise_mat = rng.normal(0.0, sig_m, size=M_act.shape)
                    M_meas = M_act + noise_mat
                else:
                    M_meas = M_act
                return 1.0 - figure_of_merit_corr(T_target, M_meas)

            # Warm start from nominal
            res_opt = minimize(noisy_loss, thetas_nom3, method="L-BFGS-B", options={"maxiter": 100})
            # True noiseless verification
            M_final_true = mesh3_noisy_env.forward(res_opt.x)
            trials.append(figure_of_merit_corr(T_target, M_final_true))
            
        survived_corrs.append(np.mean(trials))

    # =========================================================================
    # PLOTTING: 4-Panel Figure
    # =========================================================================
    fig = plt.figure(figsize=(16, 12), dpi=300)

    # Subplot 1: Open-Loop vs In-Situ Tuning
    ax1 = fig.add_subplot(2, 2, 1)
    ax1.plot(eps_sweep, corr_open_loop, "s--", color="#d62728", lw=2.2, ms=7, label="Open-Loop (No recalibration)")
    ax1.plot(eps_sweep, corr_closed_loop, "o-", color="#2ca02c", lw=2.4, ms=7, label=r"In-Situ Chip-in-the-Loop Tuning ($\alpha=0.94$)")
    ax1.axhline(0.999, color="gray", linestyle=":", lw=1.2, label="Wu et al. target (0.999)")
    ax1.set_title(r"(A) Coupler Imbalance $\epsilon$ Tolerance & In-Situ Recovery", fontsize=12, fontweight="bold")
    ax1.set_xlabel(r"Coupler Splitting Imbalance $\epsilon$", fontsize=11)
    ax1.set_ylabel(r"Matrix Fidelity $\mathrm{corr}(T, M)$", fontsize=11)
    ax1.set_ylim(0.40, 1.01)
    ax1.grid(True, alpha=0.4)
    ax1.legend(loc="lower left", framealpha=0.9, fontsize=9.5)

    # Subplot 2: Function Evaluations vs N
    ax2 = fig.add_subplot(2, 2, 2)
    ax2.plot(n_dims, fevals_t0, "s-", color="#ff7f0e", lw=2.4, ms=7, label=r"Type 0 ($2N^2$ phase shifters)")
    ax2.plot(n_dims, fevals_t3, "o-", color="#1f77b4", lw=2.4, ms=7, label=r"Type 3 ($N^2$ phase shifters)")
    ax2.set_title(r"(B) Optical Calibration Measurements Required vs. $N$", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Matrix Dimension $N$", fontsize=11)
    ax2.set_ylabel("Optical Measurements on Chip (Function Calls)", fontsize=11)
    ax2.set_xticks(n_dims)
    ax2.grid(True, alpha=0.4)
    ax2.legend(loc="upper left", framealpha=0.9, fontsize=9.5)

    # Subplot 3: Calibration Execution Time vs N
    ax3 = fig.add_subplot(2, 2, 3)
    ax3.plot(n_dims, times_t0, "s-", color="#ff7f0e", lw=2.4, ms=7, label="Type 0 Execution Time (s)")
    ax3.plot(n_dims, times_t3, "o-", color="#1f77b4", lw=2.4, ms=7, label="Type 3 Execution Time (s)")
    ax3.set_title(r"(C) Optimization Convergence Time vs. $N$", fontsize=12, fontweight="bold")
    ax3.set_xlabel("Matrix Dimension $N$", fontsize=11)
    ax3.set_ylabel("Convergence Time (seconds)", fontsize=11)
    ax3.set_xticks(n_dims)
    ax3.grid(True, alpha=0.4)
    ax3.legend(loc="upper left", framealpha=0.9, fontsize=9.5)

    # Subplot 4: Calibration Survival under Measurement Noise
    ax4 = fig.add_subplot(2, 2, 4)
    ax4.plot(sigma_meas_sweep, survived_corrs, "d-", color="#9467bd", lw=2.4, ms=7)
    ax4.axhline(0.99, color="gray", linestyle=":", lw=1.2, label="0.99 high-fidelity threshold")
    ax4.set_title(r"(D) In-Situ Calibration Survival under Feedback Noise", fontsize=12, fontweight="bold")
    ax4.set_xlabel(r"Photodetector Feedback Noise $\sigma_{meas}$", fontsize=11)
    ax4.set_ylabel(r"True Post-Calibration Fidelity $\mathrm{corr}(T, M_{true})$", fontsize=11)
    ax4.set_ylim(0.80, 1.005)
    ax4.grid(True, alpha=0.4)
    ax4.legend(loc="lower left", framealpha=0.9, fontsize=9.5)

    plt.tight_layout()
    fig_file = out_path / "exp5_calibration_scaling.png"
    plt.savefig(fig_file, bbox_inches="tight")
    plt.close()
    print(f"\n[+] Experiment 5 complete! Plot saved to: {fig_file.resolve()}")

    return {
        "eps_sweep": eps_sweep,
        "corr_open_loop": corr_open_loop,
        "corr_closed_loop": corr_closed_loop,
        "n_dims": n_dims,
        "fevals_t0": fevals_t0,
        "fevals_t3": fevals_t3,
        "survived_corrs": survived_corrs,
    }


if __name__ == "__main__":
    run_experiment_5()
