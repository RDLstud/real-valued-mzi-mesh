#!/usr/bin/env python3
"""
Experiment 4: In-Situ Calibration Scaling & Coupler Imbalance Tolerance
========================================================================
1. Open-Loop vs. Closed-Loop In-Situ Calibration across coupler imbalance epsilon:
   - Demonstrates tolerance recovery under severe directional coupler splitting errors (alpha=0.94, epsilon up to 0.25).
2. Calibration Scalability vs. Matrix Dimension N:
   - Compares the number of optical measurement evaluations (function calls) required
     to calibrate Type 0 (2N^2 phase shifters) vs. Type 3 (N^2 phase shifters).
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


def run_experiment_4(
    seed: int = 42,
    output_dir: str = "report/Images",
):
    print("=" * 75)
    print("EXPERIMENT 4: IN-SITU CALIBRATION SCALING & HARDWARE RECOVERY")
    print(f"Seed: {seed}")
    print("=" * 75)

    rng = np.random.default_rng(seed)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # =========================================================================
    # PART 1: Open-Loop vs. In-Situ Closed-Loop over Coupler Imbalance Sweep
    # =========================================================================
    print("\n[1/2] Evaluating Open-Loop vs. In-Situ Closed-Loop Calibration (N=4)...")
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
    print("\n[2/2] Evaluating Calibration Convergence Scaling vs. Matrix Dimension N...")
    n_dims = [2, 3, 4, 6]
    fevals_t3 = []
    fevals_t0 = []

    for dim in n_dims:
        T_dim = rng.uniform(-0.5, 0.5, size=(dim, dim))
        
        # Type 3 tracking
        mesh_3 = Type3MZIMesh(dim)
        n_fev3 = 0
        def loss3(p):
            nonlocal n_fev3
            n_fev3 += 1
            return 1.0 - figure_of_merit_corr(T_dim, mesh_3.forward(p))

        p0 = rng.uniform(0, 2 * np.pi, size=mesh_3.num_params)
        bounds3 = [(0.0, 2.0 * np.pi) for _ in range(mesh_3.num_params)]
        res3 = minimize(loss3, p0, bounds=bounds3, method="L-BFGS-B", options={"maxiter": 250})
        fevals_t3.append(n_fev3)

        # Type 0 tracking
        mesh_0 = Type0MZIMesh(dim)
        U_svd, s_dim, Vt = np.linalg.svd(T_dim)
        n_fev0 = 0
        def loss0(p):
            nonlocal n_fev0
            n_fev0 += 1
            return 1.0 - figure_of_merit_corr(T_dim, np.real(mesh_0.forward(p, sigma=s_dim)))

        p0_0 = rng.uniform(0, 2 * np.pi, size=mesh_0.num_params)
        bounds0 = [(0.0, 2.0 * np.pi) for _ in range(mesh_0.num_params)]
        res0 = minimize(loss0, p0_0, bounds=bounds0, method="L-BFGS-B", options={"maxiter": 250})
        fevals_t0.append(n_fev0)

        print(f"   Dim {dim}x{dim} complete | Type 3: {n_fev3} fevals | Type 0: {n_fev0} fevals")

    # =========================================================================
    # PLOTTING: 2-Panel Figure
    # =========================================================================
    print("\nGenerating Streamlined 2-Panel Figure...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.2), dpi=300)

    # Subplot 1: Open-Loop vs In-Situ Tuning
    ax1.plot(eps_sweep, corr_open_loop, "s--", color="#d62728", lw=2.2, ms=7.5, label="Open-Loop (No Recalibration)")
    ax1.plot(eps_sweep, corr_closed_loop, "o-", color="#2ca02c", lw=2.4, ms=7.5, label=r"In-Situ Chip-in-the-Loop Tuning ($\alpha=0.94$)")
    ax1.axhline(0.999, color="gray", linestyle=":", lw=1.3, label="Target Fidelity (0.999)")
    ax1.set_title(r"(A) Coupler Imbalance $\epsilon$ Tolerance & In-Situ Recovery", fontsize=12, fontweight="bold", pad=10)
    ax1.set_xlabel(r"Coupler Splitting Imbalance $\epsilon$", fontsize=11, labelpad=6)
    ax1.set_ylabel(r"Matrix Fidelity $\mathrm{corr}(\mathbf{T}, \mathbf{M})$", fontsize=11, labelpad=6)
    ax1.set_ylim(0.40, 1.02)
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(loc="lower left", framealpha=0.92, fontsize=10)

    # Subplot 2: Function Evaluations vs N
    ax2.plot(n_dims, fevals_t0, "s--", color="#ff7f0e", lw=2.4, ms=7.5, label=r"Type 0: Coherent SVD ($2N^2$ phases)")
    ax2.plot(n_dims, fevals_t3, "o-", color="#1f77b4", lw=2.4, ms=7.5, label=r"Type 3: Simplified ($N^2$ phases)")
    ax2.set_title(r"(B) Optical Calibration Measurements Required vs. $N$", fontsize=12, fontweight="bold", pad=10)
    ax2.set_xlabel("Matrix Dimension $N$", fontsize=11, labelpad=6)
    ax2.set_ylabel("Optical Measurements on Chip (Function Calls)", fontsize=11, labelpad=6)
    ax2.set_xticks(n_dims)
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(loc="upper left", framealpha=0.92, fontsize=10)

    plt.tight_layout()
    fig_file = out_path / "exp4_calibration_scaling.png"
    plt.savefig(fig_file, bbox_inches="tight")
    plt.close()
    print(f"\n[+] Experiment 4 complete! Plot saved to: {fig_file.resolve()}")

    return {
        "eps_sweep": eps_sweep,
        "corr_open_loop": corr_open_loop,
        "corr_closed_loop": corr_closed_loop,
        "n_dims": n_dims,
        "fevals_t0": fevals_t0,
        "fevals_t3": fevals_t3,
    }


if __name__ == "__main__":
    run_experiment_4()
