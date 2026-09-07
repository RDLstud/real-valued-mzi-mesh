#!/usr/bin/env python3
"""
Noise Sensitivity Scaling vs. Matrix Dimension N (Type 0 vs. Type 3)
====================================================================
Investigates how the figure of merit corr(T, M) changes as matrix dimension N
increases from N=2 up to N=8 under various phase noise levels sigma_theta.
Demonstrates the impact of optical depth (2N+1 vs N+1) and parameter count
(2N^2 vs N^2) on noise sensitivity during scaling.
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
    figure_of_merit_corr,
    apply_phase_noise,
)


def fit_type3_physical(mesh3, T, max_iter=250, n_restarts=4, rng=None):
    """Fits Type 3 ensuring physical non-vanishing optical output norm."""
    if rng is None:
        rng = np.random.default_rng(42)

    def loss_func(p):
        M = mesh3.forward(p)
        c = figure_of_merit_corr(T, M)
        norm_m = np.linalg.norm(M)
        # Soft penalty against dark/extinguished solutions
        pen = 25.0 * max(0.0, 0.15 - norm_m) ** 2
        return (1.0 - c) + pen

    bounds = [(0.0, 2.0 * np.pi) for _ in range(mesh3.num_params)]
    best_p, best_l = None, float("inf")

    for _ in range(max(1, n_restarts)):
        p0 = rng.uniform(0.0, 2.0 * np.pi, size=mesh3.num_params)
        res = minimize(loss_func, p0, bounds=bounds, method="L-BFGS-B", options={"maxiter": max_iter})
        if res.fun < best_l:
            best_l = res.fun
            best_p = res.x
            if best_l < 1e-4:
                break

    M_final = mesh3.forward(best_p)
    return {
        "thetas": best_p,
        "corr": figure_of_merit_corr(T, M_final),
        "norm": np.linalg.norm(M_final),
    }


def run_noise_vs_dimension_study(
    dims=(2, 3, 4, 6, 8),
    noise_deg_levels=(2.0, 4.0, 6.0),
    num_matrices: int = 3,
    num_mc_trials: int = 20,
    seed: int = 42,
    output_dir: str = "report/Images",
):
    print("=" * 75)
    print("STUDY: FIGURE OF MERIT SCALING VS. MATRIX DIMENSION N UNDER NOISE")
    print(f"Dimensions N: {dims} | Noise Levels: {noise_deg_levels} deg | Matrices/dim: {num_matrices}")
    print("=" * 75)

    rng = np.random.default_rng(seed)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    noise_rad_levels = [np.deg2rad(deg) for deg in noise_deg_levels]

    mean_corr_t0 = {deg: [] for deg in noise_deg_levels}
    mean_corr_t3 = {deg: [] for deg in noise_deg_levels}

    for N in dims:
        print(f"\n--- Dimension {N}x{N} ({num_matrices} independent matrices) ---")
        t0_dim_samples = {deg: [] for deg in noise_deg_levels}
        t3_dim_samples = {deg: [] for deg in noise_deg_levels}

        mesh0 = Type0MZIMesh(N)
        mesh3 = Type3MZIMesh(N)

        for m_idx in range(num_matrices):
            T = rng.uniform(-0.5, 0.5, size=(N, N))

            # Fit Type 0
            fit0 = mesh0.fit_target_matrix(T, max_iter=250, n_restarts=4, seed=seed + N * 10 + m_idx)
            th0, s0 = fit0["thetas"], fit0["sigma"]

            # Fit Type 3 with physical non-vanishing norm
            fit3 = fit_type3_physical(mesh3, T, max_iter=250, n_restarts=4, rng=rng)
            th3 = fit3["thetas"]

            for deg, rad in zip(noise_deg_levels, noise_rad_levels):
                c0_trials = []
                c3_trials = []
                for _ in range(num_mc_trials):
                    n_th0 = apply_phase_noise(th0, rad, rng=rng)
                    M0 = np.real(mesh0.forward(n_th0, sigma=s0))
                    c0_trials.append(figure_of_merit_corr(T, M0))

                    n_th3 = apply_phase_noise(th3, rad, rng=rng)
                    M3 = mesh3.forward(n_th3)
                    c3_trials.append(figure_of_merit_corr(T, M3))

                t0_dim_samples[deg].append(np.mean(c0_trials))
                t3_dim_samples[deg].append(np.mean(c3_trials))

        for deg in noise_deg_levels:
            m0_val = float(np.mean(t0_dim_samples[deg]))
            m3_val = float(np.mean(t3_dim_samples[deg]))
            mean_corr_t0[deg].append(m0_val)
            mean_corr_t3[deg].append(m3_val)
            print(f"  sigma = {deg:3.1f} deg -> Type 0 mean corr: {m0_val:.4f} | Type 3 mean corr: {m3_val:.4f}")

    # =========================================================================
    # PLOTTING: 2-Panel Figure
    # =========================================================================
    print("\nGenerating High-Resolution Plot...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.3), dpi=300)

    # Styles
    colors_deg = {
        2.0: ("#2ca02c", "#98df8a"),  # Dark green / light green
        4.0: ("#1f77b4", "#ff7f0e"),  # Blue / Orange
        6.0: ("#9467bd", "#d62728"),  # Purple / Red
    }

    # Panel A: corr vs N
    for deg in noise_deg_levels:
        c_t3, c_t0 = colors_deg[deg]
        ax1.plot(
            dims,
            mean_corr_t3[deg],
            "o-",
            color=c_t3,
            lw=2.5,
            ms=7.5,
            label=f"Type 3 (Incoherent): $\\sigma_\\theta = {deg}^\\circ$",
        )
        ax1.plot(
            dims,
            mean_corr_t0[deg],
            "s--",
            color=c_t0,
            lw=2.1,
            ms=7.0,
            alpha=0.9,
            label=f"Type 0 (Coherent SVD): $\\sigma_\\theta = {deg}^\\circ$",
        )

    ax1.axhline(0.95, color="gray", linestyle=":", lw=1.2, label="0.95 High-Fidelity Target")
    ax1.set_title(r"(A) Figure of Merit $\mathrm{corr}(\mathbf{T}, \mathbf{M})$ vs. Matrix Dimension $N$", fontsize=12, fontweight="bold", pad=10)
    ax1.set_xlabel(r"Matrix Dimension $N$", fontsize=11, labelpad=6)
    ax1.set_ylabel(r"Matrix Fidelity $\mathrm{corr}(\mathbf{T}, \mathbf{M})$", fontsize=11, labelpad=6)
    ax1.set_xticks(dims)
    ax1.set_ylim(0.70, 1.01)
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(loc="lower left", framealpha=0.92, fontsize=9.2, ncol=2)

    # Panel B: Fidelity Loss Delta corr = 1 - corr vs N
    loss_t0_low = [1.0 - c for c in mean_corr_t0[2.0]]
    loss_t3_low = [1.0 - c for c in mean_corr_t3[2.0]]
    loss_t0_high = [1.0 - c for c in mean_corr_t0[6.0]]
    loss_t3_high = [1.0 - c for c in mean_corr_t3[6.0]]

    ax2.plot(dims, loss_t0_low, "s--", color="#ff7f0e", lw=2.2, ms=7.5, label=r"Type 0 (Depth $2N+1$): $\sigma_\theta = 2.0^\circ$")
    ax2.plot(dims, loss_t3_low, "o-", color="#1f77b4", lw=2.4, ms=7.5, label=r"Type 3 (Depth $N+1$): $\sigma_\theta = 2.0^\circ$")
    ax2.plot(dims, loss_t0_high, "s--", color="#d62728", lw=2.2, ms=7.5, label=r"Type 0 (Depth $2N+1$): $\sigma_\theta = 6.0^\circ$")
    ax2.plot(dims, loss_t3_high, "o-", color="#9467bd", lw=2.4, ms=7.5, label=r"Type 3 (Depth $N+1$): $\sigma_\theta = 6.0^\circ$")

    ax2.set_title(r"(B) Fidelity Degradation $\Delta \mathrm{corr} = 1 - \mathrm{corr}$ vs. Dimension $N$", fontsize=12, fontweight="bold", pad=10)
    ax2.set_xlabel(r"Matrix Dimension $N$", fontsize=11, labelpad=6)
    ax2.set_ylabel(r"Fidelity Loss $\Delta \mathrm{corr}$", fontsize=11, labelpad=6)
    ax2.set_xticks(dims)
    ax2.set_ylim(-0.01, 0.30)
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(loc="upper left", framealpha=0.92, fontsize=9.5)

    plt.tight_layout()
    fig_file = out_path / "study_noise_vs_dimension.png"
    plt.savefig(fig_file, bbox_inches="tight")
    plt.close()
    print(f"\n[+] Study complete! Plot saved to: {fig_file.resolve()}")

    return {
        "dims": dims,
        "mean_corr_t0": mean_corr_t0,
        "mean_corr_t3": mean_corr_t3,
    }


if __name__ == "__main__":
    run_noise_vs_dimension_study()
