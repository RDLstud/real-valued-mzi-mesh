#!/usr/bin/env python3
"""
Experiment 3: Phase Angle Distribution & Optical Insertion Loss Scaling vs. N
=============================================================================
1. Phase Angle Distribution & Electrical Heater Power:
   - Fits an ensemble of random target matrices on Type 0 and Type 3.
   - Computes empirical phase angle distribution theta in [0, 2*pi).
   - Computes total electrical power P_total = sum P_pi * (theta / pi).
   - Verifies whether half the phase shifters yields ~50% heater power reduction.
2. Optical Insertion Loss Budget vs Matrix Dimension N:
   - Evaluates cumulative optical path loss (dB) as a function of N for depths (2N+1 vs N+1).
   - Identifies the maximum scalable matrix dimension N before optical loss
     exceeds the photodetector sensitivity threshold (20 dB).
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
    num_matrices: int = 25,
    seed: int = 42,
    output_dir: str = "report/Images",
):
    print("=" * 75)
    print("EXPERIMENT 3: PHASE DISTRIBUTION & OPTICAL LOSS BUDGET")
    print(f"Matrix Dimension: {N}x{N} | Ensemble: {num_matrices} matrices | Seed: {seed}")
    print("=" * 75)

    rng = np.random.default_rng(seed)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # Physical parameters
    P_pi_mW = 20.0  # 20 mW per pi phase shift in standard thermo-optic heaters
    L_cpl_dB = 1.5  # Fiber-to-chip grating/edge coupler loss (dB/facet)
    L_mzi_dB = 0.26 # Per-MZI insertion loss (waveguide + directional coupler)

    # =========================================================================
    # PART 1: Phase Distribution & Heater Electrical Power
    # =========================================================================
    print(f"\n[1/2] Fitting ensemble of {num_matrices} random matrices...")
    phases_t0 = []
    phases_t3 = []
    powers_t0 = []
    powers_t3 = []

    mesh0 = Type0MZIMesh(N)
    
    for m in range(num_matrices):
        T = rng.uniform(-0.5, 0.5, size=(N, N))
        
        # Fit Type 0
        fit0 = mesh0.fit_target_matrix(T, max_iter=200, n_restarts=4, seed=seed + m)
        th0 = fit0["thetas"] % (2.0 * np.pi)
        phases_t0.extend(th0)
        p0_tot = np.sum(P_pi_mW * (th0 / np.pi))
        powers_t0.append(p0_tot)

        # Fit Type 3
        fit3 = fit_target_matrix(T, mesh_type="type3", method="scipy", max_iter=200, n_restarts=4)
        th3 = fit3["thetas"] % (2.0 * np.pi)
        phases_t3.extend(th3)
        p3_tot = np.sum(P_pi_mW * (th3 / np.pi))
        powers_t3.append(p3_tot)
        
        if (m + 1) % 5 == 0 or m == num_matrices - 1:
            print(f"   Processed {m+1:2d}/{num_matrices} target matrices...")

    phases_t0 = np.array(phases_t0)
    phases_t3 = np.array(phases_t3)
    powers_t0 = np.array(powers_t0)
    powers_t3 = np.array(powers_t3)

    mean_p0 = np.mean(powers_t0)
    mean_p3 = np.mean(powers_t3)
    power_ratio = (mean_p3 / mean_p0) * 100.0

    print("\n" + "-" * 75)
    print("ELECTRICAL POWER DISSIPATION RESULTS:")
    print(f"  Type 0 Mean Total Heater Power: {mean_p0:.2f} mW (std: {np.std(powers_t0):.2f} mW)")
    print(f"  Type 3 Mean Total Heater Power: {mean_p3:.2f} mW (std: {np.std(powers_t3):.2f} mW)")
    print(f"  Empirical Power Ratio (Type 3 / Type 0): {power_ratio:.1f}%")
    print(f"  Theoretical Parameter Count Ratio:      50.0%")
    print("-" * 75)

    # =========================================================================
    # PART 2: Insertion Loss Budget vs. Matrix Dimension N
    # =========================================================================
    print("\n[2/2] Computing Optical Insertion Loss Scaling vs. Matrix Dimension N...")
    n_sweep = np.array([2, 4, 6, 8, 12, 16, 20, 24, 28, 32])

    depth_0 = 2 * n_sweep + 1
    depth_3 = n_sweep + 1

    loss_0_dB = 2 * L_cpl_dB + depth_0 * L_mzi_dB
    loss_3_dB = 2 * L_cpl_dB + depth_3 * L_mzi_dB

    # Power budget limit: 0 dBm input, -20 dBm receiver sensitivity -> 20 dB max loss
    budget_limit_dB = 20.0

    # =========================================================================
    # PLOTTING: 2-Panel Figure
    # =========================================================================
    print("\nGenerating Streamlined 2-Panel Figure...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.2), dpi=300)

    # Subplot 1: Phase Histogram Type 0 vs Type 3
    bins = np.linspace(0, 2 * np.pi, 25)
    ax1.hist(
        phases_t0,
        bins=bins,
        color="#ff7f0e",
        alpha=0.65,
        density=True,
        edgecolor="black",
        linewidth=0.8,
        label=f"Type 0: Coherent SVD ({len(phases_t0)} phases)",
    )
    ax1.hist(
        phases_t3,
        bins=bins,
        color="#1f77b4",
        alpha=0.65,
        density=True,
        edgecolor="black",
        linewidth=0.8,
        label=f"Type 3: Simplified ({len(phases_t3)} phases)",
    )
    ax1.axhline(1.0 / (2 * np.pi), color="black", linestyle="--", lw=1.5, label=r"Ideal Uniform PDF $1/(2\pi)$")
    ax1.set_title(r"(A) Phase Angle Distribution $\theta \in [0, 2\pi)$", fontsize=12, fontweight="bold", pad=10)
    ax1.set_xlabel(r"Phase Shift $\theta$ (radians)", fontsize=11, labelpad=6)
    ax1.set_ylabel("Probability Density", fontsize=11, labelpad=6)
    ax1.set_xlim(0, 2 * np.pi)
    ax1.set_xticks([0, np.pi/2, np.pi, 3*np.pi/2, 2*np.pi])
    ax1.set_xticklabels([r"$0$", r"$\pi/2$", r"$\pi$", r"$3\pi/2$", r"$2\pi$"])
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(loc="upper right", framealpha=0.92, fontsize=10)

    # Subplot 2: End-to-End Optical Loss in dB vs N
    ax2.plot(n_sweep, loss_0_dB, "s--", color="#ff7f0e", lw=2.4, ms=7, label=r"Type 0 (Depth $2N+1$)")
    ax2.plot(n_sweep, loss_3_dB, "o-", color="#1f77b4", lw=2.4, ms=7, label=r"Type 3 (Depth $N+1$)")
    ax2.axhline(budget_limit_dB, color="#d62728", linestyle="--", lw=1.8, label=r"20 dB Sensitivity Threshold ($P_{min}=-20$ dBm)")
    ax2.set_title(r"(B) Optical Path Loss vs. Matrix Dimension $N$", fontsize=12, fontweight="bold", pad=10)
    ax2.set_xlabel("Matrix Dimension $N$", fontsize=11, labelpad=6)
    ax2.set_ylabel("Cumulative Optical Insertion Loss (dB)", fontsize=11, labelpad=6)
    ax2.set_xticks(n_sweep)
    ax2.set_ylim(0, 25)
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(loc="upper left", framealpha=0.92, fontsize=10)

    plt.tight_layout()
    fig_file = out_path / "exp3_power_and_loss.png"
    plt.savefig(fig_file, bbox_inches="tight")
    plt.close()
    print(f"\n[+] Experiment 3 complete! Plot saved to: {fig_file.resolve()}")

    return {
        "mean_p0": mean_p0,
        "mean_p3": mean_p3,
        "power_ratio": power_ratio,
        "n_sweep": n_sweep,
        "loss_0_dB": loss_0_dB,
        "loss_3_dB": loss_3_dB,
    }


if __name__ == "__main__":
    run_experiment_3()
