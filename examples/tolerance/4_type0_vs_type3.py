#!/usr/bin/env python3
"""
Test D: Architecture Comparison - Type 0 (Coherent SVD) vs Type 3 (Incoherent)
=============================================================================
Compares the phase noise resilience between:
  1. Type 0: Conventional Complex SVD Mesh (2N^2 phase shifters, 2N+1 depth, coherent field detection)
  2. Type 3: Proposed Simplified Incoherent Mesh (N^2 phase shifters, N+1 depth, balanced power subtraction)
Optionally models external optical Local Oscillator (LO) reference path phase drift.
"""

import sys
import argparse
import time
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

# Add src to python path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src"))

from photonic_mzi import (
    Type0MZIMesh,
    Type3MZIMesh,
    fit_target_matrix,
    figure_of_merit_corr,
    apply_phase_noise,
)
from scipy.optimize import minimize


def run_architecture_comparison_test(
    N: int = 4,
    num_trials: int = 20,
    include_lo_drift: bool = False,
    seed: int = 42,
    output_plot: str = "type0_vs_type3_comparison.png",
):
    print("=" * 75)
    print(f"TEST D: ARCHITECTURAL COMPARISON: TYPE 0 (SVD) vs TYPE 3 (PROPOSED)")
    print(f"Matrix dimension: {N}x{N} | Monte Carlo trials: {num_trials} | Seed: {seed}")
    if include_lo_drift:
        print(">> Physical Local Oscillator (LO) reference path phase drift: ENABLED")
    else:
        print(">> Physical Local Oscillator (LO) reference path: IDEAL (zero drift)")
    print("=" * 75)

    rng = np.random.default_rng(seed)
    T_target = rng.uniform(-0.5, 0.5, size=(N, N))

    print("\n1. Configuring Type 0 SVD Mesh (32 phase shifters, depth 9)...")
    type0_mesh = Type0MZIMesh(N)
    fit_t0 = type0_mesh.fit_target_matrix(T_target, max_iter=250, n_restarts=6, seed=seed)
    thetas_t0 = fit_t0["thetas"]
    s = fit_t0["sigma"]
    print(f"   Done | Type 0 initial baseline corr: {fit_t0['corr']:.5f}")

    print("\n2. Configuring Type 3 Incoherent Mesh (16 phase shifters, depth 5)...")
    type3_mesh = Type3MZIMesh(N)
    fit_t3 = fit_target_matrix(T_target, mesh_type="type3", method="scipy", max_iter=250, n_restarts=6)
    thetas_t3 = fit_t3["thetas"]
    print(f"   Done | Type 3 initial baseline corr: {fit_t3['corr']:.5f}")

    print("\n3. Running Phase Jitter Sweep across both architectures...")
    noise_stds_rad = [0.0, 0.02, 0.05, 0.08, 0.12, 0.18, 0.25]
    noise_stds_deg = np.array(noise_stds_rad) * (180.0 / np.pi)

    t0_means, t0_stds = [], []
    t3_means, t3_stds = [], []

    t_start = time.time()
    for sigma in noise_stds_rad:
        corrs_0, corrs_3 = [], []
        for _ in range(num_trials):
            if sigma > 0.0:
                n_th_0 = apply_phase_noise(thetas_t0, sigma, rng=rng)
                n_th_3 = apply_phase_noise(thetas_t3, sigma, rng=rng)
                lo_noise = float(rng.normal(0.0, sigma)) if include_lo_drift else 0.0
            else:
                n_th_0 = thetas_t0
                n_th_3 = thetas_t3
                lo_noise = 0.0

            # Forward Type 0
            M0_c = type0_mesh.forward(n_th_0, sigma=s, lo_drift=lo_noise)
            M0_detected = np.real(M0_c)
            corrs_0.append(figure_of_merit_corr(T_target, M0_detected))

            # Forward Type 3 (Incoherent power subtraction)
            M3 = type3_mesh.forward(n_th_3)
            corrs_3.append(figure_of_merit_corr(T_target, M3))

        t0_means.append(float(np.mean(corrs_0)))
        t0_stds.append(float(np.std(corrs_0)))
        t3_means.append(float(np.mean(corrs_3)))
        t3_stds.append(float(np.std(corrs_3)))

    print(f"Done in {time.time()-t_start:.2f}s\n")

    print("-" * 75)
    print(f"{'Jitter (deg)':>14} | {'Type 3 Mean':>13} | {'Type 3 Std':>11} | {'Type 0 Mean':>13} | {'Type 0 Std':>11}")
    print("-" * 75)
    for deg, m3, s3, m0, s0 in zip(noise_stds_deg, t3_means, t3_stds, t0_means, t0_stds):
        print(f"{deg:14.2f} | {m3:13.5f} | {s3:11.5f} | {m0:13.5f} | {s0:11.5f}")
    print("-" * 75)

    # Plot dedicated high-res chart
    plt.figure(figsize=(9, 6), dpi=300)
    plt.plot(noise_stds_deg, t3_means, marker="o", color="#1f77b4", lw=2.4, ms=7, label="Type 3: Simplified Incoherent (16 sfasatori, 5 strati)")
    plt.fill_between(noise_stds_deg, np.array(t3_means)-np.array(t3_stds), np.array(t3_means)+np.array(t3_stds), color="#1f77b4", alpha=0.18)

    label_t0 = "Type 0: Coherent SVD (32 sfasatori, 9 strati)"
    if include_lo_drift:
        label_t0 += " + LO Drift"
    plt.plot(noise_stds_deg, t0_means, marker="^", color="#ff7f0e", lw=2.4, ms=7, label=label_t0)
    plt.fill_between(noise_stds_deg, np.array(t0_means)-np.array(t0_stds), np.array(t0_means)+np.array(t0_stds), color="#ff7f0e", alpha=0.18)

    plt.title(f"Architecture Noise Resilience: Type 0 vs Type 3 (N = {N}x{N})", fontweight="bold", fontsize=13)
    plt.xlabel(r"Phase Jitter $\sigma_\theta$ (degrees)", fontsize=11)
    plt.ylabel(r"Matrix Correlation Metric $\mathrm{corr}(T, M)$", fontsize=11)
    plt.ylim(0.40, 1.02)
    plt.grid(True, alpha=0.4)
    plt.legend(loc="lower left", framealpha=0.9, fontsize=10)
    plt.tight_layout()

    out_path = Path(output_plot).resolve()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()
    print(f"\n[+] Saved dedicated plot to: {out_path}")
    print("=" * 75)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Architecture Comparison Test (Type 0 vs Type 3)")
    parser.add_argument("--size", type=int, default=4, help="Matrix dimension N (default: 4)")
    parser.add_argument("--trials", type=int, default=20, help="Monte Carlo trials per point (default: 20)")
    parser.add_argument("--lo-drift", action="store_true", help="Include physical LO reference arm drift for Type 0")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--output", type=str, default="type0_vs_type3_comparison.png", help="Output plot filename")
    args = parser.parse_args()

    run_architecture_comparison_test(
        N=args.size,
        num_trials=args.trials,
        include_lo_drift=args.lo_drift,
        seed=args.seed,
        output_plot=args.output,
    )
