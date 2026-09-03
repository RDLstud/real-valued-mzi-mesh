#!/usr/bin/env python3
"""
Test A: Phase Noise & Thermal Jitter Sensitivity Simulation
============================================================
Evaluates how optical matrix correlation corr(T, M) degrades as thermal
fluctuations or electrical driver jitter increase on phase shifters.
Performs Monte Carlo trials across phase noise standard deviations.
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
    Type3MZIMesh,
    fit_target_matrix,
    evaluate_phase_noise,
)


def run_phase_noise_test(
    N: int = 4,
    num_trials: int = 30,
    seed: int = 42,
    output_plot: str = "phase_noise_study.png",
):
    print("=" * 70)
    print(f"TEST A: PHASE NOISE & THERMAL JITTER SENSITIVITY (N = {N}x{N})")
    print(f"Monte Carlo trials per point: {num_trials} | Seed: {seed}")
    print("=" * 70)

    np.random.seed(seed)
    T_target = np.random.uniform(-0.5, 0.5, size=(N, N))

    print("\n1. Fitting initial nominal matrix on ideal mesh (epsilon=0, alpha=1.0)...")
    t0 = time.time()
    fit_res = fit_target_matrix(T_target, mesh_type="type3", method="scipy", max_iter=300, n_restarts=8)
    thetas_nom = fit_res["thetas"]
    corr_nom = fit_res["corr"]
    print(f"   Done in {time.time()-t0:.2f}s | Nominal corr(T, M): {corr_nom:.5f}")

    print(f"\n2. Running Monte Carlo phase noise sweep (0 to 14.3 degrees)...")
    mesh = Type3MZIMesh(N)
    noise_stds_rad = np.linspace(0.0, 0.25, 11)
    noise_stds_deg = noise_stds_rad * (180.0 / np.pi)

    t0 = time.time()
    res = evaluate_phase_noise(mesh, thetas_nom, T_target, noise_stds_rad, num_trials=num_trials, seed=seed)
    print(f"   Done in {time.time()-t0:.2f}s\n")

    print("-" * 70)
    print(f"{'Jitter (deg)':>14} | {'Mean corr':>12} | {'Std corr':>10} | {'Min corr':>10} | {'Max corr':>10}")
    print("-" * 70)
    for deg, m, s, mn, mx in zip(noise_stds_deg, res["mean_corr"], res["std_corr"], res["min_corr"], res["max_corr"]):
        print(f"{deg:14.2f} | {m:12.5f} | {s:10.5f} | {mn:10.5f} | {mx:10.5f}")
    print("-" * 70)

    # Plot dedicated high-res chart
    plt.figure(figsize=(8, 6), dpi=300)
    plt.plot(noise_stds_deg, res["mean_corr"], color="#1f77b4", lw=2.5, marker="o", label="Type 3 Mean corr")
    plt.fill_between(
        noise_stds_deg,
        res["mean_corr"] - res["std_corr"],
        res["mean_corr"] + res["std_corr"],
        color="#1f77b4",
        alpha=0.25,
        label=r"$\pm 1\sigma$ Monte Carlo Confidence Interval",
    )
    plt.axhline(0.99, color="gray", ls="--", lw=1.2, label="High fidelity threshold (0.99)")
    plt.title(f"Phase Noise / Thermal Jitter Sensitivity (N = {N}x{N})", fontweight="bold", fontsize=13)
    plt.xlabel(r"Phase Noise Standard Deviation $\sigma_\theta$ (degrees)", fontsize=11)
    plt.ylabel(r"Matrix Correlation Metric $\mathrm{corr}(T, M)$", fontsize=11)
    plt.ylim(0.50, 1.02)
    plt.grid(True, alpha=0.4)
    plt.legend(loc="lower left", framealpha=0.9, fontsize=10)
    plt.tight_layout()

    out_path = Path(output_plot).resolve()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()
    print(f"\n[+] Saved dedicated plot to: {out_path}")
    print("=" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Phase Noise Sensitivity Test")
    parser.add_argument("--size", type=int, default=4, help="Matrix dimension N (default: 4)")
    parser.add_argument("--trials", type=int, default=30, help="Monte Carlo trials per point (default: 30)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--output", type=str, default="phase_noise_study.png", help="Output plot filename")
    args = parser.parse_args()

    run_phase_noise_test(N=args.size, num_trials=args.trials, seed=args.seed, output_plot=args.output)
