#!/usr/bin/env python3
"""
Test E: Thermal Crosstalk Diffusion & Inverse Pre-Compensation
==============================================================
Models heat diffusion between adjacent integrated thermo-optic phase shifters:
  theta_effective = (I + C) @ theta_commanded
Demonstrates:
  1. Uncompensated degradation: heat leakage degrades matrix computing fidelity.
  2. Electronic pre-compensation: applying (I + C)^(-1) cancels thermal spreading.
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
    figure_of_merit_corr,
    build_thermal_crosstalk_matrix,
    compensate_thermal_crosstalk,
)


def run_thermal_crosstalk_test(
    N: int = 4,
    seed: int = 42,
    output_plot: str = "thermal_crosstalk_study.png",
):
    print("=" * 75)
    print(f"TEST E: THERMAL CROSSTALK & PRE-COMPENSATION STUDY (N = {N}x{N})")
    print("Evaluating heat diffusion between integrated phase shifters")
    print("=" * 75)

    np.random.seed(seed)
    T_target = np.random.uniform(-0.5, 0.5, size=(N, N))

    print("\n1. Fitting nominal target matrix without crosstalk...")
    t0 = time.time()
    fit_res = fit_target_matrix(T_target, mesh_type="type3", method="scipy", max_iter=300, n_restarts=8)
    thetas_nom = fit_res["thetas"]
    corr_nom = fit_res["corr"]
    print(f"   Done in {time.time()-t0:.2f}s | Nominal corr: {corr_nom:.5f}")

    print("\n2. Sweeping thermal coupling coefficient c (0% to 15% heat leakage)...")
    mesh = Type3MZIMesh(N)
    coupling_coeffs = np.array([0.0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15])

    uncompensated_corrs = []
    compensated_corrs = []

    for c in coupling_coeffs:
        C = build_thermal_crosstalk_matrix(mesh.num_params, coupling_coeff=c)
        
        # 1. Uncompensated: Commanded = thetas_nom, Effective = (I + C) @ thetas_nom
        th_eff_uncomp = np.mod((np.eye(mesh.num_params) + C) @ thetas_nom, 2.0 * np.pi)
        M_uncomp = mesh.forward(th_eff_uncomp)
        uncompensated_corrs.append(figure_of_merit_corr(T_target, M_uncomp))
        
        # 2. Pre-compensated: Commanded = (I + C)^(-1) @ thetas_nom
        th_cmd = compensate_thermal_crosstalk(thetas_nom, coupling_coeff=c)
        th_eff_comp = np.mod((np.eye(mesh.num_params) + C) @ th_cmd, 2.0 * np.pi)
        M_comp = mesh.forward(th_eff_comp)
        compensated_corrs.append(figure_of_merit_corr(T_target, M_comp))

    print("-" * 75)
    print(f"{'Coupling c':>12} | {'Heat Leakage (%)':>18} | {'Uncompensated corr':>20} | {'Pre-Compensated corr':>20}")
    print("-" * 75)
    for c, un, comp in zip(coupling_coeffs, uncompensated_corrs, compensated_corrs):
        print(f"{c:12.2f} | {c*100:17.1f}% | {un:20.5f} | {comp:20.5f}")
    print("-" * 75)

    # Plot dedicated high-res chart
    plt.figure(figsize=(8, 6), dpi=300)
    plt.plot(coupling_coeffs * 100, uncompensated_corrs, marker="s", color="#d62728", lw=2.4, ms=7, label="Uncompensated (Thermal Diffusion Active)")
    plt.plot(coupling_coeffs * 100, compensated_corrs, marker="o", color="#2ca02c", lw=2.4, ms=7, label=r"Electronic Pre-Compensation $(I + C)^{-1}$")
    plt.axhline(corr_nom, color="black", ls=":", lw=1.2, label=f"Ideal Zero-Crosstalk Limit ({corr_nom:.4f})")
    plt.title(f"Thermal Crosstalk Diffusion & Inverse Pre-Compensation (N = {N}x{N})", fontweight="bold", fontsize=13)
    plt.xlabel(r"Thermal Crosstalk Coupling Strength $c$ (%)", fontsize=11)
    plt.ylabel(r"Matrix Correlation Metric $\mathrm{corr}(T, M)$", fontsize=11)
    plt.ylim(0.60, 1.01)
    plt.grid(True, alpha=0.4)
    plt.legend(loc="lower left", framealpha=0.9, fontsize=10)
    plt.tight_layout()

    out_path = Path(output_plot).resolve()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()
    print(f"\n[+] Saved dedicated plot to: {out_path}")
    print("=" * 75)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Thermal Crosstalk Test")
    parser.add_argument("--size", type=int, default=4, help="Matrix dimension N (default: 4)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--output", type=str, default="thermal_crosstalk_study.png", help="Output plot filename")
    args = parser.parse_args()

    run_thermal_crosstalk_test(N=args.size, seed=args.seed, output_plot=args.output)
