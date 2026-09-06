#!/usr/bin/env python3
"""
Test E: Thermal Crosstalk Diffusion & Pre-Compensation (I + C)^(-1)
===================================================================
Simulates thermal diffusion between adjacent thermo-optic phase shifters on chip.
Compares:
  - Open-Loop (Uncompensated): Thermal crosstalk shifts phases theta_act = (I + C) @ theta.
  - Pre-Compensated: Drive phases calculated via matrix inversion theta_drive = (I + C)^(-1) @ theta.
  - In-Situ Calibration: Closed-loop tuning directly on the thermally coupled chip.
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
    generate_thermal_crosstalk_matrix,
    apply_thermal_crosstalk,
    precompensate_thermal_crosstalk,
    calibrate_in_situ,
)


def run_thermal_crosstalk_test(
    N: int = 4,
    seed: int = 42,
    output_plot: str = "thermal_crosstalk_study.png",
):
    print("=" * 75)
    print(f"TEST E: THERMAL CROSSTALK DIFFUSION & PRE-COMPENSATION (N = {N}x{N})")
    print("Model: theta_actual = (I + C) @ theta_drive | Inversion: (I + C)^(-1)")
    print("=" * 75)

    np.random.seed(seed)
    T_target = np.random.uniform(-0.5, 0.5, size=(N, N))

    print("\n1. Fitting nominal target matrix on ideal mesh...")
    t0 = time.time()
    fit_res = fit_target_matrix(T_target, mesh_type="type3", method="scipy", max_iter=250, n_restarts=6)
    thetas_nom = fit_res["thetas"]
    corr_nom = fit_res["corr"]
    print(f"   Done in {time.time()-t0:.2f}s | Nominal corr: {corr_nom:.5f}")

    num_params = len(thetas_nom)
    mesh = Type3MZIMesh(N)

    # Sweep adjacent coupling strength from 0% to 20%
    couplings = [0.0, 0.03, 0.06, 0.10, 0.15, 0.20]
    open_corrs = []
    precomp_corrs = []
    insitu_corrs = []
    current_thetas = thetas_nom.copy()

    print("\n2. Evaluating Thermal Crosstalk Sweeps...")
    print("-" * 75)
    print(f"{'Coupling gamma':>14} | {'Open-Loop corr':>16} | {'Pre-Comp corr':>16} | {'In-Situ corr':>14}")
    print("-" * 75)

    for gamma in couplings:
        C = generate_thermal_crosstalk_matrix(num_params, coupling_strength=gamma, decay=1.0)

        # 1. Open-loop (uncompensated drive: thetas_nom applied directly)
        th_open = apply_thermal_crosstalk(thetas_nom, C)
        M_open = mesh.forward(th_open)
        c_open = figure_of_merit_corr(T_target, M_open)
        open_corrs.append(c_open)

        # 2. Pre-compensated: drive = (I + C)^(-1) @ thetas_nom
        th_drive = precompensate_thermal_crosstalk(thetas_nom, C)
        th_precomp = apply_thermal_crosstalk(th_drive, C)
        M_precomp = mesh.forward(th_precomp)
        c_precomp = figure_of_merit_corr(T_target, M_precomp)
        precomp_corrs.append(c_precomp)

        # 3. In-situ calibration on the thermally coupled chip with continuous tracking
        class ThermalCoupledMesh:
            def __init__(self, base_mesh, C_mat):
                self.base = base_mesh
                self.C = C_mat
                self.num_params = base_mesh.num_params

            def forward(self, th):
                th_act = apply_thermal_crosstalk(th, self.C)
                return self.base.forward(th_act)

        coupled_chip = ThermalCoupledMesh(mesh, C)
        cal_res = calibrate_in_situ(coupled_chip, T_target, init_thetas=current_thetas, max_iter=200, seed=seed)
        c_insitu = cal_res["corr"]
        insitu_corrs.append(c_insitu)
        current_thetas = cal_res["thetas"].copy()

        print(f"{gamma:14.2f} | {c_open:16.5f} | {c_precomp:16.5f} | {c_insitu:14.5f}")

    print("-" * 75)

    # Plot
    plt.figure(figsize=(8, 6), dpi=300)
    plt.plot(couplings, open_corrs, marker="s", color="#d62728", lw=2.2, ms=7, label="Open-Loop (Uncompensated)")
    plt.plot(couplings, precomp_corrs, marker="^", color="#1f77b4", lw=2.2, ms=7, label=r"Pre-Compensated $(I + C)^{-1}$")
    plt.plot(couplings, insitu_corrs, marker="o", color="#2ca02c", lw=2.2, ms=7, label="In-Situ Closed-Loop Tuning")
    plt.axhline(0.999, color="gray", ls=":", lw=1.2, label="High-Fidelity Benchmark (0.999)")
    plt.title(r"Thermal Crosstalk Diffusion & Compensation in Type 3 Mesh ($N=4\times4$)", fontweight="bold", fontsize=12)
    plt.xlabel(r"Adjacent Thermal Coupling Coefficient $\gamma$ ($C_{ij}$)", fontsize=11)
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
    parser = argparse.ArgumentParser(description="Run Thermal Crosstalk Test")
    parser.add_argument("--size", type=int, default=4, help="Matrix dimension N (default: 4)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--output", type=str, default="thermal_crosstalk_study.png", help="Output plot filename")
    args = parser.parse_args()

    run_thermal_crosstalk_test(N=args.size, seed=args.seed, output_plot=args.output)
