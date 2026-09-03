#!/usr/bin/env python3
"""
Test C: DAC Bit-Depth Quantization Resolution Impact
====================================================
Evaluates the minimum electronic DAC resolution (in bits) required to drive
thermo-optic phase shifters without degrading the optical matrix fidelity.
Identifies the resolution saturation point (e.g. 8 bits).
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
    evaluate_dac_resolution,
)


def run_dac_quantization_test(
    N: int = 4,
    seed: int = 42,
    output_plot: str = "dac_quantization_study.png",
):
    print("=" * 70)
    print(f"TEST C: DAC BIT-DEPTH QUANTIZATION RESOLUTION STUDY (N = {N}x{N})")
    print("Sweeping DAC resolution from 4 to 16 bits")
    print("=" * 70)

    np.random.seed(seed)
    T_target = np.random.uniform(-0.5, 0.5, size=(N, N))

    print("\n1. Fitting initial nominal continuous matrix (floating-point 64-bit)...")
    t0 = time.time()
    fit_res = fit_target_matrix(T_target, mesh_type="type3", method="scipy", max_iter=300, n_restarts=8)
    thetas_nom = fit_res["thetas"]
    corr_nom = fit_res["corr"]
    print(f"   Done in {time.time()-t0:.2f}s | Continuous corr: {corr_nom:.5f}")

    print("\n2. Evaluating DAC quantization steps...")
    mesh = Type3MZIMesh(N)
    bit_depths = [4, 5, 6, 7, 8, 9, 10, 12, 14, 16]
    res = evaluate_dac_resolution(mesh, thetas_nom, T_target, bit_depths=bit_depths)

    print("-" * 70)
    print(f"{'DAC Bits':>10} | {'Discrete Levels':>16} | {'Angular Step (deg)':>20} | {'Matrix corr':>14}")
    print("-" * 70)
    for b, c in zip(res["bits"], res["corrs"]):
        levels = 2 ** b
        step_deg = 360.0 / levels
        print(f"{b:10d} | {levels:16d} | {step_deg:20.4f} | {c:14.5f}")
    print("-" * 70)

    # Plot dedicated high-res chart
    plt.figure(figsize=(8, 6), dpi=300)
    plt.plot(res["bits"], res["corrs"], marker="D", color="#9467bd", lw=2.4, ms=7, label="Quantized corr")
    plt.axhline(corr_nom, color="black", ls=":", lw=1.2, label=f"Continuous float64 limit ({corr_nom:.4f})")
    plt.axhline(0.99, color="gray", ls="--", lw=1.2, label="0.99 high-fidelity threshold")
    plt.title(f"DAC Bit-Depth Resolution Impact (N = {N}x{N})", fontweight="bold", fontsize=13)
    plt.xlabel("DAC Resolution (Bits)", fontsize=11)
    plt.ylabel(r"Matrix Correlation Metric $\mathrm{corr}(T, M)$", fontsize=11)
    plt.xticks(bit_depths)
    plt.ylim(0.80, 1.01)
    plt.grid(True, alpha=0.4)
    plt.legend(loc="lower right", framealpha=0.9, fontsize=10)
    plt.tight_layout()

    out_path = Path(output_plot).resolve()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()
    print(f"\n[+] Saved dedicated plot to: {out_path}")
    print("=" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run DAC Bit-Depth Quantization Test")
    parser.add_argument("--size", type=int, default=4, help="Matrix dimension N (default: 4)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--output", type=str, default="dac_quantization_study.png", help="Output plot filename")
    args = parser.parse_args()

    run_dac_quantization_test(N=args.size, seed=args.seed, output_plot=args.output)
