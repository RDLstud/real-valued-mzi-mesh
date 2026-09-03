#!/usr/bin/env python3
"""
Test B: 3-dB Coupler Imbalance Tolerance & In-Situ Tuning
=========================================================
Reproduces Figure 5A of Wu et al. 2023.
Compares:
  - Open-Loop Deployment: Ideal phases applied directly to imperfect chip (degrades quickly).
  - In-Situ Calibration: Direct tuning on the physical chip with warm-start tracking (absorbs defects).
"""

import sys
import argparse
import time
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

# Add src to python path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src"))

from photonic_mzi import evaluate_coupler_imbalance_robustness


def run_coupler_imbalance_test(
    N: int = 4,
    alpha: float = 0.94,
    seed: int = 42,
    output_plot: str = "coupler_imbalance_study.png",
):
    print("=" * 75)
    print(f"TEST B: 3-dB COUPLER IMBALANCE TOLERANCE & IN-SITU TUNING (N = {N}x{N})")
    print(f"Wu et al. 2023 Reproduction | Loss alpha = {alpha} (~0.27 dB/MZI)")
    print("=" * 75)

    np.random.seed(seed)
    T_target = np.random.uniform(-0.5, 0.5, size=(N, N))
    epsilons = [0.0, 0.05, 0.10, 0.15, 0.20]

    print("\nRunning coupler imbalance evaluation (Open-Loop vs In-Situ Tuning)...")
    t0 = time.time()
    res = evaluate_coupler_imbalance_robustness(
        T_target, epsilons=epsilons, alpha=alpha, method="scipy", max_iter=200, seed=seed
    )
    print(f"Done in {time.time()-t0:.2f}s\n")

    print("-" * 75)
    print(f"{'Imbalance (eps)':>16} | {'Splitting Ratio':>18} | {'Open-Loop corr':>16} | {'In-Situ Tuned corr':>18}")
    print("-" * 75)
    for eps, op, ins in zip(res["epsilons"], res["open_loop_corrs"], res["in_situ_corrs"]):
        split_str = f"{int(round((0.5+eps/2)*100))}:{int(round((0.5-eps/2)*100))}"
        print(f"{eps:16.2f} | {split_str:>18} | {op:16.5f} | {ins:18.5f}")
    print("-" * 75)

    # Plot dedicated high-res chart
    plt.figure(figsize=(8, 6), dpi=300)
    eps = res["epsilons"]
    plt.plot(eps, res["open_loop_corrs"], marker="s", color="#d62728", lw=2.2, ms=7, label="Open-Loop (no recalibration)")
    plt.plot(eps, res["in_situ_corrs"], marker="o", color="#2ca02c", lw=2.4, ms=7, label=f"In-Situ Tuning on Chip (alpha={alpha})")
    plt.axhline(0.999, color="#2ca02c", ls=":", lw=1.3, label="Wu et al. benchmark (0.999)")
    plt.title(r"3-dB Coupler Imbalance Tolerance ($\epsilon$) & In-Situ Tuning", fontweight="bold", fontsize=13)
    plt.xlabel(r"Coupler Power Splitting Imbalance $\epsilon$ (Splitting error $50\% \pm \epsilon$)", fontsize=11)
    plt.ylabel(r"Matrix Correlation Metric $\mathrm{corr}(T, M)$", fontsize=11)
    plt.ylim(0.55, 1.01)
    plt.grid(True, alpha=0.4)
    plt.legend(loc="lower left", framealpha=0.9, fontsize=10)
    plt.tight_layout()

    out_path = Path(output_plot).resolve()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()
    print(f"\n[+] Saved dedicated plot to: {out_path}")
    print("=" * 75)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Coupler Imbalance Tolerance Test")
    parser.add_argument("--size", type=int, default=4, help="Matrix dimension N (default: 4)")
    parser.add_argument("--alpha", type=float, default=0.94, help="MZI transmission factor alpha (default: 0.94)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--output", type=str, default="coupler_imbalance_study.png", help="Output plot filename")
    args = parser.parse_args()

    run_coupler_imbalance_test(N=args.size, alpha=args.alpha, seed=args.seed, output_plot=args.output)
