#!/usr/bin/env python3
"""
Test F: Scalability, Optical Insertion Loss & Photodetector SNR Analysis
========================================================================
Analyzes how optical power, insertion loss (dB), and photodetector Signal-to-Noise
Ratio (SNR) scale as matrix dimension N grows from 4x4 up to 64x64.
Compares:
  - Type 0: Optical Depth = 2N + 1 (loss scales twice as fast).
  - Type 3: Optical Depth = N + 1 (halved loss in dB, preserving photodetector SNR).
"""

import sys
import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

# Add src to python path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src"))

from photonic_mzi import compute_optical_loss_and_snr


def run_optical_loss_snr_test(
    loss_per_mzi: float = 0.27,
    p_in_dbm: float = 10.0,
    output_plot: str = "optical_loss_snr_study.png",
):
    print("=" * 80)
    print("TEST F: SCALABILITY, OPTICAL INSERTION LOSS & SNR ANALYSIS (N = 4 to 64)")
    print(f"Parameters: loss_per_mzi = {loss_per_mzi:.2f} dB | Laser P_in = {p_in_dbm:.1f} dBm (10 mW)")
    print("=" * 80)

    matrix_sizes = [4, 8, 16, 32, 64]
    res = compute_optical_loss_and_snr(
        matrix_sizes=matrix_sizes,
        loss_per_mzi_db=loss_per_mzi,
        p_in_dbm=p_in_dbm,
    )

    print("\n1. Architectural Scalability & Optical Budget Summary:")
    print("-" * 80)
    print(f"{'N x N':>6} | {'Depth T0':>9} | {'Depth T3':>9} | {'Loss T0 (dB)':>12} | {'Loss T3 (dB)':>12} | {'dB Saved':>9} | {'SNR T0 (dB)':>11} | {'SNR T3 (dB)':>11}")
    print("-" * 80)
    for N, d0, d3, l0, l3, adv, snr0, snr3 in zip(
        res["sizes"],
        res["depth_type0"],
        res["depth_type3"],
        res["loss_type0_db"],
        res["loss_type3_db"],
        res["loss_advantage_db"],
        res["snr_type0_db"],
        res["snr_type3_db"],
    ):
        print(f"{N:>4}x{N:<1} | {d0:9d} | {d3:9d} | {l0:12.2f} | {l3:12.2f} | {adv:9.2f} | {snr0:11.1f} | {snr3:11.1f}")
    print("-" * 80)

    print("\n2. Electrical Power Dissipation (Thermo-Optic Heaters, ~15 mW/pi):")
    print("-" * 80)
    print(f"{'N x N':>6} | {'Heaters T0':>11} | {'Heaters T3':>11} | {'Power T0 (W)':>13} | {'Power T3 (W)':>13} | {'Power Saved':>12}")
    print("-" * 80)
    for N, p0, p3, w0, w3 in zip(
        res["sizes"],
        res["params_type0"],
        res["params_type3"],
        res["elec_power_type0_w"],
        res["elec_power_type3_w"],
    ):
        pct_saved = ((w0 - w3) / w0) * 100.0
        print(f"{N:>4}x{N:<1} | {p0:11d} | {p3:11d} | {w0:13.2f} | {w3:13.2f} | {pct_saved:11.1f}%")
    print("-" * 80)

    # Plot 2-panel publication figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6), dpi=300)

    # Panel 1: Optical Insertion Loss in dB
    ax1.plot(matrix_sizes, res["loss_type0_db"], marker="s", color="#ff7f0e", lw=2.4, ms=7, label="Type 0: Coherent SVD (Depth = 2N+1)")
    ax1.plot(matrix_sizes, res["loss_type3_db"], marker="o", color="#1f77b4", lw=2.4, ms=7, label="Type 3: Proposed (Depth = N+1)")
    ax1.fill_between(matrix_sizes, res["loss_type3_db"], res["loss_type0_db"], color="#2ca02c", alpha=0.15, label=r"Optical Power Saved by Type 3 (dB)")
    ax1.set_title("Total On-Chip Optical Insertion Loss (dB)", fontweight="bold", fontsize=12)
    ax1.set_xlabel("Matrix Dimension N (NxN)", fontsize=11)
    ax1.set_ylabel("Insertion Loss (dB)", fontsize=11)
    ax1.set_xticks(matrix_sizes)
    ax1.grid(True, alpha=0.4)
    ax1.legend(loc="upper left", framealpha=0.9, fontsize=10)

    # Panel 2: Photodetector Signal-to-Noise Ratio (SNR) in dB
    ax2.plot(matrix_sizes, res["snr_type0_db"], marker="s", color="#ff7f0e", lw=2.4, ms=7, label="Type 0: Coherent Detection SNR")
    ax2.plot(matrix_sizes, res["snr_type3_db"], marker="o", color="#1f77b4", lw=2.4, ms=7, label="Type 3: Balanced Detection SNR")
    ax2.axhline(10.0, color="gray", ls="--", lw=1.2, label="10 dB Minimal Working SNR")
    ax2.set_title("Photodetector Signal-to-Noise Ratio (SNR)", fontweight="bold", fontsize=12)
    ax2.set_xlabel("Matrix Dimension N (NxN)", fontsize=11)
    ax2.set_ylabel("SNR (dB)", fontsize=11)
    ax2.set_xticks(matrix_sizes)
    ax2.grid(True, alpha=0.4)
    ax2.legend(loc="lower left", framealpha=0.9, fontsize=10)

    plt.tight_layout()
    out_path = Path(output_plot).resolve()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()
    print(f"\n[+] Saved dedicated plot to: {out_path}")
    print("=" * 80)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Optical Loss & SNR Scalability Analysis")
    parser.add_argument("--loss-mzi", type=float, default=0.27, help="Insertion loss per MZI block in dB (default: 0.27)")
    parser.add_argument("--power-in", type=float, default=10.0, help="Input laser power in dBm (default: 10 dBm)")
    parser.add_argument("--output", type=str, default="optical_loss_snr_study.png", help="Output plot filename")
    args = parser.parse_args()

    run_optical_loss_snr_test(loss_per_mzi=args.loss_mzi, p_in_dbm=args.power_in, output_plot=args.output)
