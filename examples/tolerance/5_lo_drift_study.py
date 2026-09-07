#!/usr/bin/env python3
"""
Test E: Local Oscillator (LO) Sensitivity & Degradation Study
=============================================================
Compares the impact of optical Local Oscillator (LO) phase drift between:
  1. Type 0: Coherent SVD Mesh (2N^2 phase shifters, homodyne field detection with LO)
  2. GridUnitary: Coherent Pseudo-Real Clements Mesh (N(N-1) phase shifters, homodyne detection with LO)
  3. FFTUnitary: Coherent Pseudo-Real Butterfly Mesh (N log2(N) phase shifters, homodyne detection with LO)
  4. Type 3: Incoherent Simplified Mesh (N^2 phase shifters, balanced optical power subtraction, NO LO)

Evaluates:
  (a) Deterministic LO phase rotation: Delta phi_LO in [0, pi] rad (0 deg to 180 deg)
  (b) Stochastic LO phase jitter: sigma_LO in [0, 0.5] rad
  (c) Compound degradation: Internal phase noise (sigma_theta = 0.05 rad) + LO jitter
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
    GridUnitaryMZIMesh,
    FFTUnitaryMZIMesh,
    figure_of_merit_corr,
    apply_phase_noise,
    compare_lo_drift_sensitivity,
)


def run_lo_drift_study(
    N: int = 4,
    num_trials: int = 30,
    seed: int = 42,
    output_dir: Path = None,
):
    print("=" * 80)
    print(f"TEST E: LOCAL OSCILLATOR (LO) SENSITIVITY & COHERENT VS INCOHERENT COMPARISON")
    print(f"Matrix Dimension: {N}x{N} | Monte Carlo Trials: {num_trials} | Seed: {seed}")
    print("=" * 80)

    if output_dir is None:
        output_dir = Path(__file__).resolve().parent.parent.parent / "report" / "Images"
    output_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    T_target = rng.uniform(-0.5, 0.5, size=(N, N))

    print("\n1. Compiling target matrix onto all 4 architectures...")
    # 1. Type 0
    t0_mesh = Type0MZIMesh(N)
    fit_t0 = t0_mesh.fit_target_matrix(T_target, max_iter=250, n_restarts=6, seed=seed)
    th_t0, s_t0 = fit_t0["thetas"], fit_t0["sigma"]
    print(f"   [Type 0 SVD]        Baseline corr: {fit_t0['corr']:.4f} | MZI: {2 * N*(N-1)//2 + N} | Depth: {2*N + 1}")

    # 2. GridUnitary (Clements Pseudo-Real)
    grid_mesh = GridUnitaryMZIMesh(N)
    fit_grid = grid_mesh.fit_target_matrix(T_target, max_iter=250, n_restarts=6, seed=seed)
    th_grid = fit_grid["thetas"]
    print(f"   [GridUnitary]       Baseline corr: {fit_grid['corr']:.4f} | MZI: {grid_mesh.num_mzis} | Depth: {grid_mesh.depth}")

    # 3. FFTUnitary (Butterfly Pseudo-Real)
    fft_mesh = FFTUnitaryMZIMesh(N)
    fit_fft = fft_mesh.fit_target_matrix(T_target, max_iter=250, n_restarts=6, seed=seed)
    th_fft = fit_fft["thetas"]
    print(f"   [FFTUnitary]        Baseline corr: {fit_fft['corr']:.4f} | MZI: {fft_mesh.num_mzis} | Depth: {fft_mesh.depth}")

    # 4. Type 3 (Incoherent Unistochastic)
    t3_mesh = Type3MZIMesh(N)
    fit_t3 = t3_mesh.fit_target_matrix(T_target, max_iter=250, n_restarts=6, seed=seed)
    th_t3 = fit_t3["thetas"]
    print(f"   [Type 3 Incoherent] Baseline corr: {fit_t3['corr']:.4f} | MZI: {t3_mesh.num_mzis} | Depth: {t3_mesh.depth} (NO LO!)")

    # -------------------------------------------------------------------------
    # PART A: Deterministic LO Phase Drift Sweep (0 to 180 degrees)
    # -------------------------------------------------------------------------
    print("\n2. Executing Deterministic LO Phase Drift Sweep (Delta phi_LO in [0, pi])...")
    drift_deg = np.linspace(0.0, 180.0, 37)
    drift_rad = np.radians(drift_deg)

    corr_det_t0 = []
    corr_det_grid = []
    corr_det_fft = []
    corr_det_t3 = []

    for lo in drift_rad:
        # Type 0
        M0 = np.real(t0_mesh.forward(th_t0, sigma=s_t0, lo_drift=lo))
        corr_det_t0.append(figure_of_merit_corr(T_target, M0))

        # GridUnitary
        Mg = grid_mesh.forward(th_grid, lo_drift=lo)
        corr_det_grid.append(figure_of_merit_corr(T_target, Mg))

        # FFTUnitary
        Mf = fft_mesh.forward(th_fft, lo_drift=lo)
        corr_det_fft.append(figure_of_merit_corr(T_target, Mf))

        # Type 3 (completely unaffected)
        M3 = t3_mesh.forward(th_t3)
        corr_det_t3.append(figure_of_merit_corr(T_target, M3))

    # -------------------------------------------------------------------------
    # PART B: Stochastic LO Jitter Sweep (Monte Carlo)
    # -------------------------------------------------------------------------
    print("3. Executing Stochastic LO Jitter Sweep (sigma_LO in [0, 0.5] rad)...")
    sigma_lo_rad = np.array([0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50])
    sigma_lo_deg = np.degrees(sigma_lo_rad)

    stoch_results = {
        "type0": {"means": [], "stds": []},
        "grid": {"means": [], "stds": []},
        "fft": {"means": [], "stds": []},
        "type3": {"means": [], "stds": []},
    }

    for s_lo in sigma_lo_rad:
        c0_list, cg_list, cf_list, c3_list = [], [], [], []
        for _ in range(num_trials):
            lo_val = float(rng.normal(0.0, s_lo)) if s_lo > 0.0 else 0.0

            M0 = np.real(t0_mesh.forward(th_t0, sigma=s_t0, lo_drift=lo_val))
            c0_list.append(figure_of_merit_corr(T_target, M0))

            Mg = grid_mesh.forward(th_grid, lo_drift=lo_val)
            cg_list.append(figure_of_merit_corr(T_target, Mg))

            Mf = fft_mesh.forward(th_fft, lo_drift=lo_val)
            cf_list.append(figure_of_merit_corr(T_target, Mf))

            M3 = t3_mesh.forward(th_t3)
            c3_list.append(figure_of_merit_corr(T_target, M3))

        for key, vals in zip(["type0", "grid", "fft", "type3"], [c0_list, cg_list, cf_list, c3_list]):
            stoch_results[key]["means"].append(float(np.mean(vals)))
            stoch_results[key]["stds"].append(float(np.std(vals)))

    # -------------------------------------------------------------------------
    # PART C: Coupled Global Stochastic Noise (sigma_theta = sigma_LO = sigma)
    # -------------------------------------------------------------------------
    print("4. Executing Coupled Global Stochastic Noise Test (sigma_theta = sigma_LO = sigma)...")
    sigma_global_rad = np.array([0.0, 0.02, 0.05, 0.08, 0.12, 0.16, 0.20, 0.25])
    sigma_global_deg = np.degrees(sigma_global_rad)

    comp_results = {
        "type3": {"means": [], "stds": []},
        "type0": {"means": [], "stds": []},
        "grid": {"means": [], "stds": []},
        "fft": {"means": [], "stds": []},
    }

    for s in sigma_global_rad:
        c0_list, cg_list, cf_list, c3_list = [], [], [], []
        for _ in range(num_trials):
            lo_val = float(rng.normal(0.0, s)) if s > 0.0 else 0.0

            nth_0 = apply_phase_noise(th_t0, sigma=s, rng=rng) if s > 0.0 else th_t0.copy()
            M0 = np.real(t0_mesh.forward(nth_0, sigma=s_t0, lo_drift=lo_val))
            c0_list.append(figure_of_merit_corr(T_target, M0))

            nth_g = apply_phase_noise(th_grid, sigma=s, rng=rng) if s > 0.0 else th_grid.copy()
            Mg = grid_mesh.forward(nth_g, lo_drift=lo_val)
            cg_list.append(figure_of_merit_corr(T_target, Mg))

            nth_f = apply_phase_noise(th_fft, sigma=s, rng=rng) if s > 0.0 else th_fft.copy()
            Mf = fft_mesh.forward(nth_f, lo_drift=lo_val)
            cf_list.append(figure_of_merit_corr(T_target, Mf))

            # Type 3 has NO LO: it only experiences internal phase noise on its phase shifters
            nth_3 = apply_phase_noise(th_t3, sigma=s, rng=rng) if s > 0.0 else th_t3.copy()
            M3 = t3_mesh.forward(nth_3)
            c3_list.append(figure_of_merit_corr(T_target, M3))

        for key, vals in zip(["type0", "grid", "fft", "type3"], [c0_list, cg_list, cf_list, c3_list]):
            comp_results[key]["means"].append(float(np.mean(vals)))
            comp_results[key]["stds"].append(float(np.std(vals)))

    # -------------------------------------------------------------------------
    # PRINT SUMMARY TABLES
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("TABLE 1: PURE STOCHASTIC LO JITTER (sigma_theta = 0)")
    print(f"{'LO Jitter (deg)':>15} | {'Type 3 (Incoh)':>14} | {'Type 0 (SVD)':>13} | {'GridUnitary':>13} | {'FFTUnitary':>13}")
    print("-" * 80)
    for deg, m3, m0, mg, mf in zip(
        sigma_lo_deg,
        stoch_results["type3"]["means"],
        stoch_results["type0"]["means"],
        stoch_results["grid"]["means"],
        stoch_results["fft"]["means"],
    ):
        print(f"{deg:15.1f} | {m3:14.4f} | {m0:13.4f} | {mg:13.4f} | {mf:13.4f}")
    print("=" * 80)

    print("\n" + "=" * 80)
    print("TABLE 2: COUPLED GLOBAL NOISE (sigma_theta = sigma_LO = sigma)")
    print(f"{'Global Noise (deg)':>18} | {'Type 3 (Incoh)':>14} | {'Type 0 (SVD)':>13} | {'GridUnitary':>13} | {'FFTUnitary':>13}")
    print("-" * 80)
    for deg, m3, m0, mg, mf in zip(
        sigma_global_deg,
        comp_results["type3"]["means"],
        comp_results["type0"]["means"],
        comp_results["grid"]["means"],
        comp_results["fft"]["means"],
    ):
        print(f"{deg:18.1f} | {m3:14.4f} | {m0:13.4f} | {mg:13.4f} | {mf:13.4f}")
    print("=" * 80)

    # -------------------------------------------------------------------------
    # PLOTTING
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.2), dpi=300)

    colors = {
        "type3": "#1f77b4",     # Blue
        "type0": "#d62728",     # Red
        "grid": "#2ca02c",      # Green
        "fft": "#9467bd",       # Purple
    }

    labels = {
        "type3": "Type 3: Incoherent (NO LO)",
        "type0": "Type 0: Coherent SVD",
        "grid": "GridUnitary (Clements)",
        "fft": "FFTUnitary (Butterfly)",
    }

    # Panel 1: Deterministic LO Phase Drift
    ax1 = axes[0]
    ax1.plot(drift_deg, corr_det_t3, lw=2.5, color=colors["type3"], label=labels["type3"])
    ax1.plot(drift_deg, corr_det_t0, lw=2.0, linestyle="--", color=colors["type0"], label=labels["type0"])
    ax1.plot(drift_deg, corr_det_grid, lw=2.0, linestyle="-.", color=colors["grid"], label=labels["grid"])
    ax1.plot(drift_deg, corr_det_fft, lw=2.0, linestyle=":", color=colors["fft"], label=labels["fft"])
    ax1.axhline(0.0, color="gray", lw=0.8, linestyle=":")
    ax1.set_title(r"(a) Deterministic LO Phase Drift ($\sigma_\theta = 0$)", fontweight="bold", fontsize=11)
    ax1.set_xlabel(r"LO Phase Offset $\Delta\phi_{\mathrm{LO}}$ (degrees)", fontsize=10)
    ax1.set_ylabel(r"Matrix Correlation $\mathrm{corr}(\mathbf{T}, \mathbf{M})$", fontsize=10)
    ax1.set_ylim(-1.05, 1.05)
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="lower left", fontsize=8.5)

    # Panel 2: Stochastic LO Jitter (Monte Carlo)
    ax2 = axes[1]
    for k in ["type3", "type0", "grid", "fft"]:
        means = np.array(stoch_results[k]["means"])
        stds = np.array(stoch_results[k]["stds"])
        ax2.plot(sigma_lo_deg, means, marker="o" if k == "type3" else "^", lw=2.2, ms=5, color=colors[k], label=labels[k])
        ax2.fill_between(sigma_lo_deg, means - stds, means + stds, color=colors[k], alpha=0.15)
    ax2.set_title(r"(b) Pure Stochastic LO Jitter ($\sigma_\theta = 0$)", fontweight="bold", fontsize=11)
    ax2.set_xlabel(r"LO Phase Noise $\sigma_{\mathrm{LO}}$ (degrees)", fontsize=10)
    ax2.set_ylabel(r"Matrix Correlation $\mathrm{corr}(\mathbf{T}, \mathbf{M})$", fontsize=10)
    ax2.set_ylim(-0.1, 1.05)
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="lower left", fontsize=8.5)

    # Panel 3: Coupled Global Noise (Internal + LO simultaneously)
    ax3 = axes[2]
    for k in ["type3", "type0", "grid", "fft"]:
        means = np.array(comp_results[k]["means"])
        stds = np.array(comp_results[k]["stds"])
        ax3.plot(sigma_global_deg, means, marker="s" if k == "type3" else "v", lw=2.2, ms=5, color=colors[k], label=labels[k])
        ax3.fill_between(sigma_global_deg, means - stds, means + stds, color=colors[k], alpha=0.15)
    ax3.set_title(r"(c) Coupled Global Noise ($\sigma_\theta = \sigma_{\mathrm{LO}} = \sigma$)", fontweight="bold", fontsize=11)
    ax3.set_xlabel(r"Global Phase Noise $\sigma$ (degrees)", fontsize=10)
    ax3.set_ylabel(r"Matrix Correlation $\mathrm{corr}(\mathbf{T}, \mathbf{M})$", fontsize=10)
    ax3.set_ylim(-0.1, 1.05)
    ax3.grid(True, alpha=0.3)
    ax3.legend(loc="lower left", fontsize=8.5)

    plt.tight_layout()
    plot_file = output_dir / "lo_drift_study.png"
    plt.savefig(plot_file, bbox_inches="tight")
    plt.close()
    print(f"\nSaved publication-quality figure to:\n  - {plot_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LO Drift Sensitivity & Coherent vs Incoherent Benchmark")
    parser.add_argument("--dim", type=int, default=4, help="Matrix dimension N (default: 4)")
    parser.add_argument("--trials", type=int, default=30, help="Monte Carlo trials per step (default: 30)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    args = parser.parse_args()

    run_lo_drift_study(N=args.dim, num_trials=args.trials, seed=args.seed)
