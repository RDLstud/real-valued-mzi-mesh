#!/usr/bin/env python3
"""
Comprehensive Unified Benchmark: All 5 Photonic Mesh Topologies
===============================================================
Provides a direct, head-to-head empirical comparison across all 5 MZI architectures:
1. Type 0: Coherent SVD mesh (Shen/Clements: 2N^2 phase shifters, depth 2N+1, coherent field detection + LO).
2. Type 1: Incoherent positive-valued mesh (N^2 phase shifters, depth 2N+1, direct intensity detection).
3. Type 2: Incoherent excess reference port subtraction mesh (N^2 phase shifters, depth 2N+1, balanced photodetection).
4. Type 3: Incoherent simplified unistochastic mesh (Wu et al.: N^2 phase shifters, depth N+1, balanced photodetection).
5. Pseudo-Real: Coherent homodyne in-phase detection mesh (Tian et al.: N^2 phase shifters, depth N, homodyne with LO).

Generates a publication-grade 4-panel figure illustrating:
- (A) Representational Expressivity on Signed vs. Positive Matrices (The "Type 1 Sign Barrier").
- (B) Local Oscillator (LO) Phase Drift Sensitivity (Coherent Vulnerability vs. Incoherent Immunity).
- (C) Phase Jitter Noise Degradation across signed architectures.
- (D) Physical Hardware Resource Scaling (Depth, Phase Shifters, Laser/LO Constraints).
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
    Type1MZIMesh,
    Type2MZIMesh,
    Type3MZIMesh,
    PseudoRealMZIMesh,
    figure_of_merit_corr,
    apply_phase_noise,
)


def run_all_topologies_comparison(
    N: int = 4,
    seed: int = 42,
    num_noise_trials: int = 25,
    output_dir: str = "report/Images",
):
    print("=" * 75)
    print("UNIFIED BENCHMARK: COMPARING ALL 5 PHOTONIC MZI TOPOLOGIES")
    print(f"Matrix Dimension: {N}x{N} | Seed: {seed} | Monte Carlo Trials: {num_noise_trials}")
    print("=" * 75)

    rng = np.random.default_rng(seed)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------------------------------
    # PART 1: Expressivity (Signed vs Positive Target Matrices)
    # -------------------------------------------------------------------------
    print("\n[1/4] Evaluating Expressivity on Positive vs. Signed Real Targets...")
    T_pos = rng.uniform(0.1, 0.9, size=(N, N))
    T_signed = rng.uniform(-0.5, 0.5, size=(N, N))

    arch_names = ["Type 0\n(SVD)", "Type 1\n(Positive)", "Type 2\n(Excess Ref)", "Type 3\n(Simplified)", "Pseudo-Real\n(Homodyne)"]
    corr_on_pos = []
    corr_on_signed = []

    # 1. Type 0
    m0 = Type0MZIMesh(N)
    f0_pos = m0.fit_target_matrix(T_pos, max_iter=250, n_restarts=4, seed=seed)
    f0_sgn = m0.fit_target_matrix(T_signed, max_iter=250, n_restarts=4, seed=seed)
    corr_on_pos.append(f0_pos["corr"])
    corr_on_signed.append(f0_sgn["corr"])

    # 2. Type 1
    m1 = Type1MZIMesh(N)
    f1_pos = m1.fit_target_matrix(T_pos, max_iter=250, n_restarts=4, seed=seed)
    f1_sgn = m1.fit_target_matrix(T_signed, max_iter=250, n_restarts=4, seed=seed)
    corr_on_pos.append(f1_pos["corr"])
    corr_on_signed.append(f1_sgn["corr"])

    # 3. Type 2
    m2 = Type2MZIMesh(N)
    f2_pos = m2.fit_target_matrix(T_pos, max_iter=250, n_restarts=4, seed=seed)
    f2_sgn = m2.fit_target_matrix(T_signed, max_iter=250, n_restarts=4, seed=seed)
    corr_on_pos.append(f2_pos["corr"])
    corr_on_signed.append(f2_sgn["corr"])

    # 4. Type 3
    from scipy.optimize import minimize
    def fit_t3(T_target):
        m3_inst = Type3MZIMesh(N)
        def loss(p):
            M = m3_inst.forward(p)
            c = figure_of_merit_corr(T_target, M)
            norm_m = np.linalg.norm(M)
            pen = 25.0 * max(0.0, 0.15 - norm_m) ** 2
            return (1.0 - c) + pen
        bounds = [(0.0, 2.0 * np.pi) for _ in range(m3_inst.num_params)]
        best_p, best_l = None, float("inf")
        for _ in range(4):
            p0 = rng.uniform(0.0, 2.0 * np.pi, size=m3_inst.num_params)
            res = minimize(loss, p0, bounds=bounds, method="L-BFGS-B", options={"maxiter": 250})
            if res.fun < best_l:
                best_l = res.fun
                best_p = res.x
        return {"thetas": best_p, "corr": figure_of_merit_corr(T_target, m3_inst.forward(best_p))}

    m3 = Type3MZIMesh(N)
    f3_pos = fit_t3(T_pos)
    f3_sgn = fit_t3(T_signed)
    corr_on_pos.append(f3_pos["corr"])
    corr_on_signed.append(f3_sgn["corr"])

    # 5. Pseudo-Real
    mp = PseudoRealMZIMesh(N, topology="grid")
    fp_pos = mp.fit_target_matrix(T_pos, max_iter=250, n_restarts=4, seed=seed)
    fp_sgn = mp.fit_target_matrix(T_signed, max_iter=250, n_restarts=4, seed=seed)
    corr_on_pos.append(fp_pos["corr"])
    corr_on_signed.append(fp_sgn["corr"])

    print("  Expressivity Results:")
    for name, cp, cs in zip(arch_names, corr_on_pos, corr_on_signed):
        print(f"    {name.replace(chr(10), ' '):<26} | Pos Target: {cp:.4f} | Signed Target: {cs:.4f}")

    # -------------------------------------------------------------------------
    # PART 2: Local Oscillator (LO) Phase Drift Sensitivity
    # -------------------------------------------------------------------------
    print("\n[2/4] Evaluating Local Oscillator (LO) Phase Drift Resilience...")
    lo_drift_deg = np.linspace(0.0, 90.0, 10)
    lo_drift_rad = np.deg2rad(lo_drift_deg)

    lo_corr_t0 = []
    lo_corr_pseudo = []
    lo_corr_t2 = []
    lo_corr_t3 = []

    for lo in lo_drift_rad:
        # Type 0 (Coherent field detection)
        M0 = np.real(m0.forward(f0_sgn["thetas"], sigma=f0_sgn["sigma"], lo_drift=lo))
        lo_corr_t0.append(figure_of_merit_corr(T_signed, M0))

        # Pseudo-Real (Coherent homodyne in-phase)
        Mp = mp.forward(fp_sgn["thetas"], lo_drift=lo)
        lo_corr_pseudo.append(figure_of_merit_corr(T_signed, Mp))

        # Incoherent (Type 2 & Type 3) - NO LO! Immune to drift.
        M2 = m2.forward(f2_sgn["thetas"])
        lo_corr_t2.append(figure_of_merit_corr(T_signed, M2))

        M3 = m3.forward(f3_sgn["thetas"])
        lo_corr_t3.append(figure_of_merit_corr(T_signed, M3))

    # -------------------------------------------------------------------------
    # PART 3: Phase Noise Tolerance Sweep (Signed Architectures)
    # -------------------------------------------------------------------------
    print("\n[3/4] Sweeping Phase Jitter Noise across Signed Architectures...")
    noise_deg_sweep = np.linspace(0.0, 10.0, 9)
    noise_rad_sweep = np.deg2rad(noise_deg_sweep)

    noise_corr_t0 = []
    noise_corr_t2 = []
    noise_corr_t3 = []
    noise_corr_pseudo = []

    for rad in noise_rad_sweep:
        c0_list, c2_list, c3_list, cp_list = [], [], [], []
        for _ in range(num_noise_trials):
            # Type 0
            nth0 = apply_phase_noise(f0_sgn["thetas"], rad, rng=rng)
            c0_list.append(figure_of_merit_corr(T_signed, np.real(m0.forward(nth0, sigma=f0_sgn["sigma"]))))

            # Type 2
            nth2 = apply_phase_noise(f2_sgn["thetas"], rad, rng=rng)
            c2_list.append(figure_of_merit_corr(T_signed, m2.forward(nth2)))

            # Type 3
            nth3 = apply_phase_noise(f3_sgn["thetas"], rad, rng=rng)
            c3_list.append(figure_of_merit_corr(T_signed, m3.forward(nth3)))

            # Pseudo-Real
            nthp = apply_phase_noise(fp_sgn["thetas"], rad, rng=rng)
            cp_list.append(figure_of_merit_corr(T_signed, mp.forward(nthp)))

        noise_corr_t0.append(np.mean(c0_list))
        noise_corr_t2.append(np.mean(c2_list))
        noise_corr_t3.append(np.mean(c3_list))
        noise_corr_pseudo.append(np.mean(cp_list))

    # -------------------------------------------------------------------------
    # PART 4: Resource Footprint & Hardware Properties
    # -------------------------------------------------------------------------
    print("\n[4/4] Generating Multi-Panel Publication Figure...")
    fig = plt.figure(figsize=(16, 12), dpi=300)

    # Subplot 1: Expressivity (Signed vs. Positive)
    ax1 = fig.add_subplot(2, 2, 1)
    x_indices = np.arange(len(arch_names))
    bar_width = 0.35

    bars1 = ax1.bar(x_indices - bar_width/2, corr_on_pos, bar_width, label="Positive Matrix Target ($T_{ij} \geq 0$)", color="#2ca02c", alpha=0.85, edgecolor="black", linewidth=0.8)
    bars2 = ax1.bar(x_indices + bar_width/2, corr_on_signed, bar_width, label="Signed Matrix Target ($T_{ij} \in \mathbb{R}$)", color="#1f77b4", alpha=0.85, edgecolor="black", linewidth=0.8)

    # Highlight Type 1 failure on signed matrices
    ax1.annotate(
        "Type 1 Sign Barrier:\nIntensity $|E|^2 \geq 0$\ncannot produce\nnegative weights!",
        xy=(1 + bar_width/2, corr_on_signed[1]),
        xytext=(1.1, 0.22),
        arrowprops=dict(facecolor="red", shrink=0.08, width=1.5, headwidth=7),
        fontsize=9.5,
        fontweight="bold",
        color="#d62728",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#ffebee", edgecolor="#d62728", lw=1.2),
    )

    ax1.set_title(r"(A) Expressivity: Positive vs. Signed Real Target Matrices", fontsize=12, fontweight="bold", pad=10)
    ax1.set_ylabel(r"Matrix Correlation $\mathrm{corr}(\mathbf{T}, \mathbf{M})$", fontsize=11, labelpad=6)
    ax1.set_xticks(x_indices)
    ax1.set_xticklabels(arch_names, fontsize=9.5)
    ax1.set_ylim(0.0, 1.15)
    ax1.grid(True, linestyle=":", alpha=0.6, axis="y")
    ax1.legend(loc="upper right", framealpha=0.92, fontsize=10)

    # Subplot 2: Local Oscillator Phase Drift Resilience
    ax2 = fig.add_subplot(2, 2, 2)
    ax2.plot(lo_drift_deg, lo_corr_t3, "o-", color="#1f77b4", lw=2.6, ms=7.5, label="Type 3: Simplified Unistochastic (Immune)")
    ax2.plot(lo_drift_deg, lo_corr_t2, "^-.", color="#2ca02c", lw=2.2, ms=7.0, label="Type 2: Excess Ref Port (Immune)")
    ax2.plot(lo_drift_deg, lo_corr_t0, "s--", color="#ff7f0e", lw=2.3, ms=7.0, label="Type 0: Coherent SVD (Fails with LO drift)")
    ax2.plot(lo_drift_deg, lo_corr_pseudo, "d--", color="#d62728", lw=2.3, ms=7.0, label="Pseudo-Real: Homodyne (Fails with LO drift)")

    ax2.axhline(0.95, color="gray", linestyle=":", lw=1.2)
    ax2.set_title(r"(B) Optical Local Oscillator (LO) Phase Drift Sensitivity", fontsize=12, fontweight="bold", pad=10)
    ax2.set_xlabel(r"LO Path Phase Drift $\Delta \phi_{\mathrm{LO}}$ (degrees)", fontsize=11, labelpad=6)
    ax2.set_ylabel(r"Matrix Correlation $\mathrm{corr}(\mathbf{T}, \mathbf{M})$", fontsize=11, labelpad=6)
    ax2.set_xticks(np.arange(0, 100, 15))
    ax2.set_ylim(0.10, 1.05)
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(loc="lower left", framealpha=0.92, fontsize=9.5)

    # Subplot 3: Phase Noise Degradation
    ax3 = fig.add_subplot(2, 2, 3)
    ax3.plot(noise_deg_sweep, noise_corr_t0, "s--", color="#ff7f0e", lw=2.3, ms=7.0, label="Type 0: Coherent SVD")
    ax3.plot(noise_deg_sweep, noise_corr_t3, "o-", color="#1f77b4", lw=2.5, ms=7.5, label="Type 3: Simplified Unistochastic")
    ax3.plot(noise_deg_sweep, noise_corr_t2, "^-.", color="#2ca02c", lw=2.2, ms=7.0, label="Type 2: Excess Ref Path")
    ax3.plot(noise_deg_sweep, noise_corr_pseudo, "d--", color="#9467bd", lw=2.3, ms=7.0, label="Pseudo-Real: Homodyne")

    ax3.axhline(0.90, color="gray", linestyle=":", lw=1.2, label="0.90 Usable Threshold")
    ax3.set_title(r"(C) Thermal Phase Jitter Noise Degradation ($N=4$)", fontsize=12, fontweight="bold", pad=10)
    ax3.set_xlabel(r"Phase Noise Standard Deviation $\sigma_\theta$ (degrees)", fontsize=11, labelpad=6)
    ax3.set_ylabel(r"Matrix Correlation $\mathrm{corr}(\mathbf{T}, \mathbf{M})$", fontsize=11, labelpad=6)
    ax3.set_xticks(np.arange(0, 11, 2))
    ax3.set_ylim(0.40, 1.02)
    ax3.grid(True, linestyle=":", alpha=0.6)
    ax3.legend(loc="lower left", framealpha=0.92, fontsize=9.5)

    # Subplot 4: Hardware Complexity Comparison (Normalized metrics)
    ax4 = fig.add_subplot(2, 2, 4)
    categories = ["Optical Depth", "Phase Shifters", "Photodetectors", "Laser Lines"]
    # Values for N=4:
    # Depth: T0=9, T1=9, T2=9, T3=5, Pseudo=4
    # Heaters: T0=32, T1=16, T2=16, T3=16, Pseudo=16
    # Detectors: T0=8(I/Q), T1=4, T2=8, T3=8, Pseudo=4(balanced)
    
    depths = [2*N+1, 2*N+1, 2*N+1, N+1, N]
    heaters = [2*N**2, N**2, N**2, N**2, N**2]

    x_c = np.arange(len(arch_names))
    b1 = ax4.bar(x_c - 0.2, depths, 0.38, color="#ff7f0e", alpha=0.85, edgecolor="black", lw=0.8, label=r"Optical Depth ($MZI$ layers)")
    b2 = ax4.bar(x_c + 0.2, heaters, 0.38, color="#1f77b4", alpha=0.85, edgecolor="black", lw=0.8, label=r"Active Heaters ($N^2$ phases)")

    for bar in b1:
        yval = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width()/2.0, yval + 0.5, int(yval), ha='center', va='bottom', fontsize=9.5, fontweight="bold")
    for bar in b2:
        yval = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width()/2.0, yval + 0.5, int(yval), ha='center', va='bottom', fontsize=9.5, fontweight="bold")

    ax4.set_title(r"(D) Hardware Physical Footprint Comparison ($N=4$)", fontsize=12, fontweight="bold", pad=10)
    ax4.set_ylabel("Component Count", fontsize=11, labelpad=6)
    ax4.set_xticks(x_c)
    ax4.set_xticklabels(arch_names, fontsize=9.5)
    ax4.set_ylim(0, 38)
    ax4.grid(True, linestyle=":", alpha=0.6, axis="y")
    ax4.legend(loc="upper right", framealpha=0.92, fontsize=10)

    plt.tight_layout()
    fig_file = out_path / "all_topologies_comparison.png"
    plt.savefig(fig_file, bbox_inches="tight")
    plt.close()
    print(f"\n[+] Unified benchmark complete! Plot saved to: {fig_file.resolve()}")

    return {
        "corr_pos": corr_on_pos,
        "corr_signed": corr_on_signed,
        "lo_drift_deg": lo_drift_deg,
        "lo_corr_t0": lo_corr_t0,
        "lo_corr_pseudo": lo_corr_pseudo,
        "lo_corr_t3": lo_corr_t3,
    }


if __name__ == "__main__":
    run_all_topologies_comparison()
