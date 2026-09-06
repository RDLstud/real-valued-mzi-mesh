#!/usr/bin/env python3
"""
Experiment 2: Depth / Position Sensitivity & Non-Uniform DAC Bit Allocation
===========================================================================
1. Column-by-column noise injection: Inject noise into column c only,
   evaluating how fidelity loss depends on layer depth for Type 0 vs Type 3.
2. Numerical sensitivity map: Compute |d(corr)/d(theta_k)| for all phase shifters.
3. Non-uniform DAC bit allocation: Water-filling rate-distortion bit allocation
   allocating more bits to highly sensitive phase shifters under the exact same
   total bit budget.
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
    apply_phase_noise,
    apply_dac_quantization,
)


def get_type3_column_indices(N: int):
    """Maps parameter indices to column index for Type 3 mesh."""
    depth = N + 1
    col_indices = {c: [] for c in range(depth)}
    idx = 0
    for col in range(depth):
        start_row = col % 2
        is_outer = (col == 0 or col == depth - 1)
        for r in range(start_row, (N + 1) - 1, 2):
            if is_outer:
                col_indices[col].append(idx)
                idx += 1
            else:
                col_indices[col].append(idx)
                col_indices[col].append(idx + 1)
                idx += 2
    return col_indices


def get_type0_column_indices(N: int):
    """
    Maps parameter indices to column index for Type 0 mesh.
    Depth = 2N + 1:
      Columns 0 .. N-1: Unitary V
      Column N: Sigma (attenuator array, 0 phase shifters)
      Columns N+1 .. 2N: Unitary U
    """
    total_depth = 2 * N + 1
    col_indices = {c: [] for c in range(total_depth)}
    K = (N * (N - 1)) // 2
    phases_per_u = N ** 2  # K thetas + K phis + N deltas

    # Map for V (columns 0 .. N-1)
    mzi_idx = 0
    for col in range(N):
        start_row = col % 2
        for r in range(start_row, N - 1, 2):
            th_idx = phases_per_u + mzi_idx
            ph_idx = phases_per_u + K + mzi_idx
            col_indices[col].extend([th_idx, ph_idx])
            mzi_idx += 1
    for d in range(N):
        col_indices[N - 1].append(phases_per_u + 2 * K + d)

    # Map for U (columns N+1 .. 2N)
    mzi_idx = 0
    for col in range(N):
        col_idx = N + 1 + col
        start_row = col % 2
        for r in range(start_row, N - 1, 2):
            th_idx = mzi_idx
            ph_idx = K + mzi_idx
            col_indices[col_idx].extend([th_idx, ph_idx])
            mzi_idx += 1
    for d in range(N):
        col_indices[2 * N].append(2 * K + d)

    return col_indices


def compute_phase_sensitivities(mesh, thetas, target, is_type0=False, sigma_svd=None, delta=1e-4):
    """Computes |d(corr)/d(theta_k)| for each phase shifter using central differences."""
    num_p = len(thetas)
    sens = np.zeros(num_p)
    
    def eval_corr(p):
        if is_type0:
            M = mesh.forward(p, sigma=sigma_svd)
            return figure_of_merit_corr(target, np.real(M))
        else:
            M = mesh.forward(p)
            return figure_of_merit_corr(target, M)

    for k in range(num_p):
        p_plus = thetas.copy()
        p_minus = thetas.copy()
        p_plus[k] += delta
        p_minus[k] -= delta
        c_plus = eval_corr(p_plus)
        c_minus = eval_corr(p_minus)
        sens[k] = abs(c_plus - c_minus) / (2.0 * delta)
        
    return sens


def water_filling_bit_allocation(sens: np.ndarray, b_avg: int) -> np.ndarray:
    """
    Allocates discrete bits b_k to minimize sum_k sens_k * 2^(-2 b_k)
    subject to sum_k b_k == len(sens) * b_avg.
    Enforces b_min = max(b_avg - 1, 4) to protect against severe non-linear distortion.
    """
    K = len(sens)
    total_budget = K * b_avg
    b_min = max(b_avg - 1, 4)
    b_max = b_avg + 3
    # Weights for variance reduction: w_k = sens_k
    w = np.maximum(sens, 1e-9)
    geom_mean = np.exp(np.mean(np.log(w)))
    b_cont = b_avg + 0.5 * np.log2(w / geom_mean)
    b_int = np.clip(np.round(b_cont), b_min, b_max).astype(int)
    
    # Adjust difference to match exact total budget
    diff = int(total_budget - np.sum(b_int))
    sorted_order = np.argsort(w)[::-1]
    if diff > 0:
        for i in range(diff):
            b_int[sorted_order[i % K]] += 1
    elif diff < 0:
        rev_order = sorted_order[::-1]
        for i in range(abs(diff)):
            if b_int[rev_order[i % K]] > b_min:
                b_int[rev_order[i % K]] -= 1
    return b_int


def run_experiment_2(
    N: int = 4,
    seed: int = 42,
    output_dir: str = "report/Images",
    num_trials: int = 25,
):
    print("=" * 75)
    print("EXPERIMENT 2: DEPTH SENSITIVITY & NON-UNIFORM DAC BIT ALLOCATION")
    print(f"Matrix Dimension: {N}x{N} | Seed: {seed} | Monte Carlo trials: {num_trials}")
    print("=" * 75)

    rng = np.random.default_rng(seed)
    T_target = rng.uniform(-0.5, 0.5, size=(N, N))
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # 1. Setup ideal models
    print("\n[1/3] Fitting baseline target matrix on Type 0 and Type 3...")
    mesh0 = Type0MZIMesh(N)
    fit_0 = mesh0.fit_target_matrix(T_target, max_iter=250, n_restarts=6, seed=seed)
    thetas_0 = fit_0["thetas"]
    sigma_svd = fit_0["sigma"]

    mesh3 = Type3MZIMesh(N)
    fit_3 = fit_target_matrix(T_target, mesh_type="type3", method="scipy", max_iter=250, n_restarts=6)
    thetas_3 = fit_3["thetas"]

    # =========================================================================
    # PART 1: Column-by-Column Noise Injection
    # =========================================================================
    print("\n[2/3] Performing Column-by-Column Noise Injection...")
    col_map_0 = get_type0_column_indices(N)
    col_map_3 = get_type3_column_indices(N)

    sigma_inj = 0.08  # ~4.6 degrees phase noise
    depth_0 = 2 * N + 1
    depth_3 = N + 1

    loss_per_col_0 = []
    loss_per_col_3 = []

    for c in range(depth_0):
        param_ids = col_map_0[c]
        if not param_ids:
            loss_per_col_0.append(0.0)
            continue
        c_trials = []
        for _ in range(num_trials):
            th_perturbed = thetas_0.copy()
            noise = rng.normal(0.0, sigma_inj, size=len(param_ids))
            th_perturbed[param_ids] = np.mod(th_perturbed[param_ids] + noise, 2.0 * np.pi)
            M0 = mesh0.forward(th_perturbed, sigma=sigma_svd)
            c_trials.append(figure_of_merit_corr(T_target, np.real(M0)))
        loss_per_col_0.append(1.0 - np.mean(c_trials))

    for c in range(depth_3):
        param_ids = col_map_3[c]
        c_trials = []
        for _ in range(num_trials):
            th_perturbed = thetas_3.copy()
            noise = rng.normal(0.0, sigma_inj, size=len(param_ids))
            th_perturbed[param_ids] = np.mod(th_perturbed[param_ids] + noise, 2.0 * np.pi)
            M3 = mesh3.forward(th_perturbed)
            c_trials.append(figure_of_merit_corr(T_target, M3))
        loss_per_col_3.append(1.0 - np.mean(c_trials))

    # =========================================================================
    # PART 2: Phase Shifter Sensitivity Map
    # =========================================================================
    print("\n[3/3] Computing Phase Shifter Sensitivity Maps & Water-Filling Bit Allocation...")
    sens_3 = compute_phase_sensitivities(mesh3, thetas_3, T_target, is_type0=False)
    num_p3 = len(thetas_3)

    # Non-Uniform (Water-Filling) vs. Uniform DAC Bit Allocation
    b_avg_sweep = np.array([5, 6, 7, 8, 9, 10, 11, 12])
    corr_uniform = []
    corr_nonuniform = []

    for B in b_avg_sweep:
        # Uniform allocation
        q_uni = apply_dac_quantization(thetas_3, bits=int(B))
        corr_uniform.append(figure_of_merit_corr(T_target, mesh3.forward(q_uni)))

        # Water-filling non-uniform allocation
        bits_wf = water_filling_bit_allocation(sens_3, b_avg=int(B))
        q_nonuni = thetas_3.copy()
        for idx_p in range(num_p3):
            q_nonuni[idx_p] = apply_dac_quantization(np.array([thetas_3[idx_p]]), bits=int(bits_wf[idx_p]))[0]
        corr_nonuniform.append(figure_of_merit_corr(T_target, mesh3.forward(q_nonuni)))

    # =========================================================================
    # PLOTTING: 4-Panel Figure
    # =========================================================================
    fig = plt.figure(figsize=(16, 12), dpi=300)

    # Subplot 1: Column Depth Noise Sensitivity
    ax1 = fig.add_subplot(2, 2, 1)
    ax1.bar(np.arange(depth_0) - 0.18, loss_per_col_0, width=0.36, color="#ff7f0e", label="Type 0: Coherent SVD (Depth 9)", alpha=0.85)
    ax1.bar(np.arange(depth_3) + 0.18, loss_per_col_3, width=0.36, color="#1f77b4", label="Type 3: Simplified (Depth 5)", alpha=0.85)
    ax1.set_title(r"(A) Localized Column Noise Sensitivity ($\sigma_\theta = 4.6^\circ$)", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Mesh Column Index $c$", fontsize=11)
    ax1.set_ylabel(r"Fidelity Loss $\Delta \mathrm{corr} = 1 - \mathrm{corr}$", fontsize=11)
    ax1.set_xticks(range(depth_0))
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(loc="upper right", framealpha=0.9, fontsize=9.5)

    # Subplot 2: Type 3 Phase Shifter Sensitivity Bar Chart
    ax2 = fig.add_subplot(2, 2, 2)
    colors = plt.cm.plasma(sens_3 / (np.max(sens_3) + 1e-12))
    bars = ax2.bar(range(num_p3), sens_3, color=colors, edgecolor="black", alpha=0.9)
    ax2.set_title(r"(B) Type 3 Parameter Sensitivity $|\partial \mathrm{corr} / \partial \theta_k|$", fontsize=12, fontweight="bold")
    ax2.set_xlabel(r"Phase Shifter Index $k \in \{0, \dots, 15\}$", fontsize=11)
    ax2.set_ylabel("Numerical Sensitivity (Gradient Magnitude)", fontsize=11)
    ax2.set_xticks(range(num_p3))
    ax2.grid(True, linestyle=":", alpha=0.6)

    # Subplot 3: Non-Uniform vs. Uniform DAC Bit Allocation
    ax3 = fig.add_subplot(2, 2, 3)
    ax3.plot(b_avg_sweep, corr_uniform, "s--", color="#d62728", lw=2.2, ms=7, label="Uniform Bit Allocation")
    ax3.plot(b_avg_sweep, corr_nonuniform, "o-", color="#2ca02c", lw=2.4, ms=7, label="Sensitivity-Aware Water-Filling Allocation")
    ax3.axhline(0.99, color="gray", linestyle=":", lw=1.2, label="0.99 high-fidelity threshold")
    ax3.set_title(r"(C) Water-Filling vs. Uniform DAC Bit Allocation (Exact Same Bit Budget)", fontsize=12, fontweight="bold")
    ax3.set_xlabel("Average Bit Depth Budget per Shifter $B_{avg}$", fontsize=11)
    ax3.set_ylabel(r"Matrix Fidelity $\mathrm{corr}(T, M)$", fontsize=11)
    ax3.set_xticks(b_avg_sweep)
    ax3.set_ylim(0.85, 1.005)
    ax3.grid(True, alpha=0.4)
    ax3.legend(loc="lower right", framealpha=0.9, fontsize=9.5)

    # Subplot 4: Relative Fidelity Gain from Non-Uniform Allocation
    ax4 = fig.add_subplot(2, 2, 4)
    gain = np.array(corr_nonuniform) - np.array(corr_uniform)
    ax4.plot(b_avg_sweep, gain * 100, "^-", color="#9467bd", lw=2.4, ms=8)
    ax4.axhline(0.0, color="black", linestyle="--", lw=1)
    ax4.set_title(r"(D) Water-Filling Fidelity Advantage ($\Delta \mathrm{corr} \cdot 100\%$)", fontsize=12, fontweight="bold")
    ax4.set_xlabel("Average Bit Depth Budget $B_{avg}$", fontsize=11)
    ax4.set_ylabel("Fidelity Gain (%)", fontsize=11)
    ax4.set_xticks(b_avg_sweep)
    ax4.grid(True, alpha=0.4)

    plt.tight_layout()
    fig_file = out_path / "exp2_depth_and_bits.png"
    plt.savefig(fig_file, bbox_inches="tight")
    plt.close()
    print(f"\n[+] Experiment 2 complete! Plot saved to: {fig_file.resolve()}")

    return {
        "loss_col_0": loss_per_col_0,
        "loss_col_3": loss_per_col_3,
        "sens_3": sens_3,
        "corr_uniform": corr_uniform,
        "corr_nonuniform": corr_nonuniform,
    }


if __name__ == "__main__":
    run_experiment_2()
