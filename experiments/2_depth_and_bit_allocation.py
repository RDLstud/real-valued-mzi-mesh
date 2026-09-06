#!/usr/bin/env python3
"""
Experiment 2: Depth / Position Sensitivity & DAC Quantization Scaling
====================================================================
1. Column-by-column noise injection: Inject noise into column c only,
   evaluating how fidelity loss depends on layer depth for Type 0 vs Type 3.
2. DAC bit-depth resolution scaling: Evaluates mean matrix fidelity
   corr(T, M) across DAC bits (4 to 12 bits) averaged over multiple
   random matrices to ensure smooth, monotonic scaling without single-matrix discretization artifacts.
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


def run_experiment_2(
    N: int = 4,
    seed: int = 42,
    output_dir: str = "report/Images",
    num_trials: int = 30,
    num_matrices_dac: int = 12,
):
    print("=" * 75)
    print("EXPERIMENT 2: DEPTH SENSITIVITY & DAC QUANTIZATION SCALING")
    print(f"Matrix Dimension: {N}x{N} | Seed: {seed}")
    print("=" * 75)

    rng = np.random.default_rng(seed)
    T_target = rng.uniform(-0.5, 0.5, size=(N, N))
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # =========================================================================
    # PART 1: Column-by-Column Noise Injection
    # =========================================================================
    print("\n[1/2] Fitting baseline models and evaluating Column Depth Sensitivity...")
    mesh0 = Type0MZIMesh(N)
    fit_0 = mesh0.fit_target_matrix(T_target, max_iter=250, n_restarts=6, seed=seed)
    thetas_0 = fit_0["thetas"]
    sigma_svd = fit_0["sigma"]

    mesh3 = Type3MZIMesh(N)
    fit_3 = fit_target_matrix(T_target, mesh_type="type3", method="scipy", max_iter=250, n_restarts=6)
    thetas_3 = fit_3["thetas"]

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
    # PART 2: Multi-Matrix Averaged DAC Bit-Depth Resolution Scaling
    # =========================================================================
    print(f"\n[2/2] Evaluating DAC Bit-Depth Scaling averaged across {num_matrices_dac} matrices...")
    bits_sweep = np.array([4, 5, 6, 7, 8, 9, 10, 11, 12])
    
    type0_dac_corrs = {b: [] for b in bits_sweep}
    type3_dac_corrs = {b: [] for b in bits_sweep}

    for m in range(num_matrices_dac):
        t_mat = rng.uniform(-0.5, 0.5, size=(N, N))
        mat_seed = seed + 100 + m

        # Type 3
        m3_inst = Type3MZIMesh(N)
        f3_res = m3_inst.fit_target_matrix(t_mat, max_iter=150, n_restarts=4, seed=mat_seed)
        th3_nom = f3_res["thetas"]

        # Type 0
        m0_inst = Type0MZIMesh(N)
        f0_res = m0_inst.fit_target_matrix(t_mat, max_iter=150, n_restarts=4, seed=mat_seed)
        th0_nom = f0_res["thetas"]
        sig0_nom = f0_res["sigma"]

        for b in bits_sweep:
            # Type 3
            q3 = apply_dac_quantization(th3_nom, bits=int(b))
            type3_dac_corrs[b].append(figure_of_merit_corr(t_mat, m3_inst.forward(q3)))

            # Type 0
            q0 = apply_dac_quantization(th0_nom, bits=int(b))
            type0_dac_corrs[b].append(figure_of_merit_corr(t_mat, np.real(m0_inst.forward(q0, sigma=sig0_nom))))

    type3_mean_corr = np.array([np.mean(type3_dac_corrs[b]) for b in bits_sweep])
    type0_mean_corr = np.array([np.mean(type0_dac_corrs[b]) for b in bits_sweep])

    # =========================================================================
    # PLOTTING: Clean 2-Panel Figure
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.2), dpi=300)

    # Subplot 1: Column Depth Noise Sensitivity
    ax1.bar(
        np.arange(depth_0) - 0.18,
        loss_per_col_0,
        width=0.36,
        color="#ff7f0e",
        label=f"Type 0: Coherent SVD (Depth {depth_0})",
        alpha=0.88,
        edgecolor="black",
        linewidth=0.8,
    )
    ax1.bar(
        np.arange(depth_3) + 0.18,
        loss_per_col_3,
        width=0.36,
        color="#1f77b4",
        label=f"Type 3: Simplified (Depth {depth_3})",
        alpha=0.88,
        edgecolor="black",
        linewidth=0.8,
    )
    ax1.set_title(r"(A) Localized Column Noise Sensitivity ($\sigma_\theta = 4.6^\circ$)", fontsize=12, fontweight="bold", pad=10)
    ax1.set_xlabel(r"Mesh Column Index $c$", fontsize=11, labelpad=6)
    ax1.set_ylabel(r"Fidelity Loss $\Delta \mathrm{corr} = 1 - \mathrm{corr}$", fontsize=11, labelpad=6)
    ax1.set_xticks(range(depth_0))
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(loc="upper right", framealpha=0.92, fontsize=10)

    # Subplot 2: DAC Bit Depth Scaling (Type 0 vs Type 3)
    ax2.plot(
        bits_sweep,
        type0_mean_corr,
        "s--",
        color="#ff7f0e",
        lw=2.3,
        ms=7.5,
        label="Type 0: Coherent SVD",
    )
    ax2.plot(
        bits_sweep,
        type3_mean_corr,
        "o-",
        color="#1f77b4",
        lw=2.5,
        ms=7.5,
        label="Type 3: Simplified Unistochastic",
    )
    ax2.axhline(0.99, color="gray", linestyle=":", lw=1.3, label="0.99 High-Fidelity Threshold")
    ax2.set_title(r"(B) DAC Quantization Resolution Scaling ($N=4$)", fontsize=12, fontweight="bold", pad=10)
    ax2.set_xlabel("DAC Quantization Resolution (Bits)", fontsize=11, labelpad=6)
    ax2.set_ylabel(r"Mean Matrix Fidelity $\mathrm{corr}(\mathbf{T}, \mathbf{M})$", fontsize=11, labelpad=6)
    ax2.set_xticks(bits_sweep)
    ax2.set_ylim(0.70, 1.005)
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(loc="lower right", framealpha=0.92, fontsize=10)

    plt.tight_layout()
    fig_file = out_path / "exp2_depth_and_bits.png"
    plt.savefig(fig_file, bbox_inches="tight")
    plt.close()
    print(f"\n[+] Experiment 2 complete! Clean 2-panel plot saved to: {fig_file.resolve()}")

    return {
        "loss_col_0": loss_per_col_0,
        "loss_col_3": loss_per_col_3,
        "bits_sweep": bits_sweep,
        "type0_mean_corr": type0_mean_corr,
        "type3_mean_corr": type3_mean_corr,
    }


if __name__ == "__main__":
    run_experiment_2()
