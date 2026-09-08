#!/usr/bin/env python3
"""
Experiment 3: Unified Scalability Analysis vs. Matrix Dimension N
================================================================
Compares the three primary architectures:
1. Type 0: Coherent SVD Mesh (Depth 2N+1, 2N^2 phases)
2. Type 3: Incoherent Differential Mesh (Depth N+1, N^2 phases)
3. FFT Pseudo-Real: Coherent Butterfly Mesh (Depth 2*log2(N), O(N log N) phases)

Panels:
- (A) Total Optical Insertion Loss (dB) vs. Dimension N (N=2, 4, 8, 16, 32)
- (B) Matrix Correlation vs. Dimension N under Phase Noise (N=2, 4, 8, 16, 32)
- (C) Optimizer Function Calls vs. Dimension N (N=2, 4, 8, 16, 32)
"""

import sys
import time
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize

# Add src to python path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from photonic_mzi.mzi_unit import single_mzi_matrix, dual_mzi_matrix
from photonic_mzi import (
    PseudoRealMZIMesh,
    figure_of_merit_corr,
    apply_phase_noise,
)


def fast_forward_type3(thetas: np.ndarray, N: int) -> np.ndarray:
    """Fast in-place propagation for Type 3 differential mesh."""
    dim = N + 1
    depth = N + 1
    M = np.eye(dim, dtype=complex)
    idx = 0
    for col in range(depth):
        start_row = col % 2
        is_outer = col == 0 or col == depth - 1
        for r in range(start_row, dim - 1, 2):
            if is_outer:
                th = thetas[idx]
                idx += 1
                U2 = single_mzi_matrix(th, N=2)
            else:
                th = thetas[idx]
                ph = thetas[idx + 1]
                idx += 2
                U2 = dual_mzi_matrix(th, ph, N=2)
            M[r : r + 2, :] = U2 @ M[r : r + 2, :]
    I = np.abs(M) ** 2
    I_ref = I[0, :N]
    I_out = I[1 : N + 1, :N]
    return I_out - I_ref[np.newaxis, :]


def fast_unitary_type0(thetas: np.ndarray, N: int) -> np.ndarray:
    """Fast in-place Clements unitary generation."""
    K = N * (N - 1) // 2
    th_arr = thetas[:K]
    ph_arr = thetas[K : 2 * K]
    d_arr = thetas[2 * K : 2 * K + N] if len(thetas) >= 2 * K + N else np.zeros(N)
    U = np.eye(N, dtype=complex)
    idx = 0
    for col in range(N):
        start_row = col % 2
        for r in range(start_row, N - 1, 2):
            th = th_arr[idx]
            ph = ph_arr[idx]
            idx += 1
            U2 = dual_mzi_matrix(th, ph, N=2)
            U[r : r + 2, :] = U2 @ U[r : r + 2, :]
    if len(d_arr) > 0:
        U = np.diag(np.exp(1j * d_arr)) @ U
    return U


def fast_forward_type0(thetas: np.ndarray, sigma: np.ndarray, N: int) -> np.ndarray:
    """Fast coherent SVD transmission matrix M = U @ diag(sigma) @ V^H."""
    half = N**2
    U = fast_unitary_type0(thetas[:half], N)
    V = fast_unitary_type0(thetas[half:], N)
    return U @ np.diag(sigma) @ V.conj().T


def run_scalability_analysis(
    output_dir: str = "report/Images",
    seed: int = 42,
    num_mc_noise: int = 15,
):
    print("=" * 75)
    print(
        "EXPERIMENT 3: UNIFIED SCALABILITY ANALYSIS (TYPE 0, TYPE 3, FFT PSEUDO-REAL)"
    )
    print("=" * 75)

    rng = np.random.default_rng(seed)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------------------------------
    # PART A: Optical Insertion Loss Scaling (N = 2 to 32)
    # -------------------------------------------------------------------------
    dims = np.array([2, 4, 8, 16, 32])
    l_cpl = 1.5  # dB per facet
    l_mzi = 0.26  # dB per MZI stage

    # Depths
    depth_t0 = 2 * dims + 1
    depth_t3 = dims + 1
    depth_fft = 2 * np.log2(dims)

    loss_t0 = 2 * l_cpl + depth_t0 * l_mzi
    loss_t3 = 2 * l_cpl + depth_t3 * l_mzi
    loss_fft = 2 * l_cpl + depth_fft * l_mzi

    # -------------------------------------------------------------------------
    # PART B & C: Phase Noise & Optimization Scaling (N = 2, 4, 8, 16, 32)
    # -------------------------------------------------------------------------
    sigma_noise_deg = 3.0
    sigma_noise_rad = np.deg2rad(sigma_noise_deg)

    corr_noise_t0 = []
    corr_noise_t3 = []
    corr_noise_fft = []

    opt_evals_t0 = []
    opt_evals_t3 = []
    opt_evals_fft = []

    for N in dims:
        n_mats = 2 if N <= 8 else 1
        max_it = 80 if N <= 8 else (35 if N == 16 else 20)
        print(f"\n--- Dimension {N}x{N} ({n_mats} matrix, maxiter={max_it}) ---")

        dim_c0, dim_c3, dim_cff = [], [], []
        dim_fev0, dim_fev3, dim_fevff = [], [], []

        for m_idx in range(n_mats):
            T = rng.uniform(-0.5, 0.5, size=(N, N))
            U_svd, s_svd, Vt_svd = np.linalg.svd(T)

            # FFT Pseudo-Real
            mf = PseudoRealMZIMesh(N, topology="stacked-fft", num_stacks=2)
            fevff_count = [0]

            def obj_ff(p):
                fevff_count[0] += 1
                M = mf.forward(p)
                return 1.0 - figure_of_merit_corr(T, M)

            best_cff, thff_best = -1.0, None
            n_restarts = 3 if N == 2 else 1
            for _ in range(n_restarts):
                p0_ff = rng.uniform(0.0, 2.0 * np.pi, size=mf.num_params)
                resff = minimize(
                    obj_ff,
                    p0_ff,
                    bounds=[(0.0, 2.0 * np.pi)] * mf.num_params,
                    method="L-BFGS-B",
                    options={"maxiter": max_it},
                )
                c_val = figure_of_merit_corr(T, mf.forward(resff.x))
                if c_val > best_cff:
                    best_cff = c_val
                    thff_best = resff.x
            dim_fevff.append(fevff_count[0])

            # Type 0
            fev0_count = [0]

            def obj_t0(p):
                fev0_count[0] += 1
                M = fast_forward_type0(p, s_svd, N)
                return 1.0 - figure_of_merit_corr(T, np.real(M))

            p0_0 = rng.uniform(0.0, 2.0 * np.pi, size=2 * (N**2))
            res0 = minimize(
                obj_t0,
                p0_0,
                bounds=[(0.0, 2.0 * np.pi)] * (2 * N**2),
                method="L-BFGS-B",
                options={"maxiter": max_it},
            )
            th0_best = res0.x
            dim_fev0.append(fev0_count[0])

            # Type 3
            fev3_count = [0]

            def obj_t3(p):
                fev3_count[0] += 1
                M = fast_forward_type3(p, N)
                c = figure_of_merit_corr(T, M)
                norm_m = np.linalg.norm(M)
                pen = 25.0 * max(0.0, 0.15 - norm_m) ** 2
                return (1.0 - c) + pen

            p0_3 = rng.uniform(0.0, 2.0 * np.pi, size=N**2)
            res3 = minimize(
                obj_t3,
                p0_3,
                bounds=[(0.0, 2.0 * np.pi)] * (N**2),
                method="L-BFGS-B",
                options={"maxiter": max_it},
            )
            th3_best = res3.x
            dim_fev3.append(fev3_count[0])

            # Noise trials on fitted parameters
            for _ in range(num_mc_noise):
                nth0 = apply_phase_noise(th0_best, sigma_noise_rad, rng=rng)
                M0_n = np.real(fast_forward_type0(nth0, s_svd, N))
                dim_c0.append(figure_of_merit_corr(T, M0_n))

                nth3 = apply_phase_noise(th3_best, sigma_noise_rad, rng=rng)
                M3_n = fast_forward_type3(nth3, N)
                dim_c3.append(figure_of_merit_corr(T, M3_n))

                nthff = apply_phase_noise(thff_best, sigma_noise_rad, rng=rng)
                Mff_n = mf.forward(nthff)
                dim_cff.append(figure_of_merit_corr(T, Mff_n))

        corr_noise_t0.append(float(np.mean(dim_c0)))
        corr_noise_t3.append(float(np.mean(dim_c3)))
        corr_noise_fft.append(float(np.mean(dim_cff)))

        opt_evals_t0.append(float(np.mean(dim_fev0)))
        opt_evals_t3.append(float(np.mean(dim_fev3)))
        opt_evals_fft.append(float(np.mean(dim_fevff)))

        print(
            f"  N={N} | Mean Corr: T0={corr_noise_t0[-1]:.4f}, T3={corr_noise_t3[-1]:.4f}, FFT={corr_noise_fft[-1]:.4f}"
        )
        print(
            f"  N={N} | Mean Evals: T0={opt_evals_t0[-1]:.0f}, T3={opt_evals_t3[-1]:.0f}, FFT={opt_evals_fft[-1]:.0f}"
        )

    # =========================================================================
    # PLOTTING: Minimal 3-Panel Publication Figure
    # =========================================================================
    print("\nGenerating Minimal 3-Panel Scalability Figure...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.8), dpi=300)

    # -------------------------------------------------------------------------
    # Panel (A): Optical Loss vs. N
    # -------------------------------------------------------------------------
    ax1.plot(dims, loss_t0, "s--", color="#ff7f0e", lw=2.4, ms=7.5, label="Type 0")
    ax1.plot(dims, loss_t3, "o-", color="#1f77b4", lw=2.4, ms=7.5, label="Type 3")
    ax1.plot(
        dims, loss_fft, "^-.", color="#9467bd", lw=2.4, ms=7.5, label="FFT Pseudo-Real"
    )

    ax1.set_title(
        r"(A) Optical Loss vs. Dimension N", fontsize=12, fontweight="bold", pad=10
    )
    ax1.set_xlabel("Dimension N", fontsize=11, labelpad=6)
    ax1.set_ylabel("Total Optical Loss (dB)", fontsize=11, labelpad=6)
    ax1.set_xticks(dims)
    ax1.set_ylim(2, 23)
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(loc="upper left", framealpha=0.92, fontsize=10)

    # -------------------------------------------------------------------------
    # Panel (B): Noise Sensitivity vs. Dimension N
    # -------------------------------------------------------------------------
    ax2.plot(
        dims, corr_noise_t0, "s--", color="#ff7f0e", lw=2.3, ms=7.5, label="Type 0"
    )
    ax2.plot(dims, corr_noise_t3, "o-", color="#1f77b4", lw=2.5, ms=7.5, label="Type 3")
    ax2.plot(
        dims,
        corr_noise_fft,
        "^-.",
        color="#9467bd",
        lw=2.4,
        ms=7.5,
        label="FFT Pseudo-Real",
    )

    ax2.set_title(
        r"(B) Noise Sensitivity vs. Dimension N", fontsize=12, fontweight="bold", pad=10
    )
    ax2.set_xlabel("Dimension N", fontsize=11, labelpad=6)
    ax2.set_ylabel(
        r"Matrix Correlation $\mathrm{corr}(\mathbf{T}, \mathbf{M})$",
        fontsize=11,
        labelpad=6,
    )
    ax2.set_xticks(dims)
    ax2.set_ylim(0.25, 1.02)
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(loc="lower left", framealpha=0.92, fontsize=10)

    plt.tight_layout()
    fig_file = out_path / "exp3_scalability_analysis.png"
    plt.savefig(fig_file, bbox_inches="tight")
    plt.close()
    print(f"\n[+] Experiment 3 complete! Plot saved to: {fig_file.resolve()}")

    return {
        "dims": dims,
        "loss_t0": loss_t0,
        "loss_t3": loss_t3,
        "loss_fft": loss_fft,
        "corr_noise_t0": corr_noise_t0,
        "corr_noise_t3": corr_noise_t3,
        "corr_noise_fft": corr_noise_fft,
    }


if __name__ == "__main__":
    run_scalability_analysis()
