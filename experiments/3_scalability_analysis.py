#!/usr/bin/env python3
"""
Experiment 3: Unified Scalability Analysis vs. Matrix Dimension N
================================================================
Compares the three primary architectures:
  1. Type 0: Coherent SVD Mesh (Depth 2N+1, 2N^2 phases)
  2. Type 3: Incoherent Differential Mesh (Depth N+1, N^2 phases)
  3. FFTUnitary: Coherent Butterfly Mesh (Depth 2*log2(N), O(N log N) phases)

Panels:
  - (A) Total Optical Insertion Loss (dB) vs. Dimension N (N=2, 4, 8, 16, 32)
  - (B) Matrix Fidelity vs. Dimension N under Phase Noise (sigma_theta = 3 deg, +/- 1 sigma shaded)

Supports:
  - Multi-target statistical benchmarking and multiprocessing across dimensions
  - Persistent caching in experiments/data/exp3_scalability_data.npz
  - Dual layout export: Horizontal (report/Images/) and Vertical (presentation/images/)
  - Unified color scheme (Type 0 Blue, Type 3 Green, FFTUnitary Red)
"""

import sys
import time
import argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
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

COLORS = {
    "Type 0": "#1f77b4",       # Blue
    "Type 3": "#2ca02c",       # Green
    "FFTUnitary": "#d62728",   # Red
}

MARKERS = {
    "Type 0": "o",
    "Type 3": "s",
    "FFTUnitary": "^",
}

LINESTYLES = {
    "Type 0": "-",
    "Type 3": "-",
    "FFTUnitary": "-.",
}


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


def compute_dim_worker(args):
    N, seed_base, num_mc_noise, sigma_noise_deg = args
    sigma_noise_rad = np.deg2rad(sigma_noise_deg)
    rng = np.random.default_rng(seed_base + N * 13)

    n_mats = 2 if N <= 8 else 1
    max_it = 80 if N <= 8 else (35 if N == 16 else 20)
    print(f"  Starting N={N} ({n_mats} matrix, maxiter={max_it})...")

    dim_c0, dim_c3, dim_cff = [], [], []

    for m_idx in range(n_mats):
        T = rng.uniform(-0.5, 0.5, size=(N, N))
        U_svd, s_svd, Vt_svd = np.linalg.svd(T)

        # 1. FFT Pseudo-Real
        mf = PseudoRealMZIMesh(N, topology="stacked-fft", num_stacks=2)
        def obj_ff(p):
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

        # 2. Type 0
        def obj_t0(p):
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

        # 3. Type 3
        def obj_t3(p):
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

        # Monte Carlo noise trials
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

    m0, s0 = float(np.mean(dim_c0)), float(np.std(dim_c0))
    m3, s3 = float(np.mean(dim_c3)), float(np.std(dim_c3))
    mf, sf = float(np.mean(dim_cff)), float(np.std(dim_cff))
    print(f"  Finished N={N}: T0={m0:.3f}±{s0:.3f}, T3={m3:.3f}±{s3:.3f}, FFT={mf:.3f}±{sf:.3f}")
    return N, m0, s0, m3, s3, mf, sf


def run_scalability_analysis(
    seed: int = 42,
    num_mc_noise: int = 15,
    sigma_noise_deg: float = 3.0,
    recompute: bool = False,
):
    print("=" * 80)
    print("EXPERIMENT 3: UNIFIED SCALABILITY ANALYSIS (TYPE 0, TYPE 3, FFTUNITARY)")
    print(f"Phase noise sigma_theta = {sigma_noise_deg} deg | Noise trials: {num_mc_noise}")
    print("=" * 80)

    repo_root = Path(__file__).resolve().parent.parent
    cache_dir = Path(__file__).resolve().parent / "data"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / "exp3_scalability_data.npz"

    dims = np.array([2, 4, 8, 16, 32])
    l_cpl = 1.5   # dB per facet
    l_mzi = 0.26  # dB per MZI stage

    depth_t0 = 2 * dims + 1
    depth_t3 = dims + 1
    depth_fft = 2 * np.log2(dims)

    loss_t0 = 2 * l_cpl + depth_t0 * l_mzi
    loss_t3 = 2 * l_cpl + depth_t3 * l_mzi
    loss_fft = 2 * l_cpl + depth_fft * l_mzi

    if cache_file.exists() and not recompute:
        print(f"[+] Loading cached scalability benchmark from: {cache_file}")
        data = np.load(cache_file)
        m_t0 = data["mean_t0"]
        s_t0 = data["std_t0"]
        m_t3 = data["mean_t3"]
        s_t3 = data["std_t3"]
        m_fft = data["mean_fft"]
        s_fft = data["std_fft"]
    else:
        print(f"[!] Computing scalability benchmark across dimensions in parallel...")
        t_start = time.time()
        worker_args = [(N, seed, num_mc_noise, sigma_noise_deg) for N in dims]

        with ProcessPoolExecutor(max_workers=min(len(dims), 8)) as executor:
            results = list(executor.map(compute_dim_worker, worker_args))

        # Sort by dimension
        results.sort(key=lambda x: x[0])
        m_t0 = np.array([r[1] for r in results])
        s_t0 = np.array([r[2] for r in results])
        m_t3 = np.array([r[3] for r in results])
        s_t3 = np.array([r[4] for r in results])
        m_fft = np.array([r[5] for r in results])
        s_fft = np.array([r[6] for r in results])

        np.savez(
            cache_file,
            dims=dims,
            loss_t0=loss_t0, loss_t3=loss_t3, loss_fft=loss_fft,
            mean_t0=m_t0, std_t0=s_t0,
            mean_t3=m_t3, std_t3=s_t3,
            mean_fft=m_fft, std_fft=s_fft,
        )
        print(f"[+] Saved computed data to: {cache_file} (took {time.time() - t_start:.1f}s)")

    print("\n" + "=" * 80)
    print("SCALABILITY BENCHMARK SUMMARY")
    print(f"{'N':>4} | {'Loss T0 (dB)':<12} | {'Loss T3 (dB)':<12} | {'T0 (mean±std)':<18} | {'T3 (mean±std)':<18} | {'FFT (mean±std)':<18}")
    print("-" * 80)
    for idx, N in enumerate(dims):
        print(f"{N:4d} | {loss_t0[idx]:<12.2f} | {loss_t3[idx]:<12.2f} | {m_t0[idx]:.3f} ± {s_t0[idx]:.3f}     | {m_t3[idx]:.3f} ± {s_t3[idx]:.3f}     | {m_fft[idx]:.3f} ± {s_fft[idx]:.3f}")
    print("=" * 80)

    report_dir = repo_root / "report" / "Images"
    pres_dir = repo_root / "presentation" / "images"
    report_dir.mkdir(parents=True, exist_ok=True)
    pres_dir.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------------------------------
    # 1. HORIZONTAL LAYOUT (1x2) FOR REPORT
    # -------------------------------------------------------------------------
    fig_h, (ax1_h, ax2_h) = plt.subplots(1, 2, figsize=(11.0, 4.8), dpi=300)

    # Panel A: Optical Loss vs N
    ax1_h.plot(dims, loss_t0, MARKERS["Type 0"] + LINESTYLES["Type 0"], color=COLORS["Type 0"],
               lw=2.2, ms=6.5, markeredgewidth=1.0, markeredgecolor="white", label="Type 0")
    ax1_h.plot(dims, loss_t3, MARKERS["Type 3"] + LINESTYLES["Type 3"], color=COLORS["Type 3"],
               lw=2.4, ms=6.5, markeredgewidth=1.0, markeredgecolor="white", label="Type 3")
    ax1_h.plot(dims, loss_fft, MARKERS["FFTUnitary"] + LINESTYLES["FFTUnitary"], color=COLORS["FFTUnitary"],
               lw=2.0, ms=6.5, markeredgewidth=1.0, markeredgecolor="white", label="FFTUnitary")

    ax1_h.set_title(r"$\mathbf{(A)}$ Optical Loss vs. Dimension N", fontsize=11.5, fontweight="bold", pad=10)
    ax1_h.set_xlabel("Dimension N", fontsize=10.5, labelpad=6)
    ax1_h.set_ylabel("Total Optical Loss [dB]", fontsize=11, labelpad=6)
    ax1_h.set_xticks(dims)
    ax1_h.set_ylim(2, 23)
    ax1_h.grid(True, linestyle="--", alpha=0.45)
    ax1_h.legend(loc="upper left", fontsize=9.5, framealpha=0.95, edgecolor="#cccccc")

    # Panel B: Noise Sensitivity vs N
    ax2_h.plot(dims, m_t0, MARKERS["Type 0"] + LINESTYLES["Type 0"], color=COLORS["Type 0"],
               lw=2.2, ms=6.5, markeredgewidth=1.0, markeredgecolor="white", label="Type 0")

    ax2_h.plot(dims, m_t3, MARKERS["Type 3"] + LINESTYLES["Type 3"], color=COLORS["Type 3"],
               lw=2.4, ms=6.5, markeredgewidth=1.0, markeredgecolor="white", label="Type 3")

    ax2_h.plot(dims, m_fft, MARKERS["FFTUnitary"] + LINESTYLES["FFTUnitary"], color=COLORS["FFTUnitary"],
               lw=2.0, ms=6.5, markeredgewidth=1.0, markeredgecolor="white", label="FFTUnitary")

    ax2_h.set_title(r"$\mathbf{(B)}$ Noise Sensitivity vs. Dimension N", fontsize=11.5, fontweight="bold", pad=10)
    ax2_h.set_xlabel("Dimension N" + "\n" + r"(Phase Jitter $\sigma_\theta = 3^\circ$)", fontsize=10.5, labelpad=6)
    ax2_h.set_ylabel(r"Matrix Fidelity $\mathcal{F} = \mathrm{corr}(\mathbf{T}, \mathbf{M})$", fontsize=11, labelpad=6)
    ax2_h.set_xticks(dims)
    ax2_h.set_ylim(0.15, 1.02)
    ax2_h.grid(True, linestyle="--", alpha=0.45)
    ax2_h.legend(loc="lower left", fontsize=9.5, framealpha=0.95, edgecolor="#cccccc")

    plt.tight_layout()
    rep_file = report_dir / "exp3_scalability_analysis.png"
    fig_h.savefig(rep_file, bbox_inches="tight")
    plt.close(fig_h)
    print(f"[+] Saved horizontal report plot: {rep_file}")

    # -------------------------------------------------------------------------
    # 2. VERTICAL LAYOUT (2x1) FOR PRESENTATION
    # -------------------------------------------------------------------------
    fig_v, (ax1_v, ax2_v) = plt.subplots(2, 1, figsize=(5.8, 8.8), dpi=300)

    # Panel A: Optical Loss vs N
    ax1_v.plot(dims, loss_t0, MARKERS["Type 0"] + LINESTYLES["Type 0"], color=COLORS["Type 0"],
               lw=2.2, ms=6.0, markeredgewidth=1.0, markeredgecolor="white", label="Type 0")
    ax1_v.plot(dims, loss_t3, MARKERS["Type 3"] + LINESTYLES["Type 3"], color=COLORS["Type 3"],
               lw=2.4, ms=6.0, markeredgewidth=1.0, markeredgecolor="white", label="Type 3")
    ax1_v.plot(dims, loss_fft, MARKERS["FFTUnitary"] + LINESTYLES["FFTUnitary"], color=COLORS["FFTUnitary"],
               lw=2.0, ms=6.0, markeredgewidth=1.0, markeredgecolor="white", label="FFTUnitary")

    ax1_v.set_title(r"$\mathbf{(A)}$ Optical Loss vs. Dimension N", fontsize=11, fontweight="bold", pad=8)
    ax1_v.set_xlabel("Dimension N", fontsize=10, labelpad=5)
    ax1_v.set_ylabel("Total Optical Loss [dB]", fontsize=10, labelpad=5)
    ax1_v.set_xticks(dims)
    ax1_v.set_ylim(2, 23)
    ax1_v.grid(True, linestyle="--", alpha=0.45)
    ax1_v.legend(loc="upper left", fontsize=8.5, framealpha=0.95, edgecolor="#cccccc")

    # Panel B: Noise Sensitivity vs N
    ax2_v.plot(dims, m_t0, MARKERS["Type 0"] + LINESTYLES["Type 0"], color=COLORS["Type 0"],
               lw=2.2, ms=6.0, markeredgewidth=1.0, markeredgecolor="white", label="Type 0")

    ax2_v.plot(dims, m_t3, MARKERS["Type 3"] + LINESTYLES["Type 3"], color=COLORS["Type 3"],
               lw=2.4, ms=6.0, markeredgewidth=1.0, markeredgecolor="white", label="Type 3")

    ax2_v.plot(dims, m_fft, MARKERS["FFTUnitary"] + LINESTYLES["FFTUnitary"], color=COLORS["FFTUnitary"],
               lw=2.0, ms=6.0, markeredgewidth=1.0, markeredgecolor="white", label="FFTUnitary")

    ax2_v.set_title(r"$\mathbf{(B)}$ Noise Sensitivity vs. Dimension N", fontsize=11, fontweight="bold", pad=8)
    ax2_v.set_xlabel("Dimension N" + "\n" + r"(Phase Jitter $\sigma_\theta = 3^\circ$)", fontsize=9.5, labelpad=5)
    ax2_v.set_ylabel(r"Matrix Fidelity $\mathcal{F} = \mathrm{corr}(\mathbf{T}, \mathbf{M})$", fontsize=10, labelpad=5)
    ax2_v.set_xticks(dims)
    ax2_v.set_ylim(0.15, 1.02)
    ax2_v.grid(True, linestyle="--", alpha=0.45)
    ax2_v.legend(loc="lower left", fontsize=8.5, framealpha=0.95, edgecolor="#cccccc")

    plt.tight_layout()
    pres_file = pres_dir / "exp3_scalability_analysis.png"
    fig_v.savefig(pres_file, bbox_inches="tight")
    plt.close(fig_v)
    print(f"[+] Saved vertical presentation plot: {pres_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Scalability Analysis")
    parser.add_argument("--recompute", action="store_true", help="Recompute data instead of loading cache")
    args = parser.parse_args()
    run_scalability_analysis(recompute=args.recompute)
