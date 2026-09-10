#!/usr/bin/env python3
"""
Experiment 2: DAC Quantization Resolution Study
===============================================
Evaluates matrix fidelity under phase shifter DAC quantization
for the three primary architectures:
  1. Type 0: Coherent SVD Mesh (32 phase shifters, N=4)
  2. Type 3: Incoherent Differential Mesh (16 phase shifters, N=4)
  3. FFTUnitary: Coherent Butterfly Mesh (20 phase shifters, N=4, L=2)

Sweeps DAC bit resolution from 4 to 12 bits across multiple random target matrices.
Computes means and standard deviations (+/- 1 sigma shaded).
Exports high-resolution figures to both presentation/images/ and report/Images/.
"""

import sys
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import matplotlib.pyplot as plt

# Add src to python path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from photonic_mzi import (
    Type0MZIMesh,
    Type3MZIMesh,
    PseudoRealMZIMesh,
    figure_of_merit_corr,
    apply_dac_quantization,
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


def compute_target_dac(args):
    m_idx, N, bits_sweep, seed_base = args
    mat_seed = seed_base + 100 * m_idx
    rng = np.random.default_rng(mat_seed)
    T = rng.uniform(-0.5, 0.5, size=(N, N))

    mesh0 = Type0MZIMesh(N)
    mesh3 = Type3MZIMesh(N)
    mesh_fft = PseudoRealMZIMesh(N, topology="stacked-fft", num_stacks=2)

    f0 = mesh0.fit_target_matrix(T, max_iter=200, n_restarts=4, seed=mat_seed)
    f3 = mesh3.fit_target_matrix(T, max_iter=200, n_restarts=4, seed=mat_seed)
    ff = mesh_fft.fit_target_matrix(T, max_iter=200, n_restarts=4, seed=mat_seed)

    th0, s0 = f0["thetas"], f0["sigma"]
    th3 = f3["thetas"]
    th_fft = ff["thetas"]

    c0_list = []
    c3_list = []
    cf_list = []

    for b in bits_sweep:
        q0 = apply_dac_quantization(th0, bits=int(b))
        M0 = np.real(mesh0.forward(q0, sigma=s0))
        c0_list.append(figure_of_merit_corr(T, M0))

        q3 = apply_dac_quantization(th3, bits=int(b))
        M3 = mesh3.forward(q3)
        c3_list.append(figure_of_merit_corr(T, M3))

        qf = apply_dac_quantization(th_fft, bits=int(b))
        Mf = mesh_fft.forward(qf)
        cf_list.append(figure_of_merit_corr(T, Mf))

    return m_idx, c0_list, c3_list, cf_list


def run_dac_study(
    N: int = 4,
    bits_sweep = (4, 5, 6, 7, 8, 9, 10, 11, 12),
    num_matrices: int = 8,
    seed: int = 42,
    recompute: bool = False,
):
    repo_root = Path(__file__).resolve().parent.parent
    cache_dir = Path(__file__).resolve().parent / "data"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / "exp2_dac_data.npz"

    bits_arr = np.array(bits_sweep, dtype=int)

    if cache_file.exists() and not recompute:
        print(f"[+] Loading cached DAC data from: {cache_file}")
        data = np.load(cache_file)
        mean_c0 = data["mean_c0"]
        std_c0 = data["std_c0"]
        mean_c3 = data["mean_c3"]
        std_c3 = data["std_c3"]
        mean_cff = data["mean_cff"]
        std_cff = data["std_cff"]
    else:
        print(f"[!] Computing DAC quantization benchmark across {num_matrices} random targets in parallel...")
        t_start = time.time()
        worker_args = [(m_idx, N, bits_sweep, seed) for m_idx in range(num_matrices)]

        with ProcessPoolExecutor(max_workers=min(num_matrices, 8)) as executor:
            results = list(executor.map(compute_target_dac, worker_args))

        corrs_t0 = np.zeros((num_matrices, len(bits_sweep)))
        corrs_t3 = np.zeros((num_matrices, len(bits_sweep)))
        corrs_fft = np.zeros((num_matrices, len(bits_sweep)))

        for m_idx, c0_list, c3_list, cf_list in results:
            corrs_t0[m_idx] = c0_list
            corrs_t3[m_idx] = c3_list
            corrs_fft[m_idx] = cf_list

        mean_c0 = np.mean(corrs_t0, axis=0)
        std_c0 = np.std(corrs_t0, axis=0)
        mean_c3 = np.mean(corrs_t3, axis=0)
        std_c3 = np.std(corrs_t3, axis=0)
        mean_cff = np.mean(corrs_fft, axis=0)
        std_cff = np.std(corrs_fft, axis=0)

        np.savez(
            cache_file,
            bits=bits_arr,
            mean_c0=mean_c0, std_c0=std_c0,
            mean_c3=mean_c3, std_c3=std_c3,
            mean_cff=mean_cff, std_cff=std_cff,
        )
        print(f"[+] Saved computed data to: {cache_file} (took {time.time() - t_start:.1f}s)")

    print("\n" + "=" * 76)
    print("DAC QUANTIZATION BENCHMARK SUMMARY (N=4)")
    print(f"{'Bits':>4} | {'Type 0 (mean±std)':<21} | {'Type 3 (mean±std)':<21} | {'FFTUnitary (mean±std)':<21}")
    print("-" * 76)
    for idx, b in enumerate(bits_sweep):
        print(f"{b:4d} | {mean_c0[idx]:.3f} ± {std_c0[idx]:.3f}         | {mean_c3[idx]:.3f} ± {std_c3[idx]:.3f}         | {mean_cff[idx]:.3f} ± {std_cff[idx]:.3f}")
    print("=" * 76)

    # -------------------------------------------------------------------------
    # PLOTTING
    # -------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(6.5, 4.8), dpi=300)

    # Type 0
    ax.plot(bits_arr, mean_c0, MARKERS["Type 0"] + LINESTYLES["Type 0"], color=COLORS["Type 0"],
            lw=2.2, ms=6.5, markeredgewidth=1.0, markeredgecolor="white", label="Type 0")
    ax.fill_between(bits_arr, np.clip(mean_c0 - std_c0, 0, 1), np.clip(mean_c0 + std_c0, 0, 1),
                    color=COLORS["Type 0"], alpha=0.15)

    # Type 3
    ax.plot(bits_arr, mean_c3, MARKERS["Type 3"] + LINESTYLES["Type 3"], color=COLORS["Type 3"],
            lw=2.4, ms=6.5, markeredgewidth=1.0, markeredgecolor="white", label="Type 3")
    ax.fill_between(bits_arr, np.clip(mean_c3 - std_c3, 0, 1), np.clip(mean_c3 + std_c3, 0, 1),
                    color=COLORS["Type 3"], alpha=0.15)

    # FFTUnitary
    ax.plot(bits_arr, mean_cff, MARKERS["FFTUnitary"] + LINESTYLES["FFTUnitary"], color=COLORS["FFTUnitary"],
            lw=2.0, ms=6.5, markeredgewidth=1.0, markeredgecolor="white", label="FFTUnitary")
    ax.fill_between(bits_arr, np.clip(mean_cff - std_cff, 0, 1), np.clip(mean_cff + std_cff, 0, 1),
                    color=COLORS["FFTUnitary"], alpha=0.15)

    # 8-bit saturation guide
    ax.axvline(8, color="#888888", linestyle="--", linewidth=1.1, alpha=0.65)
    ax.annotate("8-bit saturation", xy=(8, 0.65), xytext=(8.3, 0.65),
                fontsize=9.5, color="#555555",
                arrowprops=dict(arrowstyle="->", color="#888888", lw=0.9))

    ax.set_title(r"Matrix Fidelity vs. DAC Bits ($\pm 1\sigma$ shaded)", fontsize=11.5, fontweight="bold", pad=10)
    ax.set_xlabel("DAC Resolution [bits]", fontsize=10.5, labelpad=6)
    ax.set_ylabel(r"Matrix Fidelity $\mathcal{F} = \mathrm{corr}(\mathbf{T}, \mathbf{M})$", fontsize=11, labelpad=6)
    ax.set_xticks(bits_sweep)
    ax.set_xlim(3.8, 12.2)
    ax.set_ylim(0.60, 1.02)
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.legend(loc="lower right", fontsize=9.5, framealpha=0.95, edgecolor="#cccccc")

    plt.tight_layout()

    report_dir = repo_root / "report" / "Images"
    pres_dir = repo_root / "presentation" / "images"
    report_dir.mkdir(parents=True, exist_ok=True)
    pres_dir.mkdir(parents=True, exist_ok=True)

    fig.savefig(report_dir / "exp2_dac_quantization.png", bbox_inches="tight")
    fig.savefig(report_dir / "exp2_dac_and_power.png", bbox_inches="tight")
    fig.savefig(pres_dir / "exp2_dac_quantization.png", bbox_inches="tight")
    plt.close(fig)

    print(f"[+] Successfully saved publication-quality DAC figure to:")
    print(f"  - {report_dir / 'exp2_dac_quantization.png'}")
    print(f"  - {pres_dir / 'exp2_dac_quantization.png'}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="DAC Quantization Study")
    parser.add_argument("--recompute", action="store_true", help="Recompute data instead of loading cache")
    args = parser.parse_args()
    run_dac_study(recompute=args.recompute)
