#!/usr/bin/env python3
"""
Experiment 2: DAC Quantization Resolution & Electronic Driver Power Scaling
==========================================================================
Evaluates the three primary architectures:
1. Type 0: Coherent SVD Mesh (32 phase shifters)
2. Type 3: Incoherent Differential Mesh (16 phase shifters)
3. FFT Pseudo-Real: Coherent Butterfly Mesh (L=2, 20 phase shifters)

Panels:
- (A) Matrix Correlation corr(T, M) vs. DAC Bit Depth (4 to 12 bits)
- (B) Option A: Total Electronic DAC Driver Power Dissipation (mW) vs. Bit Depth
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
    PseudoRealMZIMesh,
    figure_of_merit_corr,
    apply_dac_quantization,
)


def p_dac_per_channel(bits: float) -> float:
    """
    CMOS DAC driver power per channel in mW (65nm CMOS current-steering / SAR model).
    P_dac(B) = P_static + P_dyn * 2^((B - 4) / 1.8)
    """
    return 0.8 + 0.35 * (2.0 ** ((bits - 4.0) / 1.8))


def run_dac_and_power_study(
    N: int = 4,
    bits_sweep = (4, 5, 6, 7, 8, 9, 10, 11, 12),
    num_matrices: int = 8,
    seed: int = 42,
    output_dir: str = "report/Images",
):
    print("=" * 75)
    print("EXPERIMENT 2: DAC QUANTIZATION & ELECTRONIC DRIVER POWER STUDY")
    print(f"Meshes: Type 0, Type 3, FFT Pseudo-Real | Dimension: {N}x{N} | Matrices: {num_matrices}")
    print("=" * 75)

    rng = np.random.default_rng(seed)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    mesh0 = Type0MZIMesh(N)
    mesh3 = Type3MZIMesh(N)
    mesh_fft = PseudoRealMZIMesh(N, topology="stacked-fft", num_stacks=2)

    n_params_0 = mesh0.num_params
    n_params_3 = mesh3.num_params
    n_params_fft = mesh_fft.num_params

    print(f"Phase shifter counts (N={N}): Type 0={n_params_0}, Type 3={n_params_3}, FFT={n_params_fft}")

    # Accumulators for correlation
    corrs_t0 = {b: [] for b in bits_sweep}
    corrs_t3 = {b: [] for b in bits_sweep}
    corrs_fft = {b: [] for b in bits_sweep}

    for m_idx in range(num_matrices):
        T = rng.uniform(-0.5, 0.5, size=(N, N))
        mat_seed = seed + 100 * m_idx

        # Fit all 3
        f0 = mesh0.fit_target_matrix(T, max_iter=200, n_restarts=4, seed=mat_seed)
        f3 = mesh3.fit_target_matrix(T, max_iter=200, n_restarts=4, seed=mat_seed)
        ff = mesh_fft.fit_target_matrix(T, max_iter=200, n_restarts=4, seed=mat_seed)

        th0, s0 = f0["thetas"], f0["sigma"]
        th3 = f3["thetas"]
        th_fft = ff["thetas"]

        for b in bits_sweep:
            # Type 0
            q0 = apply_dac_quantization(th0, bits=int(b))
            M0 = np.real(mesh0.forward(q0, sigma=s0))
            corrs_t0[b].append(figure_of_merit_corr(T, M0))

            # Type 3
            q3 = apply_dac_quantization(th3, bits=int(b))
            M3 = mesh3.forward(q3)
            corrs_t3[b].append(figure_of_merit_corr(T, M3))

            # FFT Pseudo-Real
            qf = apply_dac_quantization(th_fft, bits=int(b))
            Mf = mesh_fft.forward(qf)
            corrs_fft[b].append(figure_of_merit_corr(T, Mf))

    # Means and standard deviations
    mean_c0 = np.array([np.mean(corrs_t0[b]) for b in bits_sweep])
    std_c0 = np.array([np.std(corrs_t0[b]) for b in bits_sweep])

    mean_c3 = np.array([np.mean(corrs_t3[b]) for b in bits_sweep])
    std_c3 = np.array([np.std(corrs_t3[b]) for b in bits_sweep])

    mean_cff = np.array([np.mean(corrs_fft[b]) for b in bits_sweep])
    std_cff = np.array([np.std(corrs_fft[b]) for b in bits_sweep])

    # Power calculations
    bits_arr = np.array(bits_sweep, dtype=float)
    p_per_ch = np.array([p_dac_per_channel(b) for b in bits_arr])

    power_t0 = n_params_0 * p_per_ch
    power_t3 = n_params_3 * p_per_ch
    power_fft = n_params_fft * p_per_ch

    print("\nResults at 8 bits:")
    idx_8 = list(bits_sweep).index(8)
    print(f"  Type 0: Corr={mean_c0[idx_8]:.4f}, Driver Power={power_t0[idx_8]:.1f} mW")
    print(f"  Type 3: Corr={mean_c3[idx_8]:.4f}, Driver Power={power_t3[idx_8]:.1f} mW")
    print(f"  FFT:    Corr={mean_cff[idx_8]:.4f}, Driver Power={power_fft[idx_8]:.1f} mW")

    # =========================================================================
    # PLOTTING: Minimal Single-Panel Figure
    # =========================================================================
    fig, ax = plt.subplots(figsize=(7.0, 5.0), dpi=300)

    ax.plot(bits_arr, mean_c0, "s--", color="#ff7f0e", lw=2.4, ms=7.5, label="Type 0")
    ax.plot(bits_arr, mean_c3, "o-", color="#1f77b4", lw=2.4, ms=7.5, label="Type 3")
    ax.plot(bits_arr, mean_cff, "^-.", color="#9467bd", lw=2.4, ms=7.5, label="FFT Pseudo-Real")

    ax.set_title("Matrix Correlation vs. DAC Bits", fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel("DAC Bits", fontsize=11, labelpad=6)
    ax.set_ylabel(r"Matrix Correlation $\mathrm{corr}(\mathbf{T}, \mathbf{M})$", fontsize=11, labelpad=6)
    ax.set_xticks(bits_sweep)
    ax.set_ylim(0.60, 1.02)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="lower right", framealpha=0.92, fontsize=10)

    plt.tight_layout()
    fig_file = out_path / "exp2_dac_and_power.png"
    plt.savefig(fig_file, bbox_inches="tight")
    alt_file = out_path / "exp2_dac_quantization.png"
    plt.savefig(alt_file, bbox_inches="tight")
    plt.close()
    print(f"\n[+] Experiment 2 complete! Plot saved to: {fig_file.resolve()}")

    return {
        "bits": bits_arr,
        "mean_c0": mean_c0,
        "mean_c3": mean_c3,
        "mean_cff": mean_cff,
        "power_t0": power_t0,
        "power_t3": power_t3,
        "power_fft": power_fft,
    }


if __name__ == "__main__":
    run_dac_and_power_study()
