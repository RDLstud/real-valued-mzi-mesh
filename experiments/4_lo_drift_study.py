#!/usr/bin/env python3
"""
Test 4: Local Oscillator (LO) Sensitivity & Drift Benchmark
===========================================================
Evaluates matrix fidelity under optical Local Oscillator (LO) phase jitter
in a realistic coupled physical defects environment:
  - Fixed directional coupler imbalance: epsilon = 0.05 (5%)
  - Thermal phase jitter: sigma_theta = 2.0 degrees

Evaluates all 5 signed photonic architectures:
  1. Type 0: Coherent SVD mesh (homodyne detection with LO)
  2. GridUnitary: Pseudo-real Clements mesh (homodyne detection with LO)
  3. FFTUnitary: Pseudo-real Butterfly mesh (homodyne detection with LO)
  4. Type 2: Incoherent Reference mesh (balanced power detection, NO LO)
  5. Type 3: Incoherent Differential mesh (balanced power detection, NO LO)

Evaluates:
  - Stochastic LO phase jitter: sigma_LO in [0, 30] deg
  - Multi-target statistical benchmarking (mean and std across targets)
  - Persistent caching in experiments/data/exp4_lo_drift_data.npz
  - Standard deviation visualization modes: types023, pseudoreal, all, none
"""

import sys
import time
import argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import matplotlib.pyplot as plt

# Add src to python path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from photonic_mzi import (
    Type0MZIMesh,
    Type2MZIMesh,
    Type3MZIMesh,
    PseudoRealMZIMesh,
    fit_target_matrix,
    figure_of_merit_corr,
    apply_phase_noise,
)

MESH_KEYS = [
    "Type 0",
    "GridUnitary",
    "FFTUnitary",
    "Type 2",
    "Type 3",
]

COLORS = {
    "Type 0": "#1f77b4",       # Blue
    "GridUnitary": "#9467bd",  # Purple
    "FFTUnitary": "#d62728",   # Red
    "Type 2": "#ff7f0e",      # Orange
    "Type 3": "#2ca02c",      # Green
}

MARKERS = {
    "Type 0": "o",
    "GridUnitary": "^",
    "FFTUnitary": "d",
    "Type 2": "v",
    "Type 3": "s",
}

LINESTYLES = {
    "Type 0": "-",
    "GridUnitary": "-.",
    "FFTUnitary": ":",
    "Type 2": "--",
    "Type 3": "-",
}


def compute_target_worker(args):
    t_idx, N, eps_fixed, sigma_th_deg, num_trials, seed_base = args
    seed = seed_base + t_idx * 37
    rng = np.random.default_rng(seed)
    T_target = rng.uniform(-0.5, 0.5, size=(N, N))
    sigma_th_rad = np.deg2rad(sigma_th_deg)

    drift_deg = np.linspace(0.0, 180.0, 37)
    drift_rad = np.radians(drift_deg)

    sigma_lo_deg = np.linspace(0.0, 30.0, 13)
    sigma_lo_rad = np.radians(sigma_lo_deg)

    # 1. Nominal fits on ideal chip
    m0_ideal = Type0MZIMesh(N)
    f0 = m0_ideal.fit_target_matrix(T_target, max_iter=250, n_restarts=4, seed=seed)

    m_grid_ideal = PseudoRealMZIMesh(N, topology="grid")
    f_grid = m_grid_ideal.fit_target_matrix(T_target, max_iter=250, n_restarts=4, seed=seed)

    m_fft_ideal = PseudoRealMZIMesh(N, topology="fft")
    f_fft = m_fft_ideal.fit_target_matrix(T_target, max_iter=250, n_restarts=4, seed=seed)

    f2 = fit_target_matrix(T_target, mesh_type="type2", method="scipy", max_iter=250, n_restarts=4)
    f3 = fit_target_matrix(T_target, mesh_type="type3", method="scipy", max_iter=250, n_restarts=4)

    # 2. Hardware instances with fixed coupler imbalance
    m0_hw = Type0MZIMesh(N, epsilon=eps_fixed)
    mg_hw = PseudoRealMZIMesh(N, topology="grid", epsilon=eps_fixed)
    mf_hw = PseudoRealMZIMesh(N, topology="fft", epsilon=eps_fixed)
    m2_hw = Type2MZIMesh(N, epsilon=eps_fixed)
    m3_hw = Type3MZIMesh(N, epsilon=eps_fixed)

    # Sweep A: Deterministic LO Drift
    c_det = {k: [] for k in MESH_KEYS}
    for lo in drift_rad:
        t0, tg, tf, t2, t3 = [], [], [], [], []
        for _ in range(num_trials):
            p0_noisy = f0["thetas"] + rng.normal(0.0, sigma_th_rad, size=len(f0["thetas"]))
            M0 = np.real(m0_hw.forward(p0_noisy, sigma=f0["sigma"], lo_drift=lo))
            t0.append(figure_of_merit_corr(T_target, M0))

            pg_noisy = f_grid["thetas"] + rng.normal(0.0, sigma_th_rad, size=len(f_grid["thetas"]))
            Mg = mg_hw.forward(pg_noisy, lo_drift=lo)
            tg.append(figure_of_merit_corr(T_target, Mg))

            pf_noisy = f_fft["thetas"] + rng.normal(0.0, sigma_th_rad, size=len(f_fft["thetas"]))
            Mf = mf_hw.forward(pf_noisy, lo_drift=lo)
            tf.append(figure_of_merit_corr(T_target, Mf))

            p2_noisy = f2["thetas"] + rng.normal(0.0, sigma_th_rad, size=len(f2["thetas"]))
            M2 = m2_hw.forward(p2_noisy)
            t2.append(figure_of_merit_corr(T_target, M2))

            p3_noisy = f3["thetas"] + rng.normal(0.0, sigma_th_rad, size=len(f3["thetas"]))
            M3 = m3_hw.forward(p3_noisy)
            t3.append(figure_of_merit_corr(T_target, M3))

        c_det["Type 0"].append(np.mean(t0))
        c_det["GridUnitary"].append(np.mean(tg))
        c_det["FFTUnitary"].append(np.mean(tf))
        c_det["Type 2"].append(np.mean(t2))
        c_det["Type 3"].append(np.mean(t3))

    # Sweep B: Stochastic LO Jitter
    c_stoch = {k: [] for k in MESH_KEYS}
    for s_lo in sigma_lo_rad:
        t0, tg, tf, t2, t3 = [], [], [], [], []
        for _ in range(num_trials):
            lo_val = float(rng.normal(0.0, s_lo)) if s_lo > 0.0 else 0.0

            p0_noisy = f0["thetas"] + rng.normal(0.0, sigma_th_rad, size=len(f0["thetas"]))
            M0 = np.real(m0_hw.forward(p0_noisy, sigma=f0["sigma"], lo_drift=lo_val))
            t0.append(figure_of_merit_corr(T_target, M0))

            pg_noisy = f_grid["thetas"] + rng.normal(0.0, sigma_th_rad, size=len(f_grid["thetas"]))
            Mg = mg_hw.forward(pg_noisy, lo_drift=lo_val)
            tg.append(figure_of_merit_corr(T_target, Mg))

            pf_noisy = f_fft["thetas"] + rng.normal(0.0, sigma_th_rad, size=len(f_fft["thetas"]))
            Mf = mf_hw.forward(pf_noisy, lo_drift=lo_val)
            tf.append(figure_of_merit_corr(T_target, Mf))

            p2_noisy = f2["thetas"] + rng.normal(0.0, sigma_th_rad, size=len(f2["thetas"]))
            M2 = m2_hw.forward(p2_noisy)
            t2.append(figure_of_merit_corr(T_target, M2))

            p3_noisy = f3["thetas"] + rng.normal(0.0, sigma_th_rad, size=len(f3["thetas"]))
            M3 = m3_hw.forward(p3_noisy)
            t3.append(figure_of_merit_corr(T_target, M3))

        c_stoch["Type 0"].append(np.mean(t0))
        c_stoch["GridUnitary"].append(np.mean(tg))
        c_stoch["FFTUnitary"].append(np.mean(tf))
        c_stoch["Type 2"].append(np.mean(t2))
        c_stoch["Type 3"].append(np.mean(t3))

    return t_idx, c_det, c_stoch


def load_or_compute_data(
    N: int = 4,
    num_targets: int = 6,
    num_trials: int = 25,
    eps_fixed: float = 0.05,
    sigma_th_deg: float = 2.0,
    seed_base: int = 42,
    recompute: bool = False,
):
    cache_dir = Path(__file__).resolve().parent / "data"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / "exp4_lo_drift_data.npz"

    drift_deg = np.linspace(0.0, 180.0, 37)
    sigma_lo_deg = np.linspace(0.0, 30.0, 13)

    if cache_file.exists() and not recompute:
        print(f"[+] Loading cached LO benchmark data from: {cache_file}")
        data = np.load(cache_file)
        mean_det = {k: data[f"mean_det_{k}"] for k in MESH_KEYS}
        std_det = {k: data[f"std_det_{k}"] for k in MESH_KEYS}
        mean_stoch = {k: data[f"mean_stoch_{k}"] for k in MESH_KEYS}
        std_stoch = {k: data[f"std_stoch_{k}"] for k in MESH_KEYS}
        return drift_deg, sigma_lo_deg, mean_det, std_det, mean_stoch, std_stoch

    print(f"[!] Computing LO benchmark from scratch across {num_targets} random targets in parallel...")
    t_start = time.time()

    worker_args = [
        (t_idx, N, eps_fixed, sigma_th_deg, num_trials, seed_base)
        for t_idx in range(num_targets)
    ]

    with ProcessPoolExecutor(max_workers=min(num_targets, 12)) as executor:
        results = list(executor.map(compute_target_worker, worker_args))

    det_runs = {k: np.zeros((num_targets, len(drift_deg))) for k in MESH_KEYS}
    stoch_runs = {k: np.zeros((num_targets, len(sigma_lo_deg))) for k in MESH_KEYS}

    for t_idx, c_det, c_stoch in results:
        for k in MESH_KEYS:
            det_runs[k][t_idx] = c_det[k]
            stoch_runs[k][t_idx] = c_stoch[k]

    mean_det = {k: np.mean(det_runs[k], axis=0) for k in MESH_KEYS}
    std_det = {k: np.std(det_runs[k], axis=0) for k in MESH_KEYS}
    mean_stoch = {k: np.mean(stoch_runs[k], axis=0) for k in MESH_KEYS}
    std_stoch = {k: np.std(stoch_runs[k], axis=0) for k in MESH_KEYS}

    np.savez(
        cache_file,
        drift_deg=drift_deg,
        sigma_lo_deg=sigma_lo_deg,
        **{f"det_runs_{k}": det_runs[k] for k in MESH_KEYS},
        **{f"stoch_runs_{k}": stoch_runs[k] for k in MESH_KEYS},
        **{f"mean_det_{k}": mean_det[k] for k in MESH_KEYS},
        **{f"std_det_{k}": std_det[k] for k in MESH_KEYS},
        **{f"mean_stoch_{k}": mean_stoch[k] for k in MESH_KEYS},
        **{f"std_stoch_{k}": std_stoch[k] for k in MESH_KEYS},
    )
    print(f"[+] Saved computed data to: {cache_file} (took {time.time() - t_start:.1f}s)")
    return drift_deg, sigma_lo_deg, mean_det, std_det, mean_stoch, std_stoch


def plot_single_stoch(
    sigma_lo_deg,
    mean_stoch,
    std_stoch,
    std_mode: str = "none",
    filename: str = "lo_drift_stoch.png",
    figsize: tuple = (6.2, 4.8),
):
    """
    Plots the single-panel Stochastic LO Phase Jitter benchmark.
    Exports to both presentation/images/ and report/Images/.
    """
    repo_root = Path(__file__).resolve().parent.parent
    report_dir = repo_root / "report" / "Images"
    presentation_dir = repo_root / "presentation" / "images"

    report_dir.mkdir(parents=True, exist_ok=True)
    presentation_dir.mkdir(parents=True, exist_ok=True)

    def should_fill(k: str) -> bool:
        if std_mode in ["all", "all_half"]:
            return True
        elif std_mode == "types023":
            return k in ["Type 0", "Type 2", "Type 3"]
        elif std_mode == "pseudoreal":
            return k in ["GridUnitary", "FFTUnitary"]
        return False

    if std_mode in ["pseudoreal", "all_half"]:
        title_suffix = r" ($\pm 0.5\sigma$ shaded)"
    elif std_mode != "none":
        title_suffix = r" ($\pm 1\sigma$ shaded)"
    else:
        title_suffix = ""

    fig, ax = plt.subplots(figsize=figsize, dpi=300)

    for k in MESH_KEYS:
        lw = 2.4 if "Type 3" in k else (2.1 if "Type 0" in k else 1.7)
        ms = 6.5 if "Type 3" in k else 5.5
        m = mean_stoch[k]
        s = std_stoch[k]
        ax.plot(
            sigma_lo_deg,
            m,
            label=k,
            color=COLORS[k],
            marker=MARKERS[k],
            markersize=ms,
            linewidth=lw,
            linestyle=LINESTYLES[k],
            markeredgewidth=1.1,
            markeredgecolor="white",
        )
        if should_fill(k):
            if std_mode == "all_half":
                s_plot = s * 0.5
            elif std_mode == "pseudoreal":
                s_plot = s * 0.5
            elif k in ["GridUnitary", "FFTUnitary"]:
                s_plot = s * 0.5
            else:
                s_plot = s
            ax.fill_between(
                sigma_lo_deg,
                np.clip(m - s_plot, 0.0, 1.0),
                np.clip(m + s_plot, 0.0, 1.0),
                color=COLORS[k],
                alpha=0.18,
            )

    ax.set_title(r"Stochastic LO Phase Jitter" + title_suffix, fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel(r"LO Phase Jitter Standard Deviation $\sigma_{\mathrm{LO}}$ [degrees]" + "\n" + r"(Coupler $\epsilon = 0.05$, Phase Jitter $\sigma_\theta = 2^\circ$)", fontsize=10.5, labelpad=7)
    ax.set_ylabel(r"Matrix Fidelity $\mathcal{F} = \mathrm{corr}(\mathbf{T}, \mathbf{M})$", fontsize=11)
    ax.set_xlim(0, 30)
    ax.set_ylim(0.20, 1.02)
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.legend(loc="lower left", fontsize=9.5, framealpha=0.95, edgecolor="#cccccc")

    plt.tight_layout()

    rep_file = report_dir / filename
    pres_file = presentation_dir / filename

    fig.savefig(rep_file, bbox_inches="tight")
    fig.savefig(pres_file, bbox_inches="tight")
    plt.close(fig)
    print(f"[+] Saved single-panel plot to:\n  - {rep_file}\n  - {pres_file}")


def print_quantitative_summary(sigma_lo_deg, mean_stoch, std_stoch):
    print("\n" + "=" * 92)
    print("QUANTITATIVE SUMMARY: STOCHASTIC LO JITTER (Selected Sigmas)")
    print(f"{'Mesh':<14} | {'0 deg (mean±std)':<20} | {'5 deg (mean±std)':<20} | {'10 deg (mean±std)':<20} | {'30 deg (mean±std)':<20}")
    print("-" * 92)
    idx_s0 = 0
    idx_s5 = 2
    idx_s10 = 4
    idx_s30 = 12
    for k in MESH_KEYS:
        ss0 = f"{mean_stoch[k][idx_s0]:.3f} ± {std_stoch[k][idx_s0]:.3f}"
        ss5 = f"{mean_stoch[k][idx_s5]:.3f} ± {std_stoch[k][idx_s5]:.3f}"
        ss10 = f"{mean_stoch[k][idx_s10]:.3f} ± {std_stoch[k][idx_s10]:.3f}"
        ss30 = f"{mean_stoch[k][idx_s30]:.3f} ± {std_stoch[k][idx_s30]:.3f}"
        print(f"{k:<14} | {ss0:<20} | {ss5:<20} | {ss10:<20} | {ss30:<20}")
    print("=" * 92)


def main():
    parser = argparse.ArgumentParser(description="LO Drift Sensitivity Benchmark with Standard Deviation")
    parser.add_argument("--recompute", action="store_true", help="Recompute data instead of loading cache")
    parser.add_argument("--std-mode", type=str, default="all_half", choices=["types023", "pseudoreal", "all", "all_half", "none"])
    parser.add_argument("--generate-all", action="store_true", help="Generate all single-panel stochastic figures")
    args = parser.parse_args()

    drift_deg, sigma_lo_deg, mean_det, std_det, mean_stoch, std_stoch = load_or_compute_data(recompute=args.recompute)
    print_quantitative_summary(sigma_lo_deg, mean_stoch, std_stoch)

    if args.generate_all:
        print("\n[+] Generating all single-panel figure variations (Panel B only)...")
        plot_single_stoch(sigma_lo_deg, mean_stoch, std_stoch, std_mode="types023", filename="lo_drift_types023.png")
        plot_single_stoch(sigma_lo_deg, mean_stoch, std_stoch, std_mode="pseudoreal", filename="lo_drift_pseudoreal.png")
        plot_single_stoch(sigma_lo_deg, mean_stoch, std_stoch, std_mode="all_half", filename="lo_drift_combined_errors.png")
    else:
        plot_single_stoch(sigma_lo_deg, mean_stoch, std_stoch, std_mode=args.std_mode, filename="lo_drift_combined_errors.png")


if __name__ == "__main__":
    main()
