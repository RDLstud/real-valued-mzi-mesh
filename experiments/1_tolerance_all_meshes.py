#!/usr/bin/env python3
"""
Experiment 1: Hardware Tolerance Benchmark (Phase Jitter & Coupler Imbalance)
=============================================================================
Provides empirical tolerance curves for all signed MZI mesh architectures:
1. Type 0: Coherent SVD mesh (Shen/Clements)
2. Type 2: Incoherent excess reference port mesh
3. Type 3: Incoherent simplified unistochastic mesh (Wu et al. 2023)
4. GridUnitary: Coherent pseudo-real mesh with Clements rectangular topology
5. FFTUnitary: Coherent pseudo-real mesh with Cooley-Tukey butterfly topology

Evaluates:
- (A) Thermal Phase Noise / Shifter Jitter: sigma_theta in [0 deg, 10 deg]
- (B) Directional Coupler Power Splitting Imbalance: epsilon in [0.00, 0.20] (50% +/- eps)

Generates:
- report/Images/exp1_tolerance_all_meshes.png (horizontal 1x2 layout for report)
- presentation/images/exp1_tolerance_all_meshes.png (vertical 2x1 layout for presentation)
"""

import sys
import argparse
import time
from pathlib import Path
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


def run_tolerance_benchmark(
    recompute: bool = False,
    std_mode: str = "key",
    num_targets: int = 6,
    num_noise_trials: int = 20,
    seed_base: int = 100,
    output_dir: str = "report/Images",
    pres_dir: str = "presentation/images",
    filename: str = "exp1_tolerance_all_meshes.png",
    only_selected: bool = False,
):
    print("=" * 75)
    print("EXPERIMENT 1: HARDWARE TOLERANCE BENCHMARK ACROSS ALL SIGNED MESHES")
    print(f"Targets: {num_targets} | Monte Carlo trials/point: {num_noise_trials} | Std mode: {std_mode.upper()}")
    print("=" * 75)

    base_dir = Path(__file__).resolve().parent
    cache_file = base_dir / "data" / "exp1_tolerance_data.npz"
    cache_file.parent.mkdir(parents=True, exist_ok=True)

    mesh_keys = [
        "Type 0 (SVD Coherent)",
        "Type 2 (Incoherent Ref)",
        "Type 3 (Incoherent Diff)",
        "GridUnitary (Pseudo-Real)",
        "FFTUnitary (Pseudo-Real)",
    ]

    sigmas_deg = np.linspace(0.0, 10.0, 11)
    sigmas_rad = np.deg2rad(sigmas_deg)
    epsilons = np.linspace(0.0, 0.20, 9)

    if cache_file.exists() and not recompute:
        print(f"[+] Loading cached benchmark data from: {cache_file}")
        data = np.load(cache_file)
        mean_phase = {k: data[f"mean_p_{k}"] for k in mesh_keys}
        std_phase = {k: data[f"std_p_{k}"] for k in mesh_keys}
        mean_coupler = {k: data[f"mean_c_{k}"] for k in mesh_keys}
        std_coupler = {k: data[f"std_c_{k}"] for k in mesh_keys}
    else:
        print(f"[!] Computing tolerance benchmark from scratch across {num_targets} random targets...")
        N = 4
        all_phase_runs = {k: [] for k in mesh_keys}
        all_coupler_runs = {k: [] for k in mesh_keys}

        t_start = time.time()
        for t_idx in range(num_targets):
            seed = seed_base + t_idx * 31
            rng = np.random.default_rng(seed)
            T_target = rng.uniform(-0.5, 0.5, size=(N, N))
            print(f"  Target {t_idx+1}/{num_targets} (seed={seed})...")

            # 1. Type 0
            m0 = Type0MZIMesh(N)
            f0 = m0.fit_target_matrix(T_target, max_iter=250, n_restarts=4, seed=seed)

            # 2. Type 2
            f2 = fit_target_matrix(T_target, mesh_type="type2", method="scipy", max_iter=250, n_restarts=4)

            # 3. Type 3
            f3 = fit_target_matrix(T_target, mesh_type="type3", method="scipy", max_iter=250, n_restarts=4)

            # 4. GridUnitary
            m_grid = PseudoRealMZIMesh(N, topology="grid")
            f_grid = m_grid.fit_target_matrix(T_target, max_iter=250, n_restarts=4, seed=seed)

            # 5. FFTUnitary
            m_fft = PseudoRealMZIMesh(N, topology="fft")
            f_fft = m_fft.fit_target_matrix(T_target, max_iter=250, n_restarts=4, seed=seed)

            # SWEEP A: Phase Noise
            target_phase = {k: [] for k in mesh_keys}
            for s_rad in sigmas_rad:
                c0, c2, c3, cg, cf = [], [], [], [], []
                for _ in range(num_noise_trials):
                    # Type 0
                    p0 = apply_phase_noise(f0["thetas"], s_rad, rng=rng)
                    M0 = np.real(m0.forward(p0, sigma=f0["sigma"]))
                    c0.append(figure_of_merit_corr(T_target, M0))

                    # Type 2
                    p2 = apply_phase_noise(f2["thetas"], s_rad, rng=rng)
                    M2 = Type2MZIMesh(N).forward(p2)
                    c2.append(figure_of_merit_corr(T_target, M2))

                    # Type 3
                    p3 = apply_phase_noise(f3["thetas"], s_rad, rng=rng)
                    M3 = Type3MZIMesh(N).forward(p3)
                    c3.append(figure_of_merit_corr(T_target, M3))

                    # GridUnitary
                    pg = apply_phase_noise(f_grid["thetas"], s_rad, rng=rng)
                    Mg = m_grid.forward(pg)
                    cg.append(figure_of_merit_corr(T_target, Mg))

                    # FFTUnitary
                    pf = apply_phase_noise(f_fft["thetas"], s_rad, rng=rng)
                    Mf = m_fft.forward(pf)
                    cf.append(figure_of_merit_corr(T_target, Mf))

                target_phase["Type 0 (SVD Coherent)"].append(np.mean(c0))
                target_phase["Type 2 (Incoherent Ref)"].append(np.mean(c2))
                target_phase["Type 3 (Incoherent Diff)"].append(np.mean(c3))
                target_phase["GridUnitary (Pseudo-Real)"].append(np.mean(cg))
                target_phase["FFTUnitary (Pseudo-Real)"].append(np.mean(cf))

            for k in mesh_keys:
                all_phase_runs[k].append(target_phase[k])

            # SWEEP B: Coupler Splitting Imbalance (Open-Loop)
            target_coupler = {k: [] for k in mesh_keys}
            for eps in epsilons:
                # Type 0
                m0_imp = Type0MZIMesh(N, epsilon=eps)
                M0 = np.real(m0_imp.forward(f0["thetas"], sigma=f0["sigma"]))
                target_coupler["Type 0 (SVD Coherent)"].append(figure_of_merit_corr(T_target, M0))

                # Type 2
                m2_imp = Type2MZIMesh(N, epsilon=eps)
                M2 = m2_imp.forward(f2["thetas"])
                target_coupler["Type 2 (Incoherent Ref)"].append(figure_of_merit_corr(T_target, M2))

                # Type 3
                m3_imp = Type3MZIMesh(N, epsilon=eps)
                M3 = m3_imp.forward(f3["thetas"])
                target_coupler["Type 3 (Incoherent Diff)"].append(figure_of_merit_corr(T_target, M3))

                # GridUnitary
                mg_imp = PseudoRealMZIMesh(N, topology="grid", epsilon=eps)
                Mg = mg_imp.forward(f_grid["thetas"])
                target_coupler["GridUnitary (Pseudo-Real)"].append(figure_of_merit_corr(T_target, Mg))

                # FFTUnitary
                mf_imp = PseudoRealMZIMesh(N, topology="fft", epsilon=eps)
                Mf = mf_imp.forward(f_fft["thetas"])
                target_coupler["FFTUnitary (Pseudo-Real)"].append(figure_of_merit_corr(T_target, Mf))

            for k in mesh_keys:
                all_coupler_runs[k].append(target_coupler[k])

        mean_phase = {k: np.mean(all_phase_runs[k], axis=0) for k in mesh_keys}
        std_phase = {k: np.std(all_phase_runs[k], axis=0) for k in mesh_keys}
        mean_coupler = {k: np.mean(all_coupler_runs[k], axis=0) for k in mesh_keys}
        std_coupler = {k: np.std(all_coupler_runs[k], axis=0) for k in mesh_keys}

        # Cache data
        save_dict = {}
        for k in mesh_keys:
            save_dict[f"mean_p_{k}"] = mean_phase[k]
            save_dict[f"std_p_{k}"] = std_phase[k]
            save_dict[f"mean_c_{k}"] = mean_coupler[k]
            save_dict[f"std_c_{k}"] = std_coupler[k]
        np.savez(cache_file, **save_dict)
        print(f"[+] Simulation completed in {time.time()-t_start:.1f}s. Saved cache to {cache_file}")

    colors = {
        "Type 0 (SVD Coherent)": "#1f77b4",     # Blue
        "Type 2 (Incoherent Ref)": "#ff7f0e",    # Orange
        "Type 3 (Incoherent Diff)": "#2ca02c",   # Green (accent)
        "GridUnitary (Pseudo-Real)": "#9467bd",  # Purple
        "FFTUnitary (Pseudo-Real)": "#d62728",   # Red
    }

    markers = {
        "Type 0 (SVD Coherent)": "o",
        "Type 2 (Incoherent Ref)": "v",
        "Type 3 (Incoherent Diff)": "s",
        "GridUnitary (Pseudo-Real)": "^",
        "FFTUnitary (Pseudo-Real)": "d",
    }

    linestyles = {
        "Type 0 (SVD Coherent)": "-",
        "Type 2 (Incoherent Ref)": "--",
        "Type 3 (Incoherent Diff)": "-",
        "GridUnitary (Pseudo-Real)": "-.",
        "FFTUnitary (Pseudo-Real)": ":",
    }

    def should_fill(arch_name: str) -> bool:
        if std_mode in ("all", "all_half"):
            return True
        if std_mode in ("key", "key+fft", "key+grid", "types", "types023"):
            if "Type 0" in arch_name or "Type 3" in arch_name:
                return True
        if std_mode in ("types", "types023"):
            if "Type 2" in arch_name:
                return True
        if std_mode in ("fft", "key+fft", "pseudoreal", "grid+fft"):
            if "FFT" in arch_name:
                return True
        if std_mode in ("grid", "key+grid", "pseudoreal", "grid+fft"):
            if "Grid" in arch_name:
                return True
        return False

    active_keys = [k for k in mesh_keys if should_fill(k)] if only_selected else mesh_keys

    if std_mode in ("pseudoreal", "grid+fft", "all_half"):
        title_suffix = r" ($\pm 0.5\sigma$ shaded)"
    elif std_mode != "none":
        title_suffix = r" ($\pm 1\sigma$ shaded)"
    else:
        title_suffix = ""

    def clean_name(k: str) -> str:
        return k.split(" (")[0]

    # -------------------------------------------------------------------------
    # 1. HORIZONTAL LAYOUT (1x2) FOR REPORT
    # -------------------------------------------------------------------------
    fig_h, (ax1_h, ax2_h) = plt.subplots(1, 2, figsize=(14, 5.2), dpi=300)

    for k in active_keys:
        is_key = ("Type 3" in k or "Type 0" in k)
        lw = 2.4 if "Type 3" in k else (2.1 if "Type 0" in k else 1.7)
        ms = 7 if "Type 3" in k else (6.5 if "Type 0" in k else 5.5)
        ax1_h.plot(
            sigmas_deg,
            mean_phase[k],
            label=clean_name(k),
            color=colors[k],
            marker=markers[k],
            markersize=ms,
            linewidth=lw,
            linestyle=linestyles[k],
            markeredgewidth=1.2,
            markeredgecolor="white",
        )
        if should_fill(k):
            s_p = std_phase[k] * 0.5 if (std_mode == "all_half" or "Grid" in k or "FFT" in k) else std_phase[k]
            ax1_h.fill_between(
                sigmas_deg,
                np.clip(mean_phase[k] - s_p, 0, 1),
                np.clip(mean_phase[k] + s_p, 0, 1),
                color=colors[k],
                alpha=0.15,
            )

    ax1_h.set_title(r"$\mathbf{(A)}$ Matrix Fidelity vs. Thermal Phase Noise $\sigma_\theta$" + title_suffix, fontsize=12, fontweight="bold", pad=12)
    ax1_h.set_xlabel(r"Phase Shifter Jitter $\sigma_\theta$ [degrees]", fontsize=11)
    ax1_h.set_ylabel(r"Matrix Fidelity $\mathcal{F} = \mathrm{corr}(\mathbf{T}, \mathbf{M})$", fontsize=11)
    ax1_h.set_xlim(0, 10)
    ax1_h.set_ylim(0.25, 1.02)
    ax1_h.grid(True, linestyle="--", alpha=0.45)
    ax1_h.legend(loc="lower left", fontsize=9.5, framealpha=0.95, edgecolor="#cccccc")

    for k in active_keys:
        lw = 2.4 if "Type 3" in k else (2.1 if "Type 0" in k else 1.7)
        ms = 7 if "Type 3" in k else (6.5 if "Type 0" in k else 5.5)
        ax2_h.plot(
            epsilons,
            mean_coupler[k],
            label=clean_name(k),
            color=colors[k],
            marker=markers[k],
            markersize=ms,
            linewidth=lw,
            linestyle=linestyles[k],
            markeredgewidth=1.2,
            markeredgecolor="white",
        )
        if should_fill(k):
            s_c = std_coupler[k] * 0.5 if (std_mode == "all_half" or "Grid" in k or "FFT" in k) else std_coupler[k]
            ax2_h.fill_between(
                epsilons,
                np.clip(mean_coupler[k] - s_c, 0, 1),
                np.clip(mean_coupler[k] + s_c, 0, 1),
                color=colors[k],
                alpha=0.15,
            )

    ax2_h.set_title(r"$\mathbf{(B)}$ Matrix Fidelity vs. Coupler Imbalance $\epsilon$" + title_suffix, fontsize=12, fontweight="bold", pad=12)
    ax2_h.set_xlabel(r"Coupler Imbalance $\epsilon$", fontsize=11)
    ax2_h.set_ylabel(r"Matrix Fidelity $\mathcal{F} = \mathrm{corr}(\mathbf{T}, \mathbf{M})$", fontsize=11)
    ax2_h.set_xlim(0.0, 0.20)
    ax2_h.set_ylim(0.35, 1.02)
    ax2_h.grid(True, linestyle="--", alpha=0.45)
    ax2_h.legend(loc="lower left", fontsize=9.5, framealpha=0.95, edgecolor="#cccccc")

    plt.tight_layout()
    out_h = Path(output_dir) / filename
    out_h.parent.mkdir(parents=True, exist_ok=True)
    fig_h.savefig(out_h, bbox_inches="tight")
    plt.close(fig_h)
    print(f"[+] Saved report plot (horizontal) to: {out_h}")

    # -------------------------------------------------------------------------
    # 2. VERTICAL LAYOUT (2x1) FOR PRESENTATION
    # -------------------------------------------------------------------------
    fig_v, (ax1_v, ax2_v) = plt.subplots(2, 1, figsize=(6.5, 9.2), dpi=300)

    for k in active_keys:
        lw = 2.4 if "Type 3" in k else (2.1 if "Type 0" in k else 1.6)
        ms = 6.5 if "Type 3" in k else (6.0 if "Type 0" in k else 5.0)
        ax1_v.plot(
            sigmas_deg,
            mean_phase[k],
            label=clean_name(k),
            color=colors[k],
            marker=markers[k],
            markersize=ms,
            linewidth=lw,
            linestyle=linestyles[k],
        )
        if should_fill(k):
            s_p = std_phase[k] * 0.5 if (std_mode == "all_half" or "Grid" in k or "FFT" in k) else std_phase[k]
            ax1_v.fill_between(
                sigmas_deg,
                np.clip(mean_phase[k] - s_p, 0, 1),
                np.clip(mean_phase[k] + s_p, 0, 1),
                color=colors[k],
                alpha=0.15,
            )

    ax1_v.set_title(r"$\mathbf{(A)}$ Matrix Fidelity vs. Thermal Phase Noise $\sigma_\theta$" + title_suffix, fontsize=11, fontweight="bold", pad=8)
    ax1_v.set_xlabel(r"Phase Shifter Jitter $\sigma_\theta$ [degrees]", fontsize=10)
    ax1_v.set_ylabel(r"Matrix Fidelity $\mathcal{F} = \mathrm{corr}(\mathbf{T}, \mathbf{M})$", fontsize=10)
    ax1_v.set_xlim(0, 10)
    ax1_v.set_ylim(0.25, 1.02)
    ax1_v.grid(True, linestyle="--", alpha=0.45)
    ax1_v.legend(loc="lower left", fontsize=8.5, framealpha=0.95)

    for k in active_keys:
        lw = 2.4 if "Type 3" in k else (2.1 if "Type 0" in k else 1.6)
        ms = 6.5 if "Type 3" in k else (6.0 if "Type 0" in k else 5.0)
        ax2_v.plot(
            epsilons,
            mean_coupler[k],
            label=clean_name(k),
            color=colors[k],
            marker=markers[k],
            markersize=ms,
            linewidth=lw,
            linestyle=linestyles[k],
        )
        if should_fill(k):
            s_c = std_coupler[k] * 0.5 if (std_mode == "all_half" or "Grid" in k or "FFT" in k) else std_coupler[k]
            ax2_v.fill_between(
                epsilons,
                np.clip(mean_coupler[k] - s_c, 0, 1),
                np.clip(mean_coupler[k] + s_c, 0, 1),
                color=colors[k],
                alpha=0.15,
            )

    ax2_v.set_title(r"$\mathbf{(B)}$ Matrix Fidelity vs. Coupler Imbalance $\epsilon$" + title_suffix, fontsize=11, fontweight="bold", pad=8)
    ax2_v.set_xlabel(r"Coupler Imbalance $\epsilon$", fontsize=10)
    ax2_v.set_ylabel(r"Matrix Fidelity $\mathcal{F} = \mathrm{corr}(\mathbf{T}, \mathbf{M})$", fontsize=10)
    ax2_v.set_xlim(0.0, 0.20)
    ax2_v.set_ylim(0.35, 1.02)
    ax2_v.grid(True, linestyle="--", alpha=0.45)
    ax2_v.legend(loc="lower left", fontsize=8.5, framealpha=0.95)

    plt.tight_layout()
    out_v = Path(pres_dir) / filename
    out_v.parent.mkdir(parents=True, exist_ok=True)
    fig_v.savefig(out_v, bbox_inches="tight")
    plt.close(fig_v)
    print(f"[+] Saved presentation plot (vertical) to: {out_v}")

    return {
        "mean_phase": mean_phase,
        "std_phase": std_phase,
        "mean_coupler": mean_coupler,
        "std_coupler": std_coupler,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Experiment 1: Hardware Tolerance Benchmark")
    parser.add_argument("--recompute", action="store_true", help="Force recomputation instead of using cache")
    parser.add_argument(
        "--std-mode",
        type=str,
        default="all_half",
        choices=["key", "key+grid", "key+fft", "types", "pseudoreal", "grid", "fft", "all", "all_half", "none"],
        help="Standard deviation mode: 'key' (Type 0 and 3), 'types' (Type 0, 2, 3), 'pseudoreal' (Grid and FFT), 'all', 'all_half', or 'none'",
    )
    parser.add_argument(
        "--filename",
        type=str,
        default="exp1_tolerance_all_meshes.png",
        help="Output image filename (default: exp1_tolerance_all_meshes.png)",
    )
    parser.add_argument(
        "--only-selected",
        action="store_true",
        help="Plot only the selected architectures rather than all 5 with selected ribbons",
    )
    args = parser.parse_args()

    run_tolerance_benchmark(
        recompute=args.recompute,
        std_mode=args.std_mode,
        filename=args.filename,
        only_selected=args.only_selected,
    )
