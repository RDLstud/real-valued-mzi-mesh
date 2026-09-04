#!/usr/bin/env python3
"""
Test A: Phase Noise & Thermal Jitter Sensitivity Simulation
============================================================
Evaluates how optical matrix correlation corr(T, M) degrades as thermal
fluctuations or electrical driver jitter increase on phase shifters.
Supports:
  - Type 3 (Proposed Simplified Incoherent Mesh, N^2 phase shifters)
  - Type 0 (Conventional Complex SVD Mesh, 2N^2 phase shifters)
  - Both (Side-by-side comparison)
Performs Monte Carlo trials across phase noise standard deviations.
"""

import sys
import argparse
import time
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize

# Add src to python path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src"))

from photonic_mzi import (
    Type0MZIMesh,
    Type3MZIMesh,
    fit_target_matrix,
    evaluate_phase_noise,
    apply_phase_noise,
    figure_of_merit_corr,
)


def fit_type0_mesh(T_target: np.ndarray, max_iter: int = 250, n_restarts: int = 6, seed: int = 42):
    """
    Fits Type 0 SVD mesh phase shifters to target matrix T.
    """
    N = T_target.shape[0]
    rng = np.random.default_rng(seed)
    mesh0 = Type0MZIMesh(N)
    U, s, Vt = np.linalg.svd(T_target)
    
    num_params = 2 * (N ** 2) * 2  # theta_u, phi_u, theta_v, phi_v (4 * N^2)
    
    def loss(p):
        half = N ** 2
        th_u = p[0:half]
        ph_u = p[half:2*half]
        th_v = p[2*half:3*half]
        ph_v = p[3*half:4*half]
        M = mesh0.forward(th_u, ph_u, s, th_v, ph_v)
        return 1.0 - figure_of_merit_corr(T_target, np.real(M))
        
    best_p, best_l = None, float("inf")
    for _ in range(n_restarts):
        p0 = rng.uniform(0.0, 2.0 * np.pi, size=num_params)
        res = minimize(loss, p0, method="L-BFGS-B", options={"maxiter": max_iter})
        if res.fun < best_l:
            best_l = res.fun
            best_p = res.x
            
    return {
        "mesh": mesh0,
        "thetas": best_p,
        "sigma_svd": s,
        "corr": 1.0 - best_l,
    }


def evaluate_type0_phase_noise(
    mesh0: Type0MZIMesh,
    thetas_nom: np.ndarray,
    sigma_svd: np.ndarray,
    target: np.ndarray,
    noise_stds: np.ndarray,
    num_trials: int = 30,
    include_lo_drift: bool = False,
    seed: int = 42,
):
    """
    Monte Carlo evaluation of Type 0 mesh under phase noise.
    """
    rng = np.random.default_rng(seed)
    N = target.shape[0]
    half = N ** 2
    
    mean_corrs, std_corrs, min_corrs, max_corrs = [], [], [], []
    for sigma in noise_stds:
        trial_corrs = []
        for _ in range(num_trials):
            if sigma > 0.0:
                noisy_p = apply_phase_noise(thetas_nom, sigma, rng=rng)
                lo_drift = rng.normal(0.0, sigma) if include_lo_drift else 0.0
            else:
                noisy_p = thetas_nom.copy()
                lo_drift = 0.0
                
            th_u = noisy_p[0:half]
            ph_u = noisy_p[half:2*half]
            th_v = noisy_p[2*half:3*half]
            ph_v = noisy_p[3*half:4*half]
            
            M_c = mesh0.forward(th_u, ph_u, sigma_svd, th_v, ph_v)
            if lo_drift != 0.0:
                M_c = M_c * np.exp(1j * lo_drift)
            c = figure_of_merit_corr(target, np.real(M_c))
            trial_corrs.append(c)
            
        trial_corrs = np.array(trial_corrs)
        mean_corrs.append(float(np.mean(trial_corrs)))
        std_corrs.append(float(np.std(trial_corrs)))
        min_corrs.append(float(np.min(trial_corrs)))
        max_corrs.append(float(np.max(trial_corrs)))
        
    return {
        "stds": np.array(noise_stds),
        "mean_corr": np.array(mean_corrs),
        "std_corr": np.array(std_corrs),
        "min_corr": np.array(min_corrs),
        "max_corr": np.array(max_corrs),
    }


def run_phase_noise_test(
    mesh_mode: str = "both",
    N: int = 4,
    num_trials: int = 30,
    include_lo_drift: bool = False,
    seed: int = 42,
    output_plot: str = "phase_noise_study.png",
):
    print("=" * 75)
    print(f"TEST A: PHASE NOISE & THERMAL JITTER SENSITIVITY (N = {N}x{N})")
    print(f"Mesh selection: {mesh_mode.upper()} | Monte Carlo trials per point: {num_trials} | Seed: {seed}")
    if include_lo_drift and mesh_mode in ("type0", "both"):
        print(">> Physical Local Oscillator (LO) reference path phase drift: ENABLED")
    print("=" * 75)

    np.random.seed(seed)
    T_target = np.random.uniform(-0.5, 0.5, size=(N, N))
    noise_stds_rad = np.linspace(0.0, 0.25, 11)
    noise_stds_deg = noise_stds_rad * (180.0 / np.pi)

    res_type3 = None
    res_type0 = None

    # --- Run Type 3 ---
    if mesh_mode in ("type3", "both"):
        print("\n--- [TYPE 3] Fitting initial nominal matrix (N^2 = 16 phase shifters)...")
        t0 = time.time()
        fit_res3 = fit_target_matrix(T_target, mesh_type="type3", method="scipy", max_iter=300, n_restarts=8)
        thetas_nom3 = fit_res3["thetas"]
        corr_nom3 = fit_res3["corr"]
        print(f"   Done in {time.time()-t0:.2f}s | Type 3 nominal corr: {corr_nom3:.5f}")

        print("   Running Monte Carlo phase noise sweep on Type 3...")
        mesh3 = Type3MZIMesh(N)
        res_type3 = evaluate_phase_noise(mesh3, thetas_nom3, T_target, noise_stds_rad, num_trials=num_trials, seed=seed)

    # --- Run Type 0 ---
    if mesh_mode in ("type0", "both"):
        print("\n--- [TYPE 0] Fitting initial nominal matrix (2N^2 SVD mesh)...")
        t0 = time.time()
        fit_res0 = fit_type0_mesh(T_target, max_iter=250, n_restarts=6, seed=seed)
        print(f"   Done in {time.time()-t0:.2f}s | Type 0 nominal corr: {fit_res0['corr']:.5f}")

        print("   Running Monte Carlo phase noise sweep on Type 0...")
        res_type0 = evaluate_type0_phase_noise(
            fit_res0["mesh"],
            fit_res0["thetas"],
            fit_res0["sigma_svd"],
            T_target,
            noise_stds_rad,
            num_trials=num_trials,
            include_lo_drift=include_lo_drift,
            seed=seed,
        )

    # --- Print Results Tables ---
    print("\n" + "=" * 75)
    print("MONTE CARLO SIMULATION RESULTS")
    print("=" * 75)

    if mesh_mode == "both":
        print(f"{'Jitter (deg)':>12} | {'Type 3 Mean':>13} | {'Type 3 Std':>11} | {'Type 0 Mean':>13} | {'Type 0 Std':>11}")
        print("-" * 75)
        for deg, m3, s3, m0, s0 in zip(
            noise_stds_deg,
            res_type3["mean_corr"],
            res_type3["std_corr"],
            res_type0["mean_corr"],
            res_type0["std_corr"],
        ):
            print(f"{deg:12.2f} | {m3:13.5f} | {s3:11.5f} | {m0:13.5f} | {s0:11.5f}")
    elif mesh_mode == "type3":
        print(f"{'Jitter (deg)':>14} | {'Mean corr':>12} | {'Std corr':>10} | {'Min corr':>10} | {'Max corr':>10}")
        print("-" * 75)
        for deg, m, s, mn, mx in zip(
            noise_stds_deg,
            res_type3["mean_corr"],
            res_type3["std_corr"],
            res_type3["min_corr"],
            res_type3["max_corr"],
        ):
            print(f"{deg:14.2f} | {m:12.5f} | {s:10.5f} | {mn:10.5f} | {mx:10.5f}")
    else:  # type0
        print(f"{'Jitter (deg)':>14} | {'Mean corr':>12} | {'Std corr':>10} | {'Min corr':>10} | {'Max corr':>10}")
        print("-" * 75)
        for deg, m, s, mn, mx in zip(
            noise_stds_deg,
            res_type0["mean_corr"],
            res_type0["std_corr"],
            res_type0["min_corr"],
            res_type0["max_corr"],
        ):
            print(f"{deg:14.2f} | {m:12.5f} | {s:10.5f} | {mn:10.5f} | {mx:10.5f}")
    print("-" * 75)

    # --- Plotting ---
    plt.figure(figsize=(9, 6), dpi=300)

    if res_type3 is not None:
        plt.plot(noise_stds_deg, res_type3["mean_corr"], color="#1f77b4", lw=2.4, marker="o", label="Type 3: Simplified Incoherent (16 sfasatori, depth 5)")
        plt.fill_between(
            noise_stds_deg,
            res_type3["mean_corr"] - res_type3["std_corr"],
            res_type3["mean_corr"] + res_type3["std_corr"],
            color="#1f77b4",
            alpha=0.2,
            label=r"Type 3 $\pm 1\sigma$ Confidence Interval",
        )

    if res_type0 is not None:
        label_t0 = "Type 0: Coherent SVD (32 sfasatori, depth 9)"
        if include_lo_drift:
            label_t0 += " + LO Drift"
        plt.plot(noise_stds_deg, res_type0["mean_corr"], color="#ff7f0e", lw=2.4, marker="s", label=label_t0)
        plt.fill_between(
            noise_stds_deg,
            res_type0["mean_corr"] - res_type0["std_corr"],
            res_type0["mean_corr"] + res_type0["std_corr"],
            color="#ff7f0e",
            alpha=0.2,
            label=r"Type 0 $\pm 1\sigma$ Confidence Interval",
        )

    plt.axhline(0.99, color="gray", ls="--", lw=1.2, label="High fidelity threshold (0.99)")
    plt.title(f"Phase Noise / Thermal Jitter Sensitivity (N = {N}x{N})", fontweight="bold", fontsize=13)
    plt.xlabel(r"Phase Noise Standard Deviation $\sigma_\theta$ (degrees)", fontsize=11)
    plt.ylabel(r"Matrix Correlation Metric $\mathrm{corr}(T, M)$", fontsize=11)
    plt.ylim(0.40, 1.02)
    plt.grid(True, alpha=0.4)
    plt.legend(loc="lower left", framealpha=0.9, fontsize=9.5)
    plt.tight_layout()

    out_path = Path(output_plot).resolve()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()
    print(f"\n[+] Saved plot to: {out_path}")
    print("=" * 75)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Phase Noise Sensitivity Test on MZI Meshes")
    parser.add_argument(
        "--mesh",
        type=str,
        default="both",
        choices=["type3", "type0", "both"],
        help="Mesh architecture to evaluate: 'type3', 'type0', or 'both' (default: both)",
    )
    parser.add_argument("--size", type=int, default=4, help="Matrix dimension N (default: 4)")
    parser.add_argument("--trials", type=int, default=25, help="Monte Carlo trials per point (default: 25)")
    parser.add_argument("--lo-drift", action="store_true", help="Include LO reference path drift on Type 0")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--output", type=str, default="phase_noise_study.png", help="Output plot filename")
    args = parser.parse_args()

    run_phase_noise_test(
        mesh_mode=args.mesh,
        N=args.size,
        num_trials=args.trials,
        include_lo_drift=args.lo_drift,
        seed=args.seed,
        output_plot=args.output,
    )
