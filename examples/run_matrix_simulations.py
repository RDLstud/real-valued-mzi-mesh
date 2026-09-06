#!/usr/bin/env python3
"""
Optical Matrix Fitting Simulation Runner (Wu et al. 2023 Reproduction)
=======================================================================
Runs batch simulations to evaluate matrix fitting fidelity corr(T, M)
across multiple random target matrices, different matrix sizes N,
and hardware loss/imbalance parameters (alpha, epsilon).
"""

import sys
import time
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Add src to python path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from photonic_mzi import fit_target_matrix, figure_of_merit_corr


def run_batch_simulation(
    N: int = 4,
    num_matrices: int = 20,
    mesh_type: str = "type3",
    method: str = "scipy",
    max_iter: int = 200,
    n_restarts: int = 4,
    alpha: float = 1.0,
    epsilon: float = 0.0,
    seed: int = 42,
):
    """
    Runs a batch of simulations fitting random target matrices T.
    """
    np.random.seed(seed)
    corrs = []
    losses = []
    execution_times = []
    
    print(f"\n" + "=" * 65)
    print(f"RUNNING BATCH SIMULATION: N = {N}x{N} | Mesh = {mesh_type.upper()}")
    print(f"Parameters: num_matrices={num_matrices}, method={method}, max_iter={max_iter}, n_restarts={n_restarts}")
    print(f"Hardware: alpha={alpha} (loss), epsilon={epsilon} (imbalance)")
    print("=" * 65)
    
    start_total_time = time.time()
    
    for idx in range(num_matrices):
        # Generate random target matrix T with values in [-0.5, 0.5]
        T_target = np.random.uniform(-0.5, 0.5, size=(N, N))
        
        t0 = time.time()
        res = fit_target_matrix(
            T_target,
            mesh_type=mesh_type,
            method=method,
            max_iter=max_iter,
            alpha=alpha,
            epsilon=epsilon,
            n_restarts=n_restarts,
        )
        t_elapsed = time.time() - t0
        
        corrs.append(res["corr"])
        losses.append(res["loss"])
        execution_times.append(t_elapsed)
        
        if (idx + 1) % max(1, num_matrices // 5) == 0 or idx == num_matrices - 1:
            print(f" Matrix {idx+1:3d}/{num_matrices} | Mean corr so far: {np.mean(corrs):.5f} | Max: {np.max(corrs):.5f} | Min: {np.min(corrs):.5f}")
            
    total_time = time.time() - start_total_time
    corrs = np.array(corrs)
    
    print("\n" + "-" * 65)
    print("SIMULATION SUMMARY RESULTS:")
    print(f"  - Mean Correlation corr(T, M): {np.mean(corrs):.5f}")
    print(f"  - Std Correlation:             {np.std(corrs):.5f}")
    print(f"  - Min Correlation:             {np.min(corrs):.5f}")
    print(f"  - Max Correlation:             {np.max(corrs):.5f}")
    print(f"  - Total Elapsed Time:          {total_time:.2f} s ({total_time/num_matrices:.3f} s/matrix)")
    print("-" * 65)
    
    return {
        "corrs": corrs,
        "losses": np.array(losses),
        "execution_times": np.array(execution_times),
        "N": N,
        "mesh_type": mesh_type,
        "alpha": alpha,
        "epsilon": epsilon,
    }


def plot_simulation_histogram(results, save_path: str = "simulation_histogram.png"):
    """
    Plots and saves a histogram of correlation scores (reproducing Figure 2B / 5A of paper).
    """
    corrs = results["corrs"]
    N = results["N"]
    mesh_type = results["mesh_type"]
    
    plt.figure(figsize=(8, 5))
    plt.hist(corrs, bins=15, color="#2b5c8f", edgecolor="black", alpha=0.8)
    plt.axvline(np.mean(corrs), color="red", linestyle="dashed", linewidth=2, label=f"Mean corr: {np.mean(corrs):.5f}")
    
    plt.title(f"Histogram of Optimized corr for {N}x{N} {mesh_type.upper()} Mesh")
    plt.xlabel("Figure of Merit corr(T, M)")
    plt.ylabel("Frequency")
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    
    out_file = Path(save_path)
    plt.savefig(out_file, dpi=200)
    plt.close()
    print(f"Histogram plot saved to: {out_file.resolve()}")


if __name__ == "__main__":
    print("MZI OPTICAL MATRIX BATCH SIMULATION RUNNER")
    print("==========================================")
    
    # 1. Run 4x4 Type 3 simulation (Ideal components)
    res_ideal = run_batch_simulation(N=4, num_matrices=20, mesh_type="type3", alpha=1.0, epsilon=0.0)
    plot_simulation_histogram(res_ideal, save_path="type3_ideal_4x4_histogram.png")
    
    # 2. Run 4x4 Type 3 simulation with Hardware Imperfections (Paper Fig 5: alpha=0.94, epsilon=0.1)
    res_imperfect = run_batch_simulation(N=4, num_matrices=20, mesh_type="type3", alpha=0.94, epsilon=0.1)
    plot_simulation_histogram(res_imperfect, save_path="type3_imperfect_4x4_histogram.png")
