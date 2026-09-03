#!/usr/bin/env python3
"""
Interactive Testing Script for MZI Real-Valued Optical Matrix Computing
========================================================================
Run this script to test different matrix types (Type 0, 1, 2, 3), custom sizes N,
hardware imperfections (loss alpha, imbalance epsilon), and target matrix fitting.
"""

import sys
import numpy as np
from pathlib import Path

# Ensure src is in python path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from photonic_mzi import (
    single_mzi_matrix,
    dual_mzi_matrix,
    Type0MZIMesh,
    Type1MZIMesh,
    Type2MZIMesh,
    Type3MZIMesh,
    figure_of_merit_corr,
    fit_target_matrix,
)


def run_single_unit_test():
    print("\n--- TEST 1: SINGLE MZI UNIT TRANSFER MATRIX ---")
    theta = float(input("Enter phase shift theta in radians (e.g. 1.57 for pi/2) [default=1.5708]: ") or "1.5708")
    alpha = float(input("Enter power transmission alpha (0 < alpha <= 1) [default=1.0]: ") or "1.0")
    epsilon = float(input("Enter coupler imbalance epsilon (-0.5 to 0.5) [default=0.0]: ") or "0.0")
    
    mzi_2x2 = single_mzi_matrix(theta, alpha=alpha, epsilon=epsilon)
    print("\n2x2 Transfer Matrix MZI:")
    print(np.round(mzi_2x2, 4))
    print("Intensity transmission matrix (|M|^2):")
    print(np.round(np.abs(mzi_2x2)**2, 4))


def run_mesh_forward_test():
    print("\n--- TEST 2: FORWARD PROPAGATION THROUGH TYPES 0, 1, 2, 3 ---")
    N = int(input("Enter matrix size N (e.g. 4, 8) [default=4]: ") or "4")
    alpha = float(input("Enter hardware insertion loss alpha (e.g. 0.94 for paper value) [default=1.0]: ") or "1.0")
    epsilon = float(input("Enter coupler imbalance epsilon (e.g. 0.1 for paper value) [default=0.0]: ") or "0.0")
    
    print(f"\nInitializing meshes of size N={N}...")
    t0 = Type0MZIMesh(N, alpha=alpha, epsilon=epsilon)
    t1 = Type1MZIMesh(N, alpha=alpha, epsilon=epsilon)
    t2 = Type2MZIMesh(N, alpha=alpha, epsilon=epsilon)
    t3 = Type3MZIMesh(N, alpha=alpha, epsilon=epsilon)
    
    # Generate random phases
    np.random.seed(42)
    p0_u_th = np.random.uniform(0, 2*np.pi, t0.num_params // 2)
    p0_u_ph = np.random.uniform(0, 2*np.pi, t0.num_params // 2)
    p0_v_th = np.random.uniform(0, 2*np.pi, t0.num_params // 2)
    p0_v_ph = np.random.uniform(0, 2*np.pi, t0.num_params // 2)
    
    p1 = np.random.uniform(0, 2*np.pi, t1.num_params)
    p2 = np.random.uniform(0, 2*np.pi, t2.num_params)
    p3 = np.random.uniform(0, 2*np.pi, t3.num_params)
    
    M0 = t0.forward(p0_u_th, p0_u_ph, np.ones(N), p0_v_th, p0_v_ph)
    M1 = t1.forward(p1)
    M2 = t2.forward(p2)
    M3 = t3.forward(p3)
    
    print(f"\n[Type 0 Complex SVD]   Phase Shifters: {t0.num_params}, Depth: {2*N+1}, Type: {M0.dtype}")
    print(f"[Type 1 Positive Real] Phase Shifters: {t1.num_params}, Depth: {2*N+1}, Min: {M1.min():.4f}, Max: {M1.max():.4f}")
    print(f"[Type 2 Subtractive]   Phase Shifters: {t2.num_params}, Depth: {2*N+1}, Min: {M2.min():.4f}, Max: {M2.max():.4f}")
    print(f"[Type 3 Simplified]    Phase Shifters: {t3.num_params}, Depth: {t3.depth} (HALVED!), Min: {M3.min():.4f}, Max: {M3.max():.4f}")
    
    print("\nSample 4x4 Output Matrix M3 (Type 3 Proposed):")
    print(np.round(M3[:min(N, 4), :min(N, 4)], 4))


def run_target_fitting_test():
    print("\n--- TEST 3: TARGET MATRIX FITTING & OPTIMIZATION (TYPE 3) ---")
    N = int(input("Enter matrix size N to fit (e.g. 4) [default=4]: ") or "4")
    max_iter = int(input("Enter max optimization iterations [default=200]: ") or "200")
    
    np.random.seed(100)
    T = np.random.uniform(-0.5, 0.5, size=(N, N))
    print("\nTarget Matrix T:")
    print(np.round(T, 3))
    
    print("\nOptimizing Type 3 mesh to fit T using SciPy (L-BFGS-B)...")
    res = fit_target_matrix(T, mesh_type="type3", method="scipy", max_iter=max_iter)
    
    print("\nActual Obtained Matrix M_type3:")
    print(np.round(res["M_actual"], 3))
    
    print(f"\nFigure of Merit corr(T, M): {res['corr']:.5f} (Target is 1.0)")
    error_matrix = np.abs(T - res["M_actual"])
    print("Mean absolute error per element:", np.mean(error_matrix))


def main():
    while True:
        print("\n" + "="*60)
        print("MZI OPTICAL MATRIX COMPUTING - INTERACTIVE TEST BENCH")
        print("="*60)
        print("1. Test single 2x2 MZI unit (phase, loss, imbalance)")
        print("2. Test forward propagation (Types 0, 1, 2, 3)")
        print("3. Test target matrix fitting / optimization (Type 3)")
        print("4. Run full pytest suite")
        print("5. Exit")
        
        choice = input("\nSelect test [1-5]: ").strip()
        if choice == "1":
            run_single_unit_test()
        elif choice == "2":
            run_mesh_forward_test()
        elif choice == "3":
            run_target_fitting_test()
        elif choice == "4":
            import subprocess
            subprocess.run([sys.executable, "-m", "pytest", "tests/", "-v"])
        elif choice == "5":
            print("Exiting test bench.")
            break
        else:
            print("Invalid option. Please enter 1-5.")


if __name__ == "__main__":
    main()
