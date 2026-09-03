#!/usr/bin/env python3
"""
Demonstration & Testing Script for Real-Valued Optical Matrix Computing (Wu et al. 2023)
========================================================================================
This script demonstrates the construction of Type 0, Type 1, Type 2, and Type 3 MZI meshes
and fits a target real matrix T using Type 3 simplified mesh optimization (PSO / Gradient).
"""

import numpy as np
import sys
from pathlib import Path

# Add src to python path if not installed
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from photonic_mzi import (
    Type0MZIMesh,
    Type1MZIMesh,
    Type2MZIMesh,
    Type3MZIMesh,
    figure_of_merit_corr,
    fit_target_matrix,
)


def main():
    print("=" * 70)
    print("PHOTONIC MZI MATRIX COMPUTING DEMONSTRATION")
    print("=" * 70)
    
    N = 4
    print(f"\n1. Initializing 4x4 MZI Meshes (N = {N})...")
    
    # -------------------------------------------------------------
    # Type 0: Complex SVD Mesh
    # -------------------------------------------------------------
    type0 = Type0MZIMesh(N)
    th_u, ph_u = np.random.uniform(0, 2*np.pi, N**2), np.random.uniform(0, 2*np.pi, N**2)
    th_v, ph_v = np.random.uniform(0, 2*np.pi, N**2), np.random.uniform(0, 2*np.pi, N**2)
    sig = np.ones(N)
    M_type0 = type0.forward(th_u, ph_u, sig, th_v, ph_v)
    print(f"\n[Type 0] Complex-Valued SVD Mesh:")
    print(f"  - Phase shifters: {type0.num_params} (2N^2)")
    print(f"  - Optical Depth: {2*N + 1} (2N + 1)")
    print(f"  - Output Type: {M_type0.dtype} complex matrix")
    print(f"  - Sample element (0,0): {M_type0[0, 0]:.4f}")

    # -------------------------------------------------------------
    # Type 1: Incoherent Positive Mesh
    # -------------------------------------------------------------
    type1 = Type1MZIMesh(N)
    thetas_type1 = np.random.uniform(0, 2*np.pi, type1.num_params)
    M_type1 = type1.forward(thetas_type1)
    print(f"\n[Type 1] Incoherent Positive-Valued Mesh:")
    print(f"  - Phase shifters: {type1.num_params} (N^2)")
    print(f"  - Optical Depth: {2*N + 1} (2N + 1)")
    print(f"  - Min value: {M_type1.min():.4f} (strictly >= 0)")

    # -------------------------------------------------------------
    # Type 2: Incoherent Real-Valued Mesh (Subtractive)
    # -------------------------------------------------------------
    type2 = Type2MZIMesh(N)
    thetas_type2 = np.random.uniform(0, 2*np.pi, type2.num_params)
    M_type2 = type2.forward(thetas_type2)
    print(f"\n[Type 2] Incoherent Real-Valued Mesh (Extra Path Subtraction):")
    print(f"  - Phase shifters: {type2.num_params} (N^2)")
    print(f"  - Optical Depth: {2*N + 1} (2N + 1)")
    print(f"  - Range of values: [{M_type2.min():.4f}, {M_type2.max():.4f}] (supports negative values)")

    # -------------------------------------------------------------
    # Type 3: Proposed Simplified Incoherent Real Mesh
    # -------------------------------------------------------------
    type3 = Type3MZIMesh(N)
    thetas_type3 = np.random.uniform(0, 2*np.pi, type3.num_params)
    M_type3 = type3.forward(thetas_type3)
    print(f"\n[Type 3] Proposed Simplified Incoherent Real Mesh:")
    print(f"  - Phase shifters: {type3.num_params} (N^2)")
    print(f"  - Optical Depth: {type3.depth} (N + 1)  <-- Halved!")
    print(f"  - Scale: ({N+1})x({N+1}) unitary mesh with 1 extra reference port")
    print(f"  - Range of values: [{M_type3.min():.4f}, {M_type3.max():.4f}]")

    # -------------------------------------------------------------
    # Optimization Demo: Fit a target 4x4 matrix T using Type 3
    # -------------------------------------------------------------
    print("\n" + "=" * 70)
    print("2. Fitting a Target Real Matrix T using Type 3 Mesh Optimization...")
    print("=" * 70)
    
    np.random.seed(123)
    T_target = np.random.uniform(-0.5, 0.5, size=(N, N))
    print("\nTarget Matrix T:")
    print(np.round(T_target, 3))
    
    print("\nOptimizing phase shifters (SciPy L-BFGS-B)...")
    res = fit_target_matrix(T_target, mesh_type="type3", method="scipy", max_iter=250)
    
    print("\nOptimized Type 3 Matrix M_actual:")
    print(np.round(res["M_actual"], 3))
    print(f"\nFinal Figure of Merit corr(T, M): {res['corr']:.5f} (Ideal = 1.0)")
    
    print("\nRunning Particle Swarm Optimization (PSO)...")
    res_pso = fit_target_matrix(T_target, mesh_type="type3", method="pso", max_iter=150)
    print(f"PSO Final Figure of Merit corr(T, M): {res_pso['corr']:.5f}")
    
    print("\n" + "=" * 70)
    print("DEMO COMPLETED SUCCESSFULLY!")
    print("=" * 70)


if __name__ == "__main__":
    main()
