#!/usr/bin/env python3
"""
Demonstration of the Pseudo-Real MZI Matrix Architecture
=========================================================
Reference:
- Ye Tian et al., "Scalable and compact photonic neural chip with low
  learning-capability-loss", Nanophotonics 2022; 11(2): 329-344.
  DOI: 10.1515/nanoph-2021-0521
- Bo Wu et al., "Real-Valued Optical Matrix Computing with Simplified MZI Mesh",
  Intelligent Computing 2023; 2: 0047 (Ref. [19] & Table 1).

Theory:
- An arbitrary real-valued transformation matrix T in R^{N x N} is realized
  by taking the real part of an N x N complex unitary matrix U:
      M = Re(U)
- The unitary matrix U is implemented using a Clements rectangular GridUnitary mesh
  with optical depth N and exactly N^2 phase shifters:
      * N(N-1)/2 MZIs x 2 phase shifters (theta, phi) = N(N-1)
      * N output waveguide phase shifters (gamma_1, ..., gamma_N)
      * Total = N(N-1) + N = N^2 phase shifters.
- For a real optical input vector x in R^N, the transmitted optical field is
  E_out = U x. Coherent homodyne detection with an in-phase reference carrier
  extracts the real part:
      y = Re(E_out) = Re(U x) = Re(U) x = M x
"""

import sys
import time
from pathlib import Path
import numpy as np

# Ensure src is in python path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from photonic_mzi import (
    PseudoRealMZIMesh,
    Type0MZIMesh,
    Type3MZIMesh,
    fit_target_matrix,
    figure_of_merit_corr,
)


def main():
    print("=" * 78)
    print("PSEUDO-REAL MZI MATRIX COMPUTING DEMO (Tian et al. 2022 / Wu et al. Ref [19])")
    print("=" * 78)

    N = 4
    print(f"\n1. Initializing 4x4 Mesh Architectures (N = {N})...\n")

    # Instantiate the three Pseudo-Real topologies from Tian et al. 2022
    grid_mesh = PseudoRealMZIMesh(N, topology="grid")
    pgrid_mesh = PseudoRealMZIMesh(N, topology="p-grid")
    fft_mesh = PseudoRealMZIMesh(N, topology="fft")

    print(f"Topologies defined in Tian et al. 2022:")
    print(f"  1. GridUnitary  (Fig. 1e): Depth = {grid_mesh.depth} (N), MZIs = {grid_mesh.num_mzis}, Params = {grid_mesh.num_params}")
    print(f"  2. P-GridUnitary(Fig. 1f): Depth = {pgrid_mesh.depth} (N-1), MZIs = {pgrid_mesh.num_mzis}, Params = {pgrid_mesh.num_params}")
    print(f"  3. FFTUnitary   (Fig. 1g): Depth = {fft_mesh.depth} (log2 N), MZIs = {fft_mesh.num_mzis}, Params = {fft_mesh.num_params}")

    # -------------------------------------------------------------------------
    # 2. Forward pass & Unitarity Verification
    # -------------------------------------------------------------------------
    np.random.seed(42)
    print(f"\n2. Forward Evaluation and Unitarity Check:")
    for name, mesh in [("GridUnitary", grid_mesh), ("P-GridUnitary", pgrid_mesh), ("FFTUnitary", fft_mesh)]:
        p = np.random.uniform(0.0, 2.0 * np.pi, size=mesh.num_params)
        U = mesh.forward_unitary(p)
        err = np.linalg.norm(U.conj().T @ U - np.eye(N))
        M = mesh.forward(p)
        print(f"  - {name:<14} | Unitarity error ||U^H U - I||: {err:.2e} | Dynamic bounds: [{M.min():.3f}, {M.max():.3f}]")

    # -------------------------------------------------------------------------
    # 3. Fitting an arbitrary target real-valued matrix T across all 3 topologies
    # -------------------------------------------------------------------------
    print("\n" + "=" * 78)
    print("3. TARGET MATRIX COMPILATION ACROSS TOPOLOGIES (Tian et al. 2022)")
    print("=" * 78)

    rng = np.random.default_rng(42)
    T_target = rng.uniform(-0.5, 0.5, size=(N, N))
    print("\nTarget Real Matrix T (4x4):")
    for row in T_target:
        print("  " + " ".join(f"{v:7.4f}" for v in row))

    print("\nOptimizing phase shifters (Multi-start L-BFGS-B)...")
    for name, top_str, mesh in [
        ("GridUnitary (Universal)", "gridunitary", grid_mesh),
        ("P-GridUnitary (Pruned)", "pgridunitary", pgrid_mesh),
        ("FFTUnitary (Butterfly)", "fftunitary", fft_mesh),
    ]:
        t0 = time.time()
        fit_res = mesh.fit_target_matrix(T_target, max_iter=250, n_restarts=6, seed=42)
        elapsed = time.time() - t0
        print(f"  * {name:<26}: Depth={mesh.depth}, MZIs={mesh.num_mzis}, Params={mesh.num_params} -> corr={fit_res['corr']:.5f} ({elapsed:.2f}s)")

    # -------------------------------------------------------------------------
    # 4. Architectural Comparison Table (Wu et al. Table 1 & Tian et al. 2022)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 82)
    print("4. ARCHITECTURAL COMPARISON: COHERENT VS INCOHERENT MZI MESHES")
    print("=" * 82)
    print(f"{'Architecture':<24} | {'Depth':<8} | {'MZIs':<10} | {'Phase Shifters':<14} | {'Detection':<16}")
    print("-" * 82)
    print(f"{'Type 0 (SVD Clements)':<24} | {2*N+1:<8} | {N*(N-1):<10} | {2*N**2:<14} | {'Coherent (I/Q)':<16}")
    print(f"{'Pseudo-Real (Grid)':<24} | {N:<8} | {N*(N-1)//2:<10} | {N**2:<14} | {'Coherent Re(U)':<16}")
    print(f"{'Pseudo-Real (P-Grid)':<24} | {N-1:<8} | {pgrid_mesh.num_mzis:<10} | {pgrid_mesh.num_params:<14} | {'Coherent Re(U)':<16}")
    print(f"{'Pseudo-Real (FFT)':<24} | {int(np.log2(N)):<8} | {(N//2)*int(np.log2(N)):<10} | {fft_mesh.num_params:<14} | {'Coherent Re(U)':<16}")
    print(f"{'Type 3 (Wu et al. 2023)':<24} | {N+1:<8} | {(N*(N+1))//2:<10} | {N**2:<14} | {'Incoherent (BPD)':<16}")
    print("=" * 82)

    print("\nKey Insights from Tian et al. (2022) and Wu et al. (2023):")
    print("  * GridUnitary (Clements): universal over U(N), reaching corr > 0.99 with depth N.")
    print("  * P-GridUnitary: removes the last stage, depth N-1, preserving high expressivity.")
    print("  * FFTUnitary: butterfly topology with only O(N log2 N) MZIs and depth log2(N),")
    print("    dramatically cutting optical insertion loss and footprint for high radix.")
    print("  * Coherent vs Incoherent:")
    print("    - Coherent (Pseudo-Real / Type 0): shallower depth, but requires strict LO phase stability.")
    print("    - Incoherent (Type 3): slightly deeper (+1 stage), but 100% immune to laser phase jitter.")


if __name__ == "__main__":
    main()
