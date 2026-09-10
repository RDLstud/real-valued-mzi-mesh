#!/usr/bin/env python3
"""
Experiment 4 / 5: Optical Classification Accuracy vs. Matrix Fidelity (Iris Benchmark)
========================================================================================
Benchmarking the "Big Three" architectures:
1. Type 0: Coherent SVD Mesh (32 phases, 2N+1 depth)
2. Type 3: Incoherent Differential Real-Valued Mesh (16 phases, N+1 depth)
3. FFT Pseudo-Real: Coherent Butterfly Mesh (20 phases, 2*L*log2(N) depth, L=2)

Panels:
- (A) Iris Test Classification Accuracy (%) vs. Phase Noise sigma_theta (0 to 14.3 deg)
      comparing Type 0, Type 3, and FFT Pseudo-Real against Electronic Baseline (91.1%)
      and Random Chance (33.3%).
- (B) The "Accuracy Cliff": Dual-axis tracking of Classification Accuracy (%) vs.
      Matrix Correlation corr(T, M) across all three architectures.
"""

import sys
import time
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from scipy.optimize import minimize

# Add src to python path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from photonic_mzi import (
    Type0MZIMesh,
    Type3MZIMesh,
    PseudoRealMZIMesh,
    apply_phase_noise,
)

COLORS = {
    "Type 0": "#1f77b4",          # Blue
    "Type 3": "#2ca02c",          # Green
    "FFT Pseudo-Real": "#d62728", # Red
}

MARKERS = {
    "Type 0": "o",
    "Type 3": "s",
    "FFT Pseudo-Real": "^",
}

LINESTYLES = {
    "Type 0": "-",
    "Type 3": "-",
    "FFT Pseudo-Real": "-.",
}


def rect_corr(T: np.ndarray, M: np.ndarray) -> float:
    """
    Computes generalized cosine correlation for rectangular matrices (Equation 3):
    corr(T, M) = [ sum_i cos(T_xi, M_xi) + sum_j cos(T_yj, M_yj) ] / (R + C)
    """
    R, C = T.shape
    row_dots = np.sum(T * M, axis=1)
    row_denom = np.linalg.norm(T, axis=1) * np.linalg.norm(M, axis=1)
    row_sims = np.where(row_denom > 1e-12, row_dots / np.maximum(row_denom, 1e-12), 0.0)

    col_dots = np.sum(T * M, axis=0)
    col_denom = np.linalg.norm(T, axis=0) * np.linalg.norm(M, axis=0)
    col_sims = np.where(col_denom > 1e-12, col_dots / np.maximum(col_denom, 1e-12), 0.0)

    return float((np.sum(row_sims) + np.sum(col_sims)) / (R + C))


def run_experiment_iris(
    seed: int = 42,
    num_trials: int = 35,
    recompute: bool = False,
):
    print("=" * 75)
    print("EXPERIMENT 4/5: OPTICAL CLASSIFICATION ACCURACY VS. MATRIX FIDELITY")
    print(f"Iris Dataset (4 features, 3 classes) | Seed: {seed} | Trials: {num_trials}")
    print("Meshes: Type 0, Type 3, FFT Pseudo-Real (Stacked L=2)")
    print("=" * 75)

    repo_root = Path(__file__).resolve().parent.parent
    cache_dir = Path(__file__).resolve().parent / "data"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / "exp5_iris_data.npz"

    rep_dir = repo_root / "report/Images"
    pres_dir = repo_root / "presentation/images"
    rep_dir.mkdir(parents=True, exist_ok=True)
    pres_dir.mkdir(parents=True, exist_ok=True)

    if cache_file.exists() and not recompute:
        print(f"[+] Loading cached Iris benchmark data from: {cache_file}")
        data = np.load(cache_file)
        sig_deg = data["sig_deg"]
        acc_t0_mean = data["acc_t0_mean"]
        acc_t3_mean = data["acc_t3_mean"]
        acc_fft_mean = data["acc_fft_mean"]
        corr_t0_mean = data["corr_t0_mean"]
        corr_t3_mean = data["corr_t3_mean"]
        corr_fft_mean = data["corr_fft_mean"]
        base_test_acc = float(data["base_test_acc"])
    else:
        rng = np.random.default_rng(seed)

        # 1. Prepare Iris Dataset & Train Electronic Baseline Classifier
        print("\n[1/3] Training linear classifier on Iris dataset...")
        iris = load_iris()
        X, y = iris.data, iris.target
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.30, random_state=seed, stratify=y
        )

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        clf = LogisticRegression(solver="lbfgs", max_iter=500, random_state=seed)
        clf.fit(X_train_scaled, y_train)

        base_train_acc = clf.score(X_train_scaled, y_train) * 100.0
        base_test_acc = clf.score(X_test_scaled, y_test) * 100.0
        print(f"   Baseline Electronic Model: Train Acc = {base_train_acc:.1f}%, Test Acc = {base_test_acc:.1f}%")

        W_weights = clf.coef_  # (3, 4)
        b_bias = clf.intercept_  # (3,)

        # Embed 3x4 weights into 4x4 matrix normalized to [-0.5, 0.5]
        T_iris = np.zeros((4, 4))
        T_iris[:3, :4] = W_weights
        T_norm_factor = np.max(np.abs(T_iris))
        T_iris = T_iris / (2.0 * T_norm_factor)

        # 2. Compile onto Type 0, Type 3, and FFT Pseudo-Real meshes
        print("\n[2/3] Compiling classifier matrix onto photonic meshes...")

        # (A) Type 0
        t0_start = time.perf_counter()
        mesh0 = Type0MZIMesh(4)
        fit_0 = mesh0.fit_target_matrix(T_iris, max_iter=300, n_restarts=8, seed=seed)
        thetas_0 = fit_0["thetas"]
        sigma_svd = fit_0["sigma"]
        M0_base = np.real(mesh0.forward(thetas_0, sigma=sigma_svd))[:3, :4]
        corr0_base = rect_corr(W_weights, M0_base)
        print(f"   Type 0 compiled in {time.perf_counter() - t0_start:.2f}s | corr = {corr0_base:.5f}")

        # (B) Type 3
        t3_start = time.perf_counter()
        mesh3 = Type3MZIMesh(4)
        def obj_t3(p):
            M = mesh3.forward(p)
            return (1.0 - rect_corr(W_weights, M[:3, :4])) + 25.0 * max(0.0, 0.15 - np.linalg.norm(M))**2

        best_c3, thetas_3 = -1.0, None
        for r in range(12):
            p0 = rng.uniform(0.0, 2.0 * np.pi, size=mesh3.num_params)
            res = minimize(obj_t3, p0, bounds=[(0.0, 2.0 * np.pi)] * mesh3.num_params, method="L-BFGS-B")
            c = rect_corr(W_weights, mesh3.forward(res.x)[:3, :4])
            if c > best_c3:
                best_c3, thetas_3 = c, res.x
        M3_base = mesh3.forward(thetas_3)[:3, :4]
        print(f"   Type 3 compiled in {time.perf_counter() - t3_start:.2f}s | corr = {best_c3:.5f}")

        # (C) FFT Pseudo-Real (Stacked L=2)
        tff_start = time.perf_counter()
        mesh_fft = PseudoRealMZIMesh(4, topology="stacked-fft", num_stacks=2)
        def obj_fft(p):
            return 1.0 - rect_corr(W_weights, mesh_fft.forward(p)[:3, :4])

        best_cff, thetas_fft = -1.0, None
        for r in range(12):
            p0 = rng.uniform(0.0, 2.0 * np.pi, size=mesh_fft.num_params)
            res = minimize(obj_fft, p0, bounds=[(0.0, 2.0 * np.pi)] * mesh_fft.num_params, method="L-BFGS-B")
            c = rect_corr(W_weights, mesh_fft.forward(res.x)[:3, :4])
            if c > best_cff:
                best_cff, thetas_fft = c, res.x
        Mff_base = mesh_fft.forward(thetas_fft)[:3, :4]
        print(f"   FFT Pseudo-Real compiled in {time.perf_counter() - tff_start:.2f}s | corr = {best_cff:.5f}")

        # Hardware TIA readout scaling factors
        alpha_0 = float(np.trace(W_weights.T @ M0_base) / np.sum(M0_base**2))
        alpha_3 = float(np.trace(W_weights.T @ M3_base) / np.sum(M3_base**2))
        alpha_ff = float(np.trace(W_weights.T @ Mff_base) / np.sum(Mff_base**2))

        def evaluate_classifier(M_sub, alpha):
            W_eff = alpha * M_sub
            logits = X_test_scaled @ W_eff.T + b_bias
            preds = np.argmax(logits, axis=1)
            return np.mean(preds == y_test) * 100.0

        print(f"   Type 0 Baseline Test Accuracy:      {evaluate_classifier(M0_base, alpha_0):.1f}%")
        print(f"   Type 3 Baseline Test Accuracy:      {evaluate_classifier(M3_base, alpha_3):.1f}%")
        print(f"   FFT Pseudo-Real Baseline Accuracy:  {evaluate_classifier(Mff_base, alpha_ff):.1f}%")

        # 3. Phase Noise Sweep (Accuracy vs. Matrix Corr)
        print(f"\n[3/3] Sweeping Phase Noise across {num_trials} Monte Carlo trials per step...")
        sigma_sweep = np.linspace(0.0, 0.25, 11)  # ~0 to 14.3 degrees
        sig_deg = sigma_sweep * 180.0 / np.pi

        acc_t0_mean, acc_t3_mean, acc_fft_mean = [], [], []
        corr_t0_mean, corr_t3_mean, corr_fft_mean = [], [], []

        for sig in sigma_sweep:
            a0_trials, a3_trials, aff_trials = [], [], []
            c0_trials, c3_trials, cff_trials = [], [], []
            for _ in range(num_trials):
                # Type 0
                noisy_th0 = apply_phase_noise(thetas_0, sig, rng=rng)
                M0_n = np.real(mesh0.forward(noisy_th0, sigma=sigma_svd))[:3, :4]
                a0_trials.append(evaluate_classifier(M0_n, alpha_0))
                c0_trials.append(rect_corr(W_weights, M0_n))

                # Type 3
                noisy_th3 = apply_phase_noise(thetas_3, sig, rng=rng)
                M3_n = mesh3.forward(noisy_th3)[:3, :4]
                a3_trials.append(evaluate_classifier(M3_n, alpha_3))
                c3_trials.append(rect_corr(W_weights, M3_n))

                # FFT Pseudo-Real
                noisy_thff = apply_phase_noise(thetas_fft, sig, rng=rng)
                Mff_n = mesh_fft.forward(noisy_thff)[:3, :4]
                aff_trials.append(evaluate_classifier(Mff_n, alpha_ff))
                cff_trials.append(rect_corr(W_weights, Mff_n))

            acc_t0_mean.append(float(np.mean(a0_trials)))
            acc_t3_mean.append(float(np.mean(a3_trials)))
            acc_fft_mean.append(float(np.mean(aff_trials)))

            corr_t0_mean.append(float(np.mean(c0_trials)))
            corr_t3_mean.append(float(np.mean(c3_trials)))
            corr_fft_mean.append(float(np.mean(cff_trials)))

        np.savez(
            cache_file,
            sig_deg=sig_deg,
            acc_t0_mean=np.array(acc_t0_mean),
            acc_t3_mean=np.array(acc_t3_mean),
            acc_fft_mean=np.array(acc_fft_mean),
            corr_t0_mean=np.array(corr_t0_mean),
            corr_t3_mean=np.array(corr_t3_mean),
            corr_fft_mean=np.array(corr_fft_mean),
            base_test_acc=base_test_acc,
        )
        print(f"[+] Saved computed data to: {cache_file}")

    # 4. PLOTTING:
    # -------------------------------------------------------------------------
    # 1. HORIZONTAL LAYOUT (1x2) FOR REPORT
    # -------------------------------------------------------------------------
    fig_h, (ax1_h, ax2_h) = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=300)

    # Subplot 1: Task Accuracy vs Phase Noise
    ax1_h.plot(sig_deg, acc_t0_mean, MARKERS["Type 0"] + LINESTYLES["Type 0"], color=COLORS["Type 0"],
               lw=2.2, ms=7.0, markeredgewidth=1.0, markeredgecolor="white", label="Type 0")
    ax1_h.plot(sig_deg, acc_t3_mean, MARKERS["Type 3"] + LINESTYLES["Type 3"], color=COLORS["Type 3"],
               lw=2.2, ms=7.0, markeredgewidth=1.0, markeredgecolor="white", label="Type 3")
    ax1_h.plot(sig_deg, acc_fft_mean, MARKERS["FFT Pseudo-Real"] + LINESTYLES["FFT Pseudo-Real"], color=COLORS["FFT Pseudo-Real"],
               lw=2.0, ms=7.0, markeredgewidth=1.0, markeredgecolor="white", label="FFT Pseudo-Real")
    ax1_h.set_title(r"$\mathbf{(A)}$ Classification Accuracy vs. Phase Noise", fontsize=11.5, fontweight="bold", pad=10)
    ax1_h.set_xlabel("Phase Noise (deg)", fontsize=10.5, labelpad=6)
    ax1_h.set_ylabel("Classification Accuracy (%)", fontsize=10.5, labelpad=6)
    ax1_h.set_ylim(25, 103)
    ax1_h.grid(True, linestyle="--", alpha=0.45)
    ax1_h.legend(loc="lower left", framealpha=0.92, fontsize=9.5, edgecolor="#cccccc")

    # Subplot 2: Dual Axis: Accuracy and Corr vs Phase Noise
    ax2_h_r = ax2_h.twinx()
    l1_h = ax2_h.plot(sig_deg, acc_t0_mean, MARKERS["Type 0"] + "-", color=COLORS["Type 0"],
                      lw=2.0, ms=6.0, markeredgewidth=1.0, markeredgecolor="white", label="Type 0 (Acc)")
    l2_h = ax2_h_r.plot(sig_deg, corr_t0_mean, MARKERS["Type 0"] + "--", color=COLORS["Type 0"],
                        lw=1.6, ms=5.5, markerfacecolor="none", label="Type 0 (Corr)")

    l3_h = ax2_h.plot(sig_deg, acc_t3_mean, MARKERS["Type 3"] + "-", color=COLORS["Type 3"],
                      lw=2.0, ms=6.0, markeredgewidth=1.0, markeredgecolor="white", label="Type 3 (Acc)")
    l4_h = ax2_h_r.plot(sig_deg, corr_t3_mean, MARKERS["Type 3"] + "--", color=COLORS["Type 3"],
                        lw=1.6, ms=5.5, markerfacecolor="none", label="Type 3 (Corr)")

    l5_h = ax2_h.plot(sig_deg, acc_fft_mean, MARKERS["FFT Pseudo-Real"] + "-.", color=COLORS["FFT Pseudo-Real"],
                      lw=2.0, ms=6.0, markeredgewidth=1.0, markeredgecolor="white", label="FFT Pseudo-Real (Acc)")
    l6_h = ax2_h_r.plot(sig_deg, corr_fft_mean, MARKERS["FFT Pseudo-Real"] + ":", color=COLORS["FFT Pseudo-Real"],
                        lw=1.6, ms=5.5, markerfacecolor="none", label="FFT Pseudo-Real (Corr)")

    ax2_h.set_title(r"$\mathbf{(B)}$ Accuracy vs. Correlation Tracking", fontsize=11.5, fontweight="bold", pad=10)
    ax2_h.set_xlabel("Phase Noise (deg)", fontsize=10.5, labelpad=6)
    ax2_h.set_ylabel("Classification Accuracy (%)", fontsize=10.5, labelpad=6)
    ax2_h_r.set_ylabel(r"Matrix Correlation $\mathrm{corr}(\mathbf{T}, \mathbf{M})$", fontsize=10.5, labelpad=6)
    ax2_h.set_ylim(25, 103)
    ax2_h_r.set_ylim(0.30, 1.05)
    ax2_h.grid(True, linestyle="--", alpha=0.45)

    lines_h = [l1_h[0], l3_h[0], l5_h[0], l2_h[0], l4_h[0], l6_h[0]]
    labels_h = [l.get_label() for l in lines_h]
    ax2_h.legend(lines_h, labels_h, loc="lower left", framealpha=0.92, fontsize=8.5, ncol=2, edgecolor="#cccccc")

    plt.tight_layout()
    rep_file = rep_dir / "exp5_iris_task_accuracy.png"
    fig_h.savefig(rep_file, bbox_inches="tight")
    alt_file = rep_dir / "exp4_iris_classification.png"
    fig_h.savefig(alt_file, bbox_inches="tight")
    plt.close(fig_h)
    print(f"[+] Saved horizontal report plots: {rep_file}")

    # -------------------------------------------------------------------------
    # 2. VERTICAL LAYOUT (2x1) FOR PRESENTATION
    # -------------------------------------------------------------------------
    fig_v, (ax1_v, ax2_v) = plt.subplots(2, 1, figsize=(5.8, 8.5), dpi=300)

    # Subplot 1: Task Accuracy vs Phase Noise
    ax1_v.plot(sig_deg, acc_t0_mean, MARKERS["Type 0"] + LINESTYLES["Type 0"], color=COLORS["Type 0"],
               lw=2.2, ms=6.5, markeredgewidth=1.0, markeredgecolor="white", label="Type 0")
    ax1_v.plot(sig_deg, acc_t3_mean, MARKERS["Type 3"] + LINESTYLES["Type 3"], color=COLORS["Type 3"],
               lw=2.2, ms=6.5, markeredgewidth=1.0, markeredgecolor="white", label="Type 3")
    ax1_v.plot(sig_deg, acc_fft_mean, MARKERS["FFT Pseudo-Real"] + LINESTYLES["FFT Pseudo-Real"], color=COLORS["FFT Pseudo-Real"],
               lw=2.0, ms=6.5, markeredgewidth=1.0, markeredgecolor="white", label="FFT Pseudo-Real")
    ax1_v.set_title(r"$\mathbf{(A)}$ Classification Accuracy vs. Phase Noise", fontsize=11, fontweight="bold", pad=8)
    ax1_v.set_xlabel("Phase Noise (deg)", fontsize=10, labelpad=5)
    ax1_v.set_ylabel("Classification Accuracy (%)", fontsize=10, labelpad=5)
    ax1_v.set_ylim(25, 103)
    ax1_v.grid(True, linestyle="--", alpha=0.45)
    ax1_v.legend(loc="lower left", framealpha=0.92, fontsize=8.5, edgecolor="#cccccc")

    # Subplot 2: Dual Axis: Accuracy and Corr vs Phase Noise
    ax2_v_r = ax2_v.twinx()
    l1_v = ax2_v.plot(sig_deg, acc_t0_mean, MARKERS["Type 0"] + "-", color=COLORS["Type 0"],
                      lw=2.0, ms=5.5, markeredgewidth=1.0, markeredgecolor="white", label="Type 0 (Acc)")
    l2_v = ax2_v_r.plot(sig_deg, corr_t0_mean, MARKERS["Type 0"] + "--", color=COLORS["Type 0"],
                        lw=1.6, ms=5.0, markerfacecolor="none", label="Type 0 (Corr)")

    l3_v = ax2_v.plot(sig_deg, acc_t3_mean, MARKERS["Type 3"] + "-", color=COLORS["Type 3"],
                      lw=2.0, ms=5.5, markeredgewidth=1.0, markeredgecolor="white", label="Type 3 (Acc)")
    l4_v = ax2_v_r.plot(sig_deg, corr_t3_mean, MARKERS["Type 3"] + "--", color=COLORS["Type 3"],
                        lw=1.6, ms=5.0, markerfacecolor="none", label="Type 3 (Corr)")

    l5_v = ax2_v.plot(sig_deg, acc_fft_mean, MARKERS["FFT Pseudo-Real"] + "-.", color=COLORS["FFT Pseudo-Real"],
                      lw=2.0, ms=5.5, markeredgewidth=1.0, markeredgecolor="white", label="FFT Pseudo-Real (Acc)")
    l6_v = ax2_v_r.plot(sig_deg, corr_fft_mean, MARKERS["FFT Pseudo-Real"] + ":", color=COLORS["FFT Pseudo-Real"],
                        lw=1.6, ms=5.0, markerfacecolor="none", label="FFT Pseudo-Real (Corr)")

    ax2_v.set_title(r"$\mathbf{(B)}$ Accuracy vs. Correlation Tracking", fontsize=11, fontweight="bold", pad=8)
    ax2_v.set_xlabel("Phase Noise (deg)", fontsize=10, labelpad=5)
    ax2_v.set_ylabel("Classification Accuracy (%)", fontsize=10, labelpad=5)
    ax2_v_r.set_ylabel(r"Matrix Correlation $\mathrm{corr}(\mathbf{T}, \mathbf{M})$", fontsize=10, labelpad=5)
    ax2_v.set_ylim(25, 103)
    ax2_v_r.set_ylim(0.30, 1.05)
    ax2_v.grid(True, linestyle="--", alpha=0.45)

    lines_v = [l1_v[0], l3_v[0], l5_v[0], l2_v[0], l4_v[0], l6_v[0]]
    labels_v = [l.get_label() for l in lines_v]
    ax2_v.legend(lines_v, labels_v, loc="lower left", framealpha=0.92, fontsize=7.8, ncol=2, edgecolor="#cccccc")

    plt.tight_layout()
    pres_file = pres_dir / "exp5_iris_task_accuracy.png"
    fig_v.savefig(pres_file, bbox_inches="tight")
    plt.close(fig_v)
    print(f"[+] Saved vertical presentation plot: {pres_file}")

    return {
        "sig_deg": sig_deg,
        "acc_t0": acc_t0_mean,
        "acc_t3": acc_t3_mean,
        "acc_fft": acc_fft_mean,
        "corr_t0": corr_t0_mean,
        "corr_t3": corr_t3_mean,
        "corr_fft": corr_fft_mean,
        "base_test_acc": base_test_acc,
    }


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Experiment 5: Fisher Iris Task Accuracy")
    parser.add_argument("--recompute", action="store_true", help="Force recomputation ignoring cache")
    parser.add_argument("--trials", type=int, default=35, help="Number of MC noise trials")
    args = parser.parse_args()

    run_experiment_iris(num_trials=args.trials, recompute=args.recompute)
