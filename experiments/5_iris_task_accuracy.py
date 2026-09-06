#!/usr/bin/env python3
"""
Experiment 5: Optical Classification Accuracy vs. Matrix Fidelity (Iris Benchmark)
===================================================================================
1. Trains a real-valued 4x4 linear classifier on the Iris dataset (4 features, 3 classes).
2. Compiles the optical weight matrix onto Type 0 and Type 3 MZI meshes.
3. Sweeps Phase Noise sigma_theta and evaluates:
   - Iris classification accuracy (%) for Type 0 vs. Type 3.
   - Dual-axis tracking of accuracy vs. matrix correlation ("The Accuracy Cliff").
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

# Add src to python path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from photonic_mzi import (
    Type0MZIMesh,
    Type3MZIMesh,
    fit_target_matrix,
    figure_of_merit_corr,
    apply_phase_noise,
)


def run_experiment_5(
    seed: int = 42,
    output_dir: str = "report/Images",
    num_trials: int = 25,
):
    print("=" * 75)
    print("EXPERIMENT 5: OPTICAL CLASSIFICATION ACCURACY VS. MATRIX FIDELITY")
    print(f"Iris Dataset (4 features, 3 classes) | Seed: {seed} | Trials: {num_trials}")
    print("=" * 75)

    rng = np.random.default_rng(seed)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # 1. Prepare Iris Dataset & Train Classifier
    print("\n[1/3] Training linear classifier on Iris dataset...")
    iris = load_iris()
    X, y = iris.data, iris.target
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, random_state=seed, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    clf = LogisticRegression(multi_class="multinomial", solver="lbfgs", max_iter=500, random_state=seed)
    clf.fit(X_train_scaled, y_train)

    base_train_acc = clf.score(X_train_scaled, y_train) * 100.0
    base_test_acc = clf.score(X_test_scaled, y_test) * 100.0
    print(f"   Baseline Electronic Model: Train Acc = {base_train_acc:.1f}%, Test Acc = {base_test_acc:.1f}%")

    # Weights matrix: shape (3, 4) -> pad with 4th zero row to make 4x4
    W_weights = clf.coef_  # (3, 4)
    b_bias = clf.intercept_  # (3,)
    
    T_iris = np.zeros((4, 4))
    T_iris[:3, :4] = W_weights
    # Normalize target matrix to [-0.5, 0.5] range
    T_norm_factor = np.max(np.abs(T_iris))
    T_iris = T_iris / (2.0 * T_norm_factor)

    # 2. Compile onto Type 0 and Type 3 meshes
    print("\n[2/3] Compiling 4x4 classifier matrix onto Type 0 and Type 3 photonic meshes...")
    mesh0 = Type0MZIMesh(4)
    fit_0 = mesh0.fit_target_matrix(T_iris, max_iter=300, n_restarts=8, seed=seed)
    thetas_0 = fit_0["thetas"]
    sigma_svd = fit_0["sigma"]
    print(f"   Type 0 compiled with corr = {fit_0['corr']:.5f}")

    mesh3 = Type3MZIMesh(4)
    fit_3 = fit_target_matrix(T_iris, mesh_type="type3", method="scipy", max_iter=300, n_restarts=8)
    thetas_3 = fit_3["thetas"]
    print(f"   Type 3 compiled with corr = {fit_3['corr']:.5f}")

    # Baseline optical outputs
    M0_base = np.real(mesh0.forward(thetas_0, sigma=sigma_svd))
    M3_base = mesh3.forward(thetas_3)

    # Hardware TIA readout scaling factors
    alpha_0 = float(np.trace(W_weights.T @ M0_base[:3, :4]) / np.sum(M0_base[:3, :4]**2))
    alpha_3 = float(np.trace(W_weights.T @ M3_base[:3, :4]) / np.sum(M3_base[:3, :4]**2))

    def evaluate_classifier_0(M_opt):
        W_eff = alpha_0 * M_opt[:3, :4]
        logits = X_test_scaled @ W_eff.T + b_bias
        preds = np.argmax(logits, axis=1)
        return np.mean(preds == y_test) * 100.0

    def evaluate_classifier_3(M_opt):
        W_eff = alpha_3 * M_opt[:3, :4]
        logits = X_test_scaled @ W_eff.T + b_bias
        preds = np.argmax(logits, axis=1)
        return np.mean(preds == y_test) * 100.0

    print(f"   Type 0 Baseline Test Accuracy: {evaluate_classifier_0(M0_base):.1f}%")
    print(f"   Type 3 Baseline Test Accuracy: {evaluate_classifier_3(M3_base):.1f}%")

    # =========================================================================
    # Phase Noise Sweep (Accuracy vs. Corr)
    # =========================================================================
    print("\n[3/3] Sweeping Phase Noise (evaluating Accuracy vs Matrix Corr)...")
    sigma_sweep = np.linspace(0.0, 0.25, 11)  # ~0 to 14.3 degrees
    sig_deg = sigma_sweep * 180.0 / np.pi

    corr_t3_mean, acc_t3_mean = [], []
    corr_t0_mean, acc_t0_mean = [], []

    for sig in sigma_sweep:
        c3_trials, a3_trials = [], []
        c0_trials, a0_trials = [], []
        for _ in range(num_trials):
            # Type 3
            noisy_th3 = apply_phase_noise(thetas_3, sig, rng=rng)
            M3 = mesh3.forward(noisy_th3)
            c3_trials.append(figure_of_merit_corr(W_weights, M3[:3, :4]))
            a3_trials.append(evaluate_classifier_3(M3))

            # Type 0
            noisy_th0 = apply_phase_noise(thetas_0, sig, rng=rng)
            M0 = np.real(mesh0.forward(noisy_th0, sigma=sigma_svd))
            c0_trials.append(figure_of_merit_corr(W_weights, M0[:3, :4]))
            a0_trials.append(evaluate_classifier_0(M0))

        corr_t3_mean.append(np.mean(c3_trials))
        acc_t3_mean.append(np.mean(a3_trials))
        corr_t0_mean.append(np.mean(c0_trials))
        acc_t0_mean.append(np.mean(a0_trials))

    # =========================================================================
    # PLOTTING: 2-Panel Figure
    # =========================================================================
    print("\nGenerating Streamlined 2-Panel Figure...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.2), dpi=300)

    # Subplot 1: Task Accuracy vs Phase Noise
    ax1.plot(sig_deg, acc_t3_mean, "o-", color="#1f77b4", lw=2.4, ms=7.5, label="Type 3: Simplified Mesh")
    ax1.plot(sig_deg, acc_t0_mean, "s--", color="#ff7f0e", lw=2.4, ms=7.5, label="Type 0: Coherent SVD")
    ax1.axhline(base_test_acc, color="black", linestyle=":", lw=1.5, label=f"Electronic Baseline ({base_test_acc:.1f}%)")
    ax1.axhline(33.33, color="gray", linestyle="--", lw=1.2, label="Random Guess (33.3%)")
    ax1.set_title(r"(A) Iris Classification Accuracy vs. Phase Noise $\sigma_\theta$", fontsize=12, fontweight="bold", pad=10)
    ax1.set_xlabel(r"Phase Noise Standard Deviation $\sigma_\theta$ (deg)", fontsize=11, labelpad=6)
    ax1.set_ylabel("Classification Accuracy (%)", fontsize=11, labelpad=6)
    ax1.set_ylim(25, 103)
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(loc="lower left", framealpha=0.92, fontsize=10)

    # Subplot 2: Dual Axis: Accuracy and Corr vs Phase Noise (The Accuracy Cliff)
    ax2_r = ax2.twinx()
    l1 = ax2.plot(sig_deg, acc_t3_mean, "o-", color="#1f77b4", lw=2.4, ms=7.5, label="Type 3 Accuracy (%)")
    l2 = ax2_r.plot(sig_deg, corr_t3_mean, "^--", color="#d62728", lw=2.2, ms=7.5, label=r"Type 3 Matrix $\mathrm{corr}(\mathbf{T}, \mathbf{M})$")
    ax2.set_title(r"(B) Accuracy vs. Correlation Tracking (The Accuracy Cliff)", fontsize=12, fontweight="bold", pad=10)
    ax2.set_xlabel(r"Phase Noise Standard Deviation $\sigma_\theta$ (deg)", fontsize=11, labelpad=6)
    ax2.set_ylabel("Classification Accuracy (%)", color="#1f77b4", fontsize=11, labelpad=6)
    ax2_r.set_ylabel(r"Matrix Correlation $\mathrm{corr}(\mathbf{T}, \mathbf{M})$", color="#d62728", fontsize=11, labelpad=6)
    ax2.tick_params(axis="y", labelcolor="#1f77b4")
    ax2_r.tick_params(axis="y", labelcolor="#d62728")
    ax2.set_ylim(25, 103)
    ax2_r.set_ylim(0.40, 1.02)
    ax2.grid(True, linestyle=":", alpha=0.6)
    lines = l1 + l2
    labels = [l.get_label() for l in lines]
    ax2.legend(lines, labels, loc="lower left", framealpha=0.92, fontsize=10)

    plt.tight_layout()
    fig_file = out_path / "exp5_iris_task_accuracy.png"
    plt.savefig(fig_file, bbox_inches="tight")
    plt.close()
    print(f"\n[+] Experiment 5 complete! Plot saved to: {fig_file.resolve()}")

    return {
        "sig_deg": sig_deg,
        "acc_t3_mean": acc_t3_mean,
        "acc_t0_mean": acc_t0_mean,
        "corr_t3_mean": corr_t3_mean,
        "corr_t0_mean": corr_t0_mean,
        "base_test_acc": base_test_acc,
    }


if __name__ == "__main__":
    run_experiment_5()
