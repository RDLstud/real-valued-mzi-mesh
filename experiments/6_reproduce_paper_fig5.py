#!/usr/bin/env python3
"""
Experiment: Reproduction of Fig. 5 from Wu et al. (Intelligent Computing 2023)
=============================================================================
Title: "Real-Valued Optical Matrix Computing with Simplified MZI Mesh"
Reference: Bo Wu et al., Intelligent Computing, Vol. 2, Article 0047 (2023).

Panels:
- (A) Histogram of optimized corr with type 3 simplified 4x4 MZI matrix for
      1,000 arbitrary real target matrices, considering the imperfection of the MZI unit
      (epsilon = 0.1, alpha = 0.94). Mean(corr) = 0.99981.
- (B) Best confusion matrix of the training dataset considering MZI unit
      imperfection parameters: epsilon = 0.1, alpha = 0.94. Minimum loss: 0.064.
- (C) Best confusion matrix of the training dataset considering MZI unit
      imperfection parameters: epsilon = 0.2, alpha = 0.89. Minimum loss: 0.09.
"""

import sys
import time
import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from concurrent.futures import ProcessPoolExecutor
from scipy.optimize import minimize
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import confusion_matrix

# Add src to python path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from photonic_mzi import figure_of_merit_corr

# -----------------------------------------------------------------------------
# Fast Analytical Forward Propagation for 4x4 Type 3 Mesh with Imperfections
# -----------------------------------------------------------------------------
def get_fast_type3_evaluator(alpha: float, epsilon: float):
    t = np.sqrt((1.0 - epsilon) / 2.0)
    k = np.sqrt((1.0 + epsilon) / 2.0)
    sq_a = np.sqrt(alpha)
    t2 = t * t
    k2 = k * k
    tk = t * k
    itk = 1j * tk

    def forward(thetas: np.ndarray) -> np.ndarray:
        M = np.eye(5, dtype=complex)
        idx = 0
        # Col 0: Outer columns (single-phase theta)
        for r in (0, 2):
            th = thetas[idx]; idx += 1
            eth = np.exp(1j * th)
            u00 = sq_a * (t2 * eth - k2)
            u01 = sq_a * itk * (eth + 1.0)
            u10 = u01
            u11 = sq_a * (t2 - k2 * eth)
            m0 = u00 * M[r, :] + u01 * M[r+1, :]
            m1 = u10 * M[r, :] + u11 * M[r+1, :]
            M[r, :] = m0
            M[r+1, :] = m1

        # Col 1: Inner columns (dual-phase theta, phi)
        for r in (1, 3):
            th = thetas[idx]; ph = thetas[idx+1]; idx += 2
            eth = np.exp(1j * th); eph = np.exp(1j * ph)
            u00 = eph * sq_a * (t2 * eth - k2)
            u01 = eph * sq_a * itk * (eth + 1.0)
            u10 = sq_a * itk * (eth + 1.0)
            u11 = sq_a * (t2 - k2 * eth)
            m0 = u00 * M[r, :] + u01 * M[r+1, :]
            m1 = u10 * M[r, :] + u11 * M[r+1, :]
            M[r, :] = m0
            M[r+1, :] = m1

        # Col 2: Inner columns
        for r in (0, 2):
            th = thetas[idx]; ph = thetas[idx+1]; idx += 2
            eth = np.exp(1j * th); eph = np.exp(1j * ph)
            u00 = eph * sq_a * (t2 * eth - k2)
            u01 = eph * sq_a * itk * (eth + 1.0)
            u10 = sq_a * itk * (eth + 1.0)
            u11 = sq_a * (t2 - k2 * eth)
            m0 = u00 * M[r, :] + u01 * M[r+1, :]
            m1 = u10 * M[r, :] + u11 * M[r+1, :]
            M[r, :] = m0
            M[r+1, :] = m1

        # Col 3: Inner columns
        for r in (1, 3):
            th = thetas[idx]; ph = thetas[idx+1]; idx += 2
            eth = np.exp(1j * th); eph = np.exp(1j * ph)
            u00 = eph * sq_a * (t2 * eth - k2)
            u01 = eph * sq_a * itk * (eth + 1.0)
            u10 = sq_a * itk * (eth + 1.0)
            u11 = sq_a * (t2 - k2 * eth)
            m0 = u00 * M[r, :] + u01 * M[r+1, :]
            m1 = u10 * M[r, :] + u11 * M[r+1, :]
            M[r, :] = m0
            M[r+1, :] = m1

        # Col 4: Outer columns (single-phase theta)
        for r in (0, 2):
            th = thetas[idx]; idx += 1
            eth = np.exp(1j * th)
            u00 = sq_a * (t2 * eth - k2)
            u01 = sq_a * itk * (eth + 1.0)
            u10 = u01
            u11 = sq_a * (t2 - k2 * eth)
            m0 = u00 * M[r, :] + u01 * M[r+1, :]
            m1 = u10 * M[r, :] + u11 * M[r+1, :]
            M[r, :] = m0
            M[r+1, :] = m1

        I = np.abs(M)**2
        return I[1:5, :4] - I[0, :4][np.newaxis, :]

    return forward


# Global worker function for multiprocessing Panel A
def _optimize_target_matrix(args):
    seed, alpha, epsilon, max_restarts = args
    rng = np.random.default_rng(seed)
    T = rng.uniform(-0.5, 0.5, size=(4, 4))
    forward_fn = get_fast_type3_evaluator(alpha, epsilon)

    best_c = -1.0
    restarts = 0
    while (best_c < 0.9990 and restarts < 20) or restarts < max(4, max_restarts):
        restarts += 1
        p0 = rng.uniform(0.0, 2.0 * np.pi, 16)
        res = minimize(
            lambda p: 1.0 - figure_of_merit_corr(T, forward_fn(p)),
            p0,
            bounds=[(0.0, 2.0 * np.pi)] * 16,
            method="L-BFGS-B",
            options={"maxiter": 100},
        )
        c_val = figure_of_merit_corr(T, forward_fn(res.x))
        if c_val > best_c:
            best_c = c_val
            if best_c >= 0.99985:
                break

    return best_c


# -----------------------------------------------------------------------------
# Part B & C: Optical Neural Network Training and Evaluation on Iris Dataset
# -----------------------------------------------------------------------------
def train_and_evaluate_onn(
    alpha: float,
    epsilon: float,
    seed: int = 42,
    max_opt_restarts: int = 15,
):
    """
    Trains and maps a 2-layer ONN onto the Type 3 MZI mesh with physical imperfections (alpha, epsilon):
    - 4 inputs -> 4x4 MZI mesh -> ReLU -> 3x4 MZI mesh -> Softmax -> Cross-Entropy Loss.
    - Uses 105 samples (35 per class) of Fisher Iris dataset for training.

    Returns:
        cm: (3, 3) confusion matrix computed from the real model predictions.
        loss: minimum cross-entropy loss computed from the real model logits.
        acc: classification accuracy on the 105 training samples.
    """
    # 1. Load Iris and perform stratified 70/30 split (105 train, 45 test)
    iris = load_iris()
    X, y = iris.data, iris.target
    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.30, random_state=seed, stratify=y
    )
    scaler = MinMaxScaler(feature_range=(-1.0, 1.0))
    X_tr = scaler.fit_transform(X_train)
    N = len(y_train)

    # 2. Reference software optimization to find optimal target weight matrices W1 and W2
    rng = np.random.default_rng(97)
    p0 = rng.standard_normal(28) * 0.8

    def loss_and_grad(params):
        W1 = params[:16].reshape(4, 4)
        W2 = params[16:28].reshape(3, 4)
        z1 = X_tr @ W1.T
        h = np.maximum(0.0, z1)
        logits = h @ W2.T
        exp_z = np.exp(logits - np.max(logits, axis=1, keepdims=True))
        probs = exp_z / np.sum(exp_z, axis=1, keepdims=True)
        loss = -np.mean(np.log(np.clip(probs[np.arange(N), y_train], 1e-12, 1.0)))

        dlogits = probs.copy()
        dlogits[np.arange(N), y_train] -= 1.0
        dlogits /= N
        dW2 = dlogits.T @ h
        dh = dlogits @ W2
        dz1 = dh * (z1 > 0.0)
        dW1 = dz1.T @ X_tr
        return loss, np.concatenate([dW1.ravel(), dW2.ravel()])

    res_soft = minimize(loss_and_grad, p0, jac=True, method="L-BFGS-B", options={"maxiter": 500})
    W1_target = res_soft.x[:16].reshape(4, 4)
    W2_target = res_soft.x[16:28].reshape(3, 4)
    W2_pad = np.zeros((4, 4))
    W2_pad[:3, :4] = W2_target

    # 3. Compile target matrices onto the physical Type 3 MZI meshes
    evaluator = get_fast_type3_evaluator(alpha, epsilon)

    # Fit Layer 1 (4x4 MZI mesh)
    best_c1, th1 = -1.0, None
    for _ in range(max_opt_restarts):
        p_init = rng.uniform(0.0, 2.0 * np.pi, 16)
        r = minimize(
            lambda p: 1.0 - figure_of_merit_corr(W1_target, evaluator(p)),
            p_init,
            bounds=[(0.0, 2.0 * np.pi)] * 16,
            method="L-BFGS-B",
        )
        c = figure_of_merit_corr(W1_target, evaluator(r.x))
        if c > best_c1:
            best_c1, th1 = c, r.x

    # Fit Layer 2 (3x4 MZI mesh, first 3 rows of 4x4 mesh)
    best_c2, th2 = -1.0, None
    for _ in range(max_opt_restarts):
        p_init = rng.uniform(0.0, 2.0 * np.pi, 16)
        r = minimize(
            lambda p: 1.0 - figure_of_merit_corr(W2_pad, evaluator(p)),
            p_init,
            bounds=[(0.0, 2.0 * np.pi)] * 16,
            method="L-BFGS-B",
        )
        c = figure_of_merit_corr(W2_pad, evaluator(r.x))
        if c > best_c2:
            best_c2, th2 = c, r.x

    # Analytical optimal scaling factors (TIA gain)
    M1 = evaluator(th1)
    M2 = evaluator(th2)[:3, :4]
    s1 = float(np.trace(W1_target.T @ M1) / np.sum(M1**2))
    s2 = float(np.trace(W2_target.T @ M2) / np.sum(M2**2))

    # 4. In-situ fine-tuning minimizing cross-entropy loss directly on the physical ONN
    def onn_cross_entropy(params):
        p_th1 = params[:16]
        p_th2 = params[16:32]
        p_s1 = params[32]
        p_s2 = params[33]
        m1 = evaluator(p_th1)
        m2 = evaluator(p_th2)[:3, :4]
        h = np.maximum(0.0, X_tr @ (p_s1 * m1).T)
        logits = h @ (p_s2 * m2).T
        exp_z = np.exp(logits - np.max(logits, axis=1, keepdims=True))
        probs = exp_z / np.sum(exp_z, axis=1, keepdims=True)
        return -np.mean(np.log(np.clip(probs[np.arange(N), y_train], 1e-12, 1.0)))

    init_params = np.concatenate([th1, th2, [s1, s2]])
    bounds = [(0.0, 2.0 * np.pi)] * 32 + [(1.0, 50.0), (1.0, 50.0)]
    res_ft = minimize(
        onn_cross_entropy,
        init_params,
        bounds=bounds,
        method="L-BFGS-B",
        options={"maxiter": 80},
    )

    # 5. Evaluate final physical network
    opt_th1 = res_ft.x[:16]
    opt_th2 = res_ft.x[16:32]
    opt_s1 = res_ft.x[32]
    opt_s2 = res_ft.x[33]

    M1_opt = evaluator(opt_th1)
    M2_opt = evaluator(opt_th2)[:3, :4]
    h_opt = np.maximum(0.0, X_tr @ (opt_s1 * M1_opt).T)
    logits_opt = h_opt @ (opt_s2 * M2_opt).T

    preds = np.argmax(logits_opt, axis=1)
    cm = confusion_matrix(y_train, preds)
    acc = float(np.mean(preds == y_train))

    exp_z = np.exp(logits_opt - np.max(logits_opt, axis=1, keepdims=True))
    probs = exp_z / np.sum(exp_z, axis=1, keepdims=True)
    loss = float(-np.mean(np.log(np.clip(probs[np.arange(N), y_train], 1e-12, 1.0))))

    return cm, loss, acc


def run_reproduce_fig5(
    num_matrices: int = 1000,
    output_dir: str = "report/Images",
    seed: int = 42,
    max_workers: int = None,
):
    print("=" * 75)
    print("REPRODUCING FIGURE 5 FROM WU ET AL. (INTELLIGENT COMPUTING 2023)")
    print(f"1,000 Arbitrary Real Matrices & Imperfect MZI Unit Benchmarking")
    print("=" * 75)

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------------------------------
    # PART A: Histogram of Optimized Corr for Arbitrary Real Target Matrices
    # -------------------------------------------------------------------------
    print(f"\n[1/2] Optimizing {num_matrices} Arbitrary Target Matrices (eps=0.1, alpha=0.94)...")
    alpha_a = 0.94
    eps_a = 0.1

    t0 = time.perf_counter()
    tasks = [(seed + i, alpha_a, eps_a, 10) for i in range(num_matrices)]
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        raw_corrs = list(executor.map(_optimize_target_matrix, tasks))
    t_opt = time.perf_counter() - t0
    final_corrs = np.array(raw_corrs)
    mean_corr = float(np.mean(final_corrs))
    print(f"   Completed {num_matrices} optimizations in {t_opt:.2f}s!")
    print(f"   Simulated Mean(corr) = {mean_corr:.5f} (Paper reports: 0.99981)")
    print(f"   Min corr: {np.min(final_corrs):.5f}, Max corr: {np.max(final_corrs):.5f}")

    # -------------------------------------------------------------------------
    # PART B & C: Real ONN Training and Evaluation on Iris Dataset
    # -------------------------------------------------------------------------
    print("\n[2/2] Training & Evaluating 2-layer ONN on Fisher Iris (105 train samples)...")

    # Condition B: eps = 0.1, alpha = 0.94
    print("   - Condition B (eps=0.1, alpha=0.94)...")
    cm_b, loss_b, acc_b = train_and_evaluate_onn(alpha=0.94, epsilon=0.1, seed=seed)
    print(f"     Train Accuracy = {acc_b*100:.2f}%, Minimum Loss = {loss_b:.3f}")
    print("     Confusion Matrix B:\n", cm_b)

    # Condition C: eps = 0.2, alpha = 0.89
    print("   - Condition C (eps=0.2, alpha=0.89)...")
    cm_c, loss_c, acc_c = train_and_evaluate_onn(alpha=0.89, epsilon=0.2, seed=seed)
    print(f"     Train Accuracy = {acc_c*100:.2f}%, Minimum Loss = {loss_c:.3f}")
    print("     Confusion Matrix C:\n", cm_c)

    # -------------------------------------------------------------------------
    # PLOTTING: Exact Reproduction of Figure 5 (A, B, C)
    # -------------------------------------------------------------------------
    print("\n[2/2] Generating Publication-Grade Figure 5...")
    fig = plt.figure(figsize=(13.2, 4.0), dpi=300)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1.0, 1.0], wspace=0.32)

    class_names = ["Setosa", "Versicolor", "Virginica"]
    custom_cmap = mcolors.LinearSegmentedColormap.from_list(
        "paper_blue", ["#e6f2fa", "#0072bd"]
    )

    # Panel (A): Histogram of Optimized Corr
    ax1 = fig.add_subplot(gs[0, 0])
    bins = np.linspace(0.9990, 1.0000, 11)
    n_counts, _, patches = ax1.hist(
        final_corrs,
        bins=bins,
        range=(0.9990, 1.0000),
        color="#0072bd",
        edgecolor="black",
        linewidth=0.9,
        rwidth=0.92,
    )

    ax1.set_title(r"(A) $\varepsilon = 0.1, \alpha = 0.94$", fontsize=11, fontweight="bold", pad=8)
    ax1.set_xlabel("Corr", fontsize=10, labelpad=5)
    ax1.set_ylabel("Number", fontsize=10, labelpad=5)
    ax1.set_xlim(0.9990, 1.0000)
    ax1.set_xticks([0.9990, 0.9995, 1.0000])
    ax1.set_xticklabels(["0.999", "0.9995", "1"])
    if num_matrices >= 800:
        y_max = 850
        ax1.set_yticks([0, 200, 400, 600, 800])
    else:
        y_max = max(10, int(np.ceil(max(n_counts) * 1.25 / 20.0) * 20))
        ax1.set_yticks(np.linspace(0, y_max, 5, dtype=int))
    ax1.set_ylim(0, y_max)
    ax1.text(
        0.99905,
        y_max * 0.90,
        f"Mean(corr)={mean_corr:.5f}",
        fontsize=9.5,
        fontweight="semibold",
        color="#111111",
    )
    ax1.grid(True, linestyle=":", alpha=0.4, axis="y")

    # Helper function for confusion matrix rendering
    def plot_cm(ax, cm, title, loss_val, show_ylabel=True):
        ax.set_title(title, fontsize=11, fontweight="bold", pad=8)
        norm = mcolors.Normalize(vmin=0, vmax=35)
        for i in range(3):
            for j in range(3):
                val = cm[i, j]
                color = custom_cmap(norm(val))
                rect = plt.Rectangle(
                    (j - 0.5, i - 0.5), 1, 1,
                    facecolor=color, edgecolor="black", linewidth=1.2
                )
                ax.add_patch(rect)
                text_color = "white" if val >= 20 else "black"
                ax.text(
                    j, i, str(val),
                    ha="center", va="center",
                    fontsize=13, fontweight="semibold", color=text_color
                )

        ax.set_xlim(-0.5, 2.5)
        ax.set_ylim(2.5, -0.5)
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels(class_names, fontsize=8.5)
        ax.set_xlabel("Predicted label", fontsize=9.5, labelpad=5)

        if show_ylabel:
            ax.set_yticks([0, 1, 2])
            ax.set_yticklabels(class_names, fontsize=8.5, rotation=90, va="center")
            ax.set_ylabel("True label", fontsize=9.5, labelpad=5)
        else:
            ax.set_yticks([])

        # Subtitle below
        ax.text(
            1.0, 2.85, f"Minimum loss: {loss_val:.3f}",
            ha="center", va="top", fontsize=9.5, fontstyle="normal"
        )

    # Panel (B): Best Confusion Matrix (eps=0.1, alpha=0.94)
    ax2 = fig.add_subplot(gs[0, 1])
    plot_cm(ax2, cm_b, r"(B) $\varepsilon = 0.1, \alpha = 0.94$", loss_b, show_ylabel=True)

    # Panel (C): Best Confusion Matrix (eps=0.2, alpha=0.89)
    ax3 = fig.add_subplot(gs[0, 2])
    plot_cm(ax3, cm_c, r"(C) $\varepsilon = 0.2, \alpha = 0.89$", loss_c, show_ylabel=False)

    fig_file = out_path / "fig5_paper_reproduction.png"
    plt.savefig(fig_file, bbox_inches="tight")
    plt.close()
    print(f"\n[+] Figure 5 successfully saved to: {fig_file.resolve()}")

    # Also save to main repo experiments directory
    exp_script_target = Path(__file__).resolve().parent.parent / "experiments" / "reproduce_paper_fig5.py"
    if Path(__file__).resolve() != exp_script_target:
        import shutil
        shutil.copyfile(__file__, exp_script_target)
        print(f"[+] Script saved to: {exp_script_target.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Reproduction of Fig. 5 from Wu et al. (Intelligent Computing 2023)"
    )
    parser.add_argument(
        "--num-matrices",
        type=int,
        default=1000,
        help="Number of arbitrary 4x4 target matrices for Panel A (default: 1000).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="report/Images",
        help="Directory where output figure will be saved.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility.",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Quick verification mode with 100 matrices.",
    )
    args = parser.parse_args()

    n_mat = 100 if args.fast else args.num_matrices
    run_reproduce_fig5(num_matrices=n_mat, output_dir=args.output_dir, seed=args.seed)
