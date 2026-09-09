#!/usr/bin/env python3
"""
Experiment 6: Type 3 MZI Mesh Hardware Imperfections & ONN Robustness Study
===========================================================================
Evaluates the physical resilience of the Type 3 incoherent simplified MZI mesh
against manufacturing imperfections:
1. Directional coupler power splitting imbalance (epsilon = 0.1 and 0.2).
2. Waveguide and MZI insertion loss (alpha = 0.94 and 0.89).

Panels:
- (A) Correlation histogram across arbitrary real 4x4 target matrices (epsilon=0.1, alpha=0.94).
- (B) ONN Iris classification confusion matrix with moderate imperfections (epsilon=0.1, alpha=0.94).
- (C) ONN Iris classification confusion matrix with severe imperfections (epsilon=0.2, alpha=0.89).
"""

import sys
import argparse
import time
from pathlib import Path
from typing import Tuple
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import confusion_matrix

# Add src to python path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from photonic_mzi import Type3MZIMesh


def _eval_matrix(args: Tuple[int, float, float, int]) -> float:
    """Fits an imperfect Type 3 mesh to a random real matrix and returns the correlation."""
    seed, alpha, epsilon, max_iter = args
    rng = np.random.default_rng(seed)
    T = rng.uniform(-0.5, 0.5, size=(4, 4))
    mesh = Type3MZIMesh(4, alpha=alpha, epsilon=epsilon)
    res = mesh.fit_target_matrix(T, max_iter=max_iter, n_restarts=2, seed=seed)
    return float(res["corr"])


def benchmark_matrices(
    num_matrices: int = 100,
    alpha: float = 0.94,
    epsilon: float = 0.10,
    seed: int = 42,
    max_iter: int = 70,
) -> np.ndarray:
    """Evaluates target matrix synthesis across multiple random matrices in parallel."""
    tasks = [(seed + i, alpha, epsilon, max_iter) for i in range(num_matrices)]
    with ProcessPoolExecutor() as executor:
        corrs = list(executor.map(_eval_matrix, tasks))
    return np.array(corrs)


def train_and_evaluate_onn(
    alpha: float,
    epsilon: float,
    seed: int = 42,
    n_restarts: int = 3,
) -> Tuple[np.ndarray, float, float]:
    """
    Trains a 2-layer optical neural network directly on physical Type 3 meshes:
    Input (4) -> Mesh 1 (4x4) -> ReLU -> Mesh 2 (3x4) -> Softmax Cross-Entropy.
    """
    iris = load_iris()
    X, y = iris.data, iris.target
    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.30, random_state=seed, stratify=y
    )
    X_tr = MinMaxScaler(feature_range=(-1.0, 1.0)).fit_transform(X_train)
    n_samples = len(y_train)

    mesh1 = Type3MZIMesh(4, alpha=alpha, epsilon=epsilon)
    mesh2 = Type3MZIMesh(4, alpha=alpha, epsilon=epsilon)

    def loss_fn(params):
        W1 = params[32] * mesh1.forward(params[:16])
        W2 = params[33] * mesh2.forward(params[16:32])[:3, :4]
        logits = np.maximum(0.0, X_tr @ W1.T) @ W2.T
        exp_z = np.exp(logits - np.max(logits, axis=1, keepdims=True))
        probs = exp_z / np.sum(exp_z, axis=1, keepdims=True)
        return -np.mean(np.log(np.clip(probs[np.arange(n_samples), y_train], 1e-12, 1.0)))

    rng = np.random.default_rng(seed)
    best_loss, best_params = float("inf"), None
    bounds = [(0.0, 2.0 * np.pi)] * 32 + [(0.1, 30.0), (0.1, 30.0)]

    for _ in range(n_restarts):
        p0 = np.concatenate([rng.uniform(0.0, 2.0 * np.pi, 32), [3.0, 3.0]])
        res = minimize(loss_fn, p0, bounds=bounds, method="L-BFGS-B", options={"maxiter": 90})
        if res.fun < best_loss:
            best_loss, best_params = float(res.fun), res.x
            if best_loss < 0.08:
                break

    # Compute final predictions
    W1 = best_params[32] * mesh1.forward(best_params[:16])
    W2 = best_params[33] * mesh2.forward(best_params[16:32])[:3, :4]
    logits = np.maximum(0.0, X_tr @ W1.T) @ W2.T
    preds = np.argmax(logits, axis=1)

    cm = confusion_matrix(y_train, preds)
    acc = float(np.mean(preds == y_train))
    return cm, best_loss, acc


def run_hardware_imperfections_study(
    num_matrices: int = 100,
    output_dir: str = "report/Images",
    seed: int = 42,
):
    """Executes the hardware imperfections study and generates publication figures."""
    print(f"Running Hardware Imperfections Study on Type 3 Mesh ({num_matrices} matrices)")
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # 1. Benchmark on random target matrices
    t0 = time.perf_counter()
    corrs = benchmark_matrices(num_matrices=num_matrices, alpha=0.94, epsilon=0.10, seed=seed)
    mean_corr = float(np.mean(corrs))
    print(f"Random matrix evaluations: {len(corrs)} in {time.perf_counter() - t0:.2f}s | Mean(corr) = {mean_corr:.4f}")

    # 2. ONN Evaluation (Moderate and Severe imperfections)
    cm_b, loss_b, acc_b = train_and_evaluate_onn(alpha=0.94, epsilon=0.10, seed=seed)
    print(f"Moderate imperfections (eps=0.10, alpha=0.94) -> Accuracy: {acc_b * 100:.1f}%, Loss: {loss_b:.3f}")

    cm_c, loss_c, acc_c = train_and_evaluate_onn(alpha=0.89, epsilon=0.20, seed=seed)
    print(f"Severe imperfections   (eps=0.20, alpha=0.89) -> Accuracy: {acc_c * 100:.1f}%, Loss: {loss_c:.3f}")

    # 3. Plotting
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.0, 4.4), dpi=300)
    class_names = ["Setosa", "Versicolor", "Virginica"]

    # Panel A: Correlation Histogram
    ax1.hist(corrs, bins=np.linspace(0.90, 1.00, 11), color="#0066aa", edgecolor="black", lw=0.8, rwidth=0.9)
    ax1.set_title(r"(A) Random Targets ($\varepsilon=0.10, \alpha=0.94$)", fontsize=10.5, fontweight="bold", pad=10)
    ax1.set_xlabel(r"Matrix Correlation $\mathrm{corr}(\mathbf{T}, \mathbf{M})$", fontsize=10, fontweight="bold", labelpad=8)
    ax1.set_ylabel("Count", fontsize=10, fontweight="bold", labelpad=8)
    ax1.grid(True, linestyle=":", alpha=0.5, axis="y")
    ax1.text(0.905, ax1.get_ylim()[1] * 0.88, f"Mean(corr) = {mean_corr:.4f}", fontsize=9.5, fontweight="bold")

    # Helper for confusion matrices using clean imshow
    def render_cm(ax, cm, title, loss_val, acc_val, show_ylabel=True):
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=35)
        ax.set_title(f"{title}\nLoss: {loss_val:.3f} | Acc: {acc_val * 100:.1f}%", fontsize=10.5, fontweight="bold", pad=10)
        ax.set_xticks(range(3))
        ax.set_xticklabels(class_names, fontsize=9)
        ax.set_xlabel("Predicted label", fontsize=10.5, fontweight="bold", labelpad=8)
        if show_ylabel:
            ax.set_yticks(range(3))
            ax.set_yticklabels(class_names, fontsize=9)
            ax.set_ylabel("True label", fontsize=10.5, fontweight="bold", labelpad=8)
        else:
            ax.set_yticks([])

        for i in range(3):
            for j in range(3):
                val = cm[i, j]
                ax.text(j, i, str(val), ha="center", va="center",
                        fontsize=12, fontweight="bold",
                        color="white" if val > 18 else "black")

    render_cm(ax2, cm_b, r"(B) ONN ($\varepsilon=0.10, \alpha=0.94$)", loss_b, acc_b, show_ylabel=True)
    render_cm(ax3, cm_c, r"(C) ONN ($\varepsilon=0.20, \alpha=0.89$)", loss_c, acc_c, show_ylabel=False)
    plt.tight_layout(pad=1.8)

    # Save output figures
    fig_file = out_path / "exp6_type3_robustness.png"
    plt.savefig(fig_file, bbox_inches="tight")
    pres_file = Path("presentation/images/exp6_type3_robustness.png")
    if pres_file.parent.exists():
        plt.savefig(pres_file, bbox_inches="tight")
    plt.close()
    print(f"Plot saved to: {fig_file.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Type 3 MZI Mesh Hardware Imperfections Study")
    parser.add_argument("--num-matrices", type=int, default=100, help="Number of random target matrices")
    parser.add_argument("--output-dir", type=str, default="report/Images", help="Output directory")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    run_hardware_imperfections_study(num_matrices=args.num_matrices, output_dir=args.output_dir, seed=args.seed)
