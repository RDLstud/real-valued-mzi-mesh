import numpy as np
from scipy.optimize import minimize
from typing import Tuple, Dict, Any, Optional

from .mesh_type0 import Type0MZIMesh
from .mesh_type1 import Type1MZIMesh
from .mesh_type2 import Type2MZIMesh
from .mesh_type3 import Type3MZIMesh
from .mesh_pseudo_real import PseudoRealMZIMesh


def cosine_similarity(u: np.ndarray, v: np.ndarray) -> float:
    """Calculates cosine similarity between two 1D vectors."""
    norm_u = np.linalg.norm(u)
    norm_v = np.linalg.norm(v)
    if norm_u < 1e-12 or norm_v < 1e-12:
        return 0.0
    return float(np.dot(u, v) / (norm_u * norm_v))


def figure_of_merit_corr(T: np.ndarray, M: np.ndarray) -> float:
    """
    Computes the Figure of Merit (corr) defined in Equation (3) of Wu et al. 2023:
    corr(T, M) = [ sum_i cos(T_xi, M_xi) + sum_i cos(T_yi, M_yi) ] / (2N)
    
    where T_xi, M_xi are row vectors, and T_yi, M_yi are column vectors.
    Fully vectorized with NumPy for maximum performance.
    """
    N = T.shape[0]
    
    # Row-wise cosine similarities
    row_dots = np.sum(T * M, axis=1)
    row_norm_t = np.linalg.norm(T, axis=1)
    row_norm_m = np.linalg.norm(M, axis=1)
    row_denom = row_norm_t * row_norm_m
    row_sims = np.where(row_denom > 1e-12, row_dots / np.maximum(row_denom, 1e-12), 0.0)

    # Column-wise cosine similarities
    col_dots = np.sum(T * M, axis=0)
    col_norm_t = np.linalg.norm(T, axis=0)
    col_norm_m = np.linalg.norm(M, axis=0)
    col_denom = col_norm_t * col_norm_m
    col_sims = np.where(col_denom > 1e-12, col_dots / np.maximum(col_denom, 1e-12), 0.0)

    return float((np.sum(row_sims) + np.sum(col_sims)) / (2.0 * N))


class ParticleSwarmOptimizer:
    """
    Particle Swarm Optimization (PSO) for MZI phase shift parameters.
    """

    def __init__(
        self,
        num_particles: int = 40,
        c1: float = 1.5,
        c2: float = 1.5,
        w: float = 0.7,
        seed: int = 42,
    ):
        self.num_particles = num_particles
        self.c1 = c1
        self.c2 = c2
        self.w = w
        self.rng = np.random.default_rng(seed)

    def optimize(
        self, cost_fn, num_params: int, max_iter: int = 150
    ) -> Tuple[np.ndarray, float]:
        # Initialize particles in [0, 2*pi]
        particles = self.rng.uniform(0.0, 2.0 * np.pi, size=(self.num_particles, num_params))
        velocities = self.rng.uniform(-0.1, 0.1, size=(self.num_particles, num_params))
        
        pbest = particles.copy()
        pbest_scores = np.array([cost_fn(p) for p in particles])
        
        gbest_idx = np.argmin(pbest_scores)
        gbest = pbest[gbest_idx].copy()
        gbest_score = pbest_scores[gbest_idx]
        
        for _ in range(max_iter):
            r1 = self.rng.uniform(0.0, 1.0, size=(self.num_particles, num_params))
            r2 = self.rng.uniform(0.0, 1.0, size=(self.num_particles, num_params))
            
            velocities = (
                self.w * velocities
                + self.c1 * r1 * (pbest - particles)
                + self.c2 * r2 * (gbest - particles)
            )
            particles += velocities
            
            # Keep phases bounded in [0, 2*pi]
            particles = np.mod(particles, 2.0 * np.pi)
            
            for i in range(self.num_particles):
                score = cost_fn(particles[i])
                if score < pbest_scores[i]:
                    pbest_scores[i] = score
                    pbest[i] = particles[i].copy()
                    
                    if score < gbest_score:
                        gbest_score = score
                        gbest = particles[i].copy()
                        
        return gbest, gbest_score


def fit_target_matrix(
    T: np.ndarray,
    mesh_type: str = "type3",
    method: str = "scipy",
    max_iter: int = 200,
    alpha: float = 1.0,
    epsilon: float = 0.0,
    init_thetas: Optional[np.ndarray] = None,
    n_restarts: int = 1,
) -> Dict[str, Any]:
    """
    Fits an MZI mesh to a target real matrix T by optimizing phase shifters.
    
    Parameters:
        T: Target real matrix of shape (N, N).
        mesh_type: 'type1', 'type2', or 'type3'.
        method: Optimization algorithm ('scipy' [L-BFGS-B] or 'pso').
        max_iter: Max iterations.
        alpha: MZI loss.
        epsilon: Coupler imbalance.
        init_thetas: Optional initial phase vector (for warm-starting / in-situ tracking).
        n_restarts: Number of random restarts for scipy optimizer (ignored if init_thetas is given).
        
    Returns:
        Dict with keys: 'thetas', 'M_actual', 'corr', 'loss'.
    """
    N = T.shape[0]
    
    if mesh_type in ("type0", "svd"):
        mesh0 = Type0MZIMesh(N, alpha=alpha, epsilon=epsilon)
        res = mesh0.fit_target_matrix(T, max_iter=max_iter, n_restarts=max(1, n_restarts))
        return {
            "thetas": res["thetas"],
            "M_actual": res["M_real"],
            "corr": res["corr"],
            "loss": res["loss"],
            "mesh": mesh0,
            "sigma": res["sigma"],
        }
    elif mesh_type == "type1":
        mesh = Type1MZIMesh(N, alpha=alpha, epsilon=epsilon)
    elif mesh_type == "type2":
        mesh = Type2MZIMesh(N, alpha=alpha, epsilon=epsilon)
    elif mesh_type == "type3":
        mesh = Type3MZIMesh(N, alpha=alpha, epsilon=epsilon)
    elif mesh_type in ("pseudo_real", "pseudoreal", "type_pseudo", "type_pseudoreal", "pseudo", "pseudo_real_grid", "gridunitary", "clements"):
        mesh = PseudoRealMZIMesh(N, alpha=alpha, epsilon=epsilon, topology="grid")
    elif mesh_type in ("pseudo_real_pgrid", "pgrid", "p-grid", "p_grid", "pgridunitary", "pruned_grid"):
        mesh = PseudoRealMZIMesh(N, alpha=alpha, epsilon=epsilon, topology="p-grid")
    elif mesh_type in ("pseudo_real_fft", "fft", "fftunitary", "butterfly"):
        mesh = PseudoRealMZIMesh(N, alpha=alpha, epsilon=epsilon, topology="fft")
    elif mesh_type in ("stacked_fft", "stacked-fft", "stacked_fftunitary"):
        mesh = PseudoRealMZIMesh(N, alpha=alpha, epsilon=epsilon, topology="stacked-fft")
    else:
        raise ValueError(f"Unsupported mesh_type: {mesh_type}")
        
    def loss_func(thetas):
        M_actual = mesh.forward(thetas)
        corr_val = figure_of_merit_corr(T, M_actual)
        return 1.0 - corr_val
        
    num_params = mesh.num_params
    bounds = [(0.0, 2.0 * np.pi) for _ in range(num_params)]
    
    if method == "pso":
        pso = ParticleSwarmOptimizer(num_particles=40, seed=42)
        best_thetas, best_loss = pso.optimize(loss_func, num_params, max_iter=max_iter)
    elif init_thetas is not None:
        # Warm start from provided phases
        res = minimize(loss_func, np.mod(init_thetas, 2.0 * np.pi), bounds=bounds, method="L-BFGS-B", options={"maxiter": max_iter})
        best_thetas = res.x
        best_loss = res.fun
    else:
        # Scipy multi-start
        best_thetas = None
        best_loss = float("inf")
        runs = max(1, n_restarts)
        for _ in range(runs):
            x0 = np.random.uniform(0.0, 2.0 * np.pi, size=num_params)
            res = minimize(loss_func, x0, bounds=bounds, method="L-BFGS-B", options={"maxiter": max_iter})
            if res.fun < best_loss:
                best_loss = res.fun
                best_thetas = res.x
        
    M_actual = mesh.forward(best_thetas)
    corr_final = figure_of_merit_corr(T, M_actual)
    
    return {
        "thetas": best_thetas,
        "M_actual": M_actual,
        "corr": corr_final,
        "loss": 1.0 - corr_final,
    }
