from typing import Union, Sequence, Optional, Dict, Any
import numpy as np
from .mesh_type1 import Type1MZIMesh


class Type2MZIMesh:
    """
    Type 2: Incoherent Real-Valued MZI Optical Matrix (with Excess Reference Path Subtraction).
    
    Structure: M_type2[i, j] = |a_{i+1, j}|^2 - |a_{0, j}|^2
    - Adds 1 extra optical path (reference port 0).
    - Uses N^2 phase shifters.
    - Optical depth: 2N + 1.
    - Enables real values (both positive and negative) without coherent detection.
    """

    def __init__(
        self,
        size: int,
        alpha: Union[float, Sequence[float], np.ndarray] = 1.0,
        epsilon: Union[float, Sequence[float], np.ndarray] = 0.0,
    ):
        if size < 2:
            raise ValueError("Size N must be at least 2.")
        self.N = size
        self.dim = size + 1  # (N+1) paths
        self.alpha = alpha
        self.epsilon = epsilon
        self.base_mesh = Type1MZIMesh(self.dim, alpha=alpha, epsilon=epsilon)
        self.num_params = self.N ** 2

    def forward(self, thetas: np.ndarray) -> np.ndarray:
        """
        Calculates the N x N real-valued matrix M_type2 via power subtraction.
        """
        # Base mesh is (N+1) x (N+1)
        M_coh = self.base_mesh.forward_coherent(thetas)
        
        # Intensity matrix I_ij = |a_ij|^2
        I = np.abs(M_coh) ** 2
        
        # Reference power (row 0)
        I_ref = I[0, :self.N]
        # Output powers (rows 1..N)
        I_out = I[1:self.N + 1, :self.N]
        
        # Subtraction: M_type2[i, j] = |a_{i+1, j}|^2 - |a_{0, j}|^2
        return I_out - I_ref[np.newaxis, :]

    def fit_target_matrix(
        self,
        target: np.ndarray,
        max_iter: int = 250,
        n_restarts: int = 6,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """
        Fits Type 2 MZI mesh phase shifters to target real matrix T.
        """
        from scipy.optimize import minimize
        from .optimizer import figure_of_merit_corr

        rng = np.random.default_rng(seed)
        num_params = self.num_params
        bounds = [(0.0, 2.0 * np.pi) for _ in range(num_params)]

        def loss(p):
            M = self.forward(p)
            return 1.0 - figure_of_merit_corr(target, M)

        best_p = None
        best_loss = float("inf")

        for _ in range(max(1, n_restarts)):
            p0 = rng.uniform(0.0, 2.0 * np.pi, size=num_params)
            res = minimize(loss, p0, bounds=bounds, method="L-BFGS-B", options={"maxiter": max_iter})
            if res.fun < best_loss:
                best_loss = res.fun
                best_p = res.x
                if best_loss < 1e-4:
                    break

        best_p = np.mod(best_p, 2.0 * np.pi)
        M_final = self.forward(best_p)
        corr_final = figure_of_merit_corr(target, M_final)

        return {
            "thetas": best_p,
            "M_actual": M_final,
            "corr": corr_final,
            "loss": 1.0 - corr_final,
        }
