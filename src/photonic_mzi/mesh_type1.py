from typing import Union, Sequence, Optional, Dict, Any
import numpy as np
from .mzi_unit import single_mzi_matrix


class Type1MZIMesh:
    """
    Type 1: Incoherent Positive-Valued MZI Optical Matrix.
    
    Structure: M_type1 = |M_coherent|^2
    - Uses N^2 phase shifters (1 per MZI unit).
    - Requires incoherent light inputs (photodetector measures intensity).
    - Resulting matrix elements are strictly non-negative: M_ij >= 0.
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
        self.num_params = self.N ** 2
        
        if np.isscalar(alpha):
            self.alpha = np.full(self.num_params, float(alpha))
        else:
            arr = np.asarray(alpha, dtype=float)
            self.alpha = np.resize(arr, self.num_params)

        if np.isscalar(epsilon):
            self.epsilon = np.full(self.num_params, float(epsilon))
        else:
            arr = np.asarray(epsilon, dtype=float)
            self.epsilon = np.resize(arr, self.num_params)

    def forward_coherent(self, thetas: np.ndarray) -> np.ndarray:
        """
        Calculates the N x N complex-valued coherent transmission matrix M_coherent.
        """
        thetas = np.asarray(thetas, dtype=float)
        M_coh = np.eye(self.N, dtype=complex)
        idx = 0
        num_layers = 2 * self.N  # Depth 2N + 1
        
        for col in range(num_layers):
            start_row = col % 2
            T_col = np.eye(self.N, dtype=complex)
            for r in range(start_row, self.N - 1, 2):
                th = thetas[idx] if idx < len(thetas) else 0.0
                a = float(self.alpha[idx % len(self.alpha)])
                eps = float(self.epsilon[idx % len(self.epsilon)])
                idx += 1
                
                T_pair = single_mzi_matrix(
                    th, alpha=a, epsilon=eps, N=self.N, mode_indices=(r, r + 1)
                )
                T_col = T_pair @ T_col
            M_coh = T_col @ M_coh
            
        return M_coh

    def forward(self, thetas: np.ndarray) -> np.ndarray:
        """
        Calculates the N x N incoherent positive-valued matrix M_type1 = |M_coherent|^2.
        """
        M_coh = self.forward_coherent(thetas)
        return np.abs(M_coh) ** 2

    def fit_target_matrix(
        self,
        target: np.ndarray,
        max_iter: int = 250,
        n_restarts: int = 6,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """
        Fits Type 1 MZI mesh phase shifters to target positive matrix T.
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
