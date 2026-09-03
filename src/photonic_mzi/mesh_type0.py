import numpy as np
from .mzi_unit import dual_mzi_matrix


class Type0MZIMesh:
    """
    Type 0: Conventional Complex-Valued MZI Optical Matrix (SVD-based).
    
    Structure: M = U * Sigma * V^H
    - U and V are N x N complex unitary matrices implemented with 2N^2 phase shifters.
    - Sigma is a diagonal matrix of singular values implemented by attenuators/splitters.
    - Requires coherent detection (amplitude and phase).
    """

    def __init__(self, size: int, alpha: float = 1.0, epsilon: float = 0.0):
        self.N = size
        self.alpha = alpha
        self.epsilon = epsilon
        self.num_params = 2 * (self.N ** 2)

    def forward(
        self,
        theta_u: np.ndarray,
        phi_u: np.ndarray,
        sigma: np.ndarray,
        theta_v: np.ndarray,
        phi_v: np.ndarray,
    ) -> np.ndarray:
        """
        Calculates the coherent complex transmission matrix M = U @ diag(sigma) @ V^H.
        """
        U = self._build_unitary(theta_u, phi_u)
        V = self._build_unitary(theta_v, phi_v)
        Sigma = np.diag(sigma)
        return U @ Sigma @ V.conj().T

    def _build_unitary(self, thetas: np.ndarray, phis: np.ndarray) -> np.ndarray:
        """
        Builds an N x N unitary matrix using a Clements (rectangular) MZI mesh topology.
        """
        U = np.eye(self.N, dtype=complex)
        idx = 0
        num_layers = self.N
        
        for col in range(num_layers):
            start_row = col % 2
            T_col = np.eye(self.N, dtype=complex)
            for r in range(start_row, self.N - 1, 2):
                if idx < len(thetas) and idx < len(phis):
                    th = thetas[idx]
                    ph = phis[idx]
                else:
                    th, ph = 0.0, 0.0
                idx += 1
                
                T_pair = dual_mzi_matrix(
                    th, ph, alpha=self.alpha, epsilon=self.epsilon, N=self.N, mode_indices=(r, r + 1)
                )
                T_col = T_pair @ T_col
            U = T_col @ U
        return U
