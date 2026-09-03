import numpy as np
from .mzi_unit import single_mzi_matrix


class Type1MZIMesh:
    """
    Type 1: Incoherent Positive-Valued MZI Optical Matrix.
    
    Structure: M_type1 = |M_coherent|^2
    - Uses N^2 phase shifters (1 per MZI unit).
    - Requires incoherent light inputs (photodetector measures intensity).
    - Resulting matrix elements are strictly non-negative: M_ij >= 0. This is the main limitation of this mesh type.
    """

    def __init__(self, size: int, alpha: float = 1.0, epsilon: float = 0.0):
        self.N = size
        self.num_params = self.N ** 2
        self.alpha = (
            np.full(self.num_params, float(alpha))
            if np.isscalar(alpha)
            else np.asarray(alpha, dtype=float)
        )
        self.epsilon = (
            np.full(self.num_params, float(epsilon))
            if np.isscalar(epsilon)
            else np.asarray(epsilon, dtype=float)
        )

    def forward_coherent(self, thetas: np.ndarray) -> np.ndarray:
        """
        Calculates the N x N complex-valued coherent transmission matrix M_coherent.
        """
        M_coh = np.eye(self.N, dtype=complex)
        idx = 0
        num_layers = 2 * self.N  # Depth 2N + 1
        
        for col in range(num_layers):
            start_row = col % 2
            T_col = np.eye(self.N, dtype=complex)
            for r in range(start_row, self.N - 1, 2):
                th = thetas[idx] if idx < len(thetas) else 0.0
                a = self.alpha[idx] if idx < len(self.alpha) else 1.0
                eps = self.epsilon[idx] if idx < len(self.epsilon) else 0.0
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
