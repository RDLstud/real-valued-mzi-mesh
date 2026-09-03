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
        self.alpha = alpha
        self.epsilon = epsilon
        self.num_params = self.N ** 2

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
                if idx < len(thetas):
                    th = thetas[idx]
                    idx += 1
                else:
                    th = 0.0
                
                T_pair = single_mzi_matrix(
                    th, alpha=self.alpha, epsilon=self.epsilon, N=self.N, mode_indices=(r, r + 1)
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
