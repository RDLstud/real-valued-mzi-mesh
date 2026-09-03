import numpy as np
from .mzi_unit import single_mzi_matrix


class Type3MZIMesh:
    """
    Type 3: Proposed Simplified Incoherent Real-Valued MZI Optical Matrix.
    
    Paper features:
    - Target matrix: N x N real-valued.
    - Mesh scale: (N+1) x (N+1) unitary mesh.
    - Optical depth: N + 1 (nearly half of conventional 2N + 1!).
    - Phase shifters: Exactly N^2 (energy floor).
    - Detection: Incoherent power subtraction (photodiode pair subtraction).
      M_type3[i, j] = |a_{i+1, j}|^2 - |a_{1, j}|^2, for i, j = 1..N.
    - Halves the insertion loss and power consumption of conventional Type 0 SVD-based MZI meshes.
    """

    def __init__(self, size: int, alpha: float = 1.0, epsilon: float = 0.0):
        self.N = size
        self.dim = size + 1  # (N+1) optical channels
        self.num_params = self.N ** 2
        self.depth = self.N + 1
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
        Calculates the (N+1) x (N+1) complex transmission matrix M_coherent.
        """
        M_coh = np.eye(self.dim, dtype=complex)
        idx = 0
        
        # Propagation across N+1 columns (optical depth N+1)
        for col in range(self.depth):
            start_row = col % 2
            T_col = np.eye(self.dim, dtype=complex)
            
            for r in range(start_row, self.dim - 1, 2):
                th = thetas[idx] if idx < len(thetas) else 0.0
                a = self.alpha[idx] if idx < len(self.alpha) else 1.0
                eps = self.epsilon[idx] if idx < len(self.epsilon) else 0.0
                idx += 1
                
                T_pair = single_mzi_matrix(
                    th, alpha=a, epsilon=eps, N=self.dim, mode_indices=(r, r + 1)
                )
                T_col = T_pair @ T_col
                
            M_coh = T_col @ M_coh
            
        return M_coh

    def forward(self, thetas: np.ndarray) -> np.ndarray:
        """
        Calculates the N x N real-valued matrix M_type3 via optical power subtraction.
        M_type3[i, j] = |a_{i+1, j}|^2 - |a_{1, j}|^2
        """
        M_coh = self.forward_coherent(thetas)
        
        # Intensity matrix I_ij = |a_ij|^2
        I = np.abs(M_coh)**2
        
        # Port 0 (index 0) is the reference subtraction port
        I_ref = I[0, :self.N]
        # Ports 1..N (indices 1..N) are output ports
        I_out = I[1:self.N+1, :self.N]
        
        # Subtraction: M_type3[i, j] = |a_{i+1, j}|^2 - |a_{1, j}|^2
        return I_out - I_ref[np.newaxis, :]
