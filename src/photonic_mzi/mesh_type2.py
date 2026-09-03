import numpy as np
from .mesh_type1 import Type1MZIMesh


class Type2MZIMesh:
    """
    Type 2: Incoherent Real-Valued MZI Optical Matrix (with Excess Reference Path Subtraction).
    
    Structure: M_type2[i, j] = |a_{i+1, j}|^2 - |a_{1, j}|^2
    - Adds 1 extra optical path (reference port 0).
    - Uses N^2 phase shifters.
    - Optical depth: 2N + 1.
    - Enables real values (both positive and negative) without coherent detection.
    """

    def __init__(self, size: int, alpha: float = 1.0, epsilon: float = 0.0):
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
        I = np.abs(M_coh)**2
        
        # Reference power (row 0)
        I_ref = I[0, :self.N]
        # Output powers (rows 1..N)
        I_out = I[1:self.N+1, :self.N]
        
        # Subtraction: M_type2[i, j] = |a_{i+1, j}|^2 - |a_{1, j}|^2
        return I_out - I_ref[np.newaxis, :]
