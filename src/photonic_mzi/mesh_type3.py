import numpy as np
from typing import Union, Sequence, Optional, Dict, Any
from .mzi_unit import single_mzi_matrix, dual_mzi_matrix


class Type3MZIMesh:
    """
    Type 3: Proposed Simplified Incoherent Real-Valued MZI Optical Matrix.
    Reference: Bo Wu et al., "Real-Valued Optical Matrix Computing with Simplified MZI Mesh",
               Intelligent Computing, Vol. 2, Article 0047 (2023).

    Key architectural features:
    - Target matrix: N x N real-valued matrix M in R^{N x N}.
    - Mesh scale: (N+1) x (N+1) unitary mesh with optical depth strictly N + 1 (nearly half of 2N + 1).
    - Phase shifters: Exactly N^2 (reaches theoretical degrees-of-freedom energy floor).
      - Outer columns (Col 0 and Col N): single-phase shifter per MZI (theta), as outer external phases
        only apply redundant global phase shifts to incoherent inputs/outputs (Fig. 1D & 1E).
      - Inner columns (Cols 1 .. N-1): dual-phase shifters per MZI (theta, phi).
      - Total phase count: N/2 + N/2 + N*(N-1) = N^2 (for any N >= 2).
    - Detection: Incoherent power subtraction using balanced photodetectors:
      - Default mode ("reference", Eq. 2): M_ij = |a_{i+1, j}|^2 - |a_{0, j}|^2 (port 0 subtracted from ports 1..N).
      - Alternative mode ("adjacent", Eq. 6): M_ij = |a_{i, j}|^2 - |a_{i+1, j}|^2 (adjacent port subtraction).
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
        self.dim = size + 1  # (N+1) optical channels
        self.num_params = self.N ** 2
        self.depth = self.N + 1
        self.total_mzis = (self.N * (self.N + 1)) // 2

        if np.isscalar(alpha):
            self.alpha = np.full(self.total_mzis, float(alpha))
        else:
            arr = np.asarray(alpha, dtype=float)
            if len(arr) == self.total_mzis:
                self.alpha = arr
            elif len(arr) == self.num_params:
                self.alpha = arr[:self.total_mzis]
            else:
                self.alpha = np.resize(arr, self.total_mzis)

        if np.isscalar(epsilon):
            self.epsilon = np.full(self.total_mzis, float(epsilon))
        else:
            arr = np.asarray(epsilon, dtype=float)
            if len(arr) == self.total_mzis:
                self.epsilon = arr
            elif len(arr) == self.num_params:
                self.epsilon = arr[:self.total_mzis]
            else:
                self.epsilon = np.resize(arr, self.total_mzis)

    @property
    def num_mzis(self) -> int:
        """Total number of physical 2x2 MZI blocks in the mesh."""
        return self.total_mzis

    def _get_alpha(self, mzi_idx: int) -> float:
        return float(self.alpha[mzi_idx % len(self.alpha)])

    def _get_epsilon(self, mzi_idx: int) -> float:
        return float(self.epsilon[mzi_idx % len(self.epsilon)])

    def forward_coherent(self, thetas: np.ndarray) -> np.ndarray:
        """
        Calculates the (N+1) x (N+1) complex transmission matrix M_coherent across the depth N+1.
        
        Parameters:
            thetas: 1D array of length N^2 representing phase shifter settings.
            
        Returns:
            (N+1) x (N+1) complex transmission matrix M_coherent.
        """
        thetas = np.asarray(thetas, dtype=float)
        M_coh = np.eye(self.dim, dtype=complex)
        idx = 0
        mzi_idx = 0

        # Propagation across N+1 columns (optical depth N+1)
        for col in range(self.depth):
            start_row = col % 2
            is_outer = (col == 0 or col == self.depth - 1)
            T_col = np.eye(self.dim, dtype=complex)

            for r in range(start_row, self.dim - 1, 2):
                a = self._get_alpha(mzi_idx)
                eps = self._get_epsilon(mzi_idx)

                if is_outer:
                    # Outer columns: single-phase shifter MZI (theta)
                    th = thetas[idx] if idx < len(thetas) else 0.0
                    idx += 1
                    T_pair = single_mzi_matrix(
                        th, alpha=a, epsilon=eps, N=self.dim, mode_indices=(r, r + 1)
                    )
                else:
                    # Inner columns: dual-phase shifter MZI (theta, phi)
                    th = thetas[idx] if idx < len(thetas) else 0.0
                    ph = thetas[idx + 1] if idx + 1 < len(thetas) else 0.0
                    idx += 2
                    T_pair = dual_mzi_matrix(
                        th, ph, alpha=a, epsilon=eps, N=self.dim, mode_indices=(r, r + 1)
                    )

                T_col = T_pair @ T_col
                mzi_idx += 1

            M_coh = T_col @ M_coh

        return M_coh

    def forward(self, thetas: np.ndarray, mode: str = "reference") -> np.ndarray:
        """
        Calculates the N x N real-valued matrix M_type3 via optical power subtraction.

        Parameters:
            thetas: 1D array of length N^2 containing phase angles.
            mode: 'reference' (default, Paper Eq. 2) for global reference subtraction:
                     M_ij = |a_{i+1, j}|^2 - |a_{0, j}|^2
                  'adjacent' (Paper Eq. 6) for adjacent port differential detection:
                     M_ij = |a_{i, j}|^2 - |a_{i+1, j}|^2

        Returns:
            N x N real matrix in R^{N x N}.
        """
        M_coh = self.forward_coherent(thetas)

        # Incoherent optical intensity matrix: I_kj = |a_kj|^2
        I = np.abs(M_coh) ** 2

        if mode == "reference":
            # Reference port is channel index 0
            I_ref = I[0, :self.N]
            # Output computational ports are channel indices 1..N
            I_out = I[1:self.N + 1, :self.N]
            # Subtraction: M_ij = |a_{i+1, j}|^2 - |a_{0, j}|^2 (Paper Eq. 2)
            return I_out - I_ref[np.newaxis, :]
        elif mode == "adjacent":
            # Adjacent port subtraction (Paper Eq. 6 & Fig. 6)
            return I[:self.N, :self.N] - I[1:self.N + 1, :self.N]
        else:
            raise ValueError(f"Unknown subtraction mode: '{mode}'. Must be 'reference' or 'adjacent'.")

    def fit_target_matrix(
        self,
        target: np.ndarray,
        max_iter: int = 250,
        n_restarts: int = 6,
        seed: int = 42,
        mode: str = "reference",
    ) -> Dict[str, Any]:
        """
        Fits Type 3 MZI mesh phase shifters to target real matrix T via multi-start optimization.

        Parameters:
            target: Desired N x N real matrix.
            max_iter: Max iterations for L-BFGS-B optimizer.
            n_restarts: Number of random restarts to escape local minima.
            seed: Random seed for reproducibility.
            mode: Subtraction scheme ('reference' [default] or 'adjacent').

        Returns:
            Dictionary containing best phase angles 'thetas', synthesized 'M_actual',
            'corr', and optimization 'loss'.
        """
        from scipy.optimize import minimize
        from .optimizer import figure_of_merit_corr

        rng = np.random.default_rng(seed)
        num_params = self.num_params
        bounds = [(0.0, 2.0 * np.pi) for _ in range(num_params)]

        def loss(p):
            M = self.forward(p, mode=mode)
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
        M_final = self.forward(best_p, mode=mode)
        corr_final = figure_of_merit_corr(target, M_final)

        return {
            "thetas": best_p,
            "M_actual": M_final,
            "corr": corr_final,
            "loss": 1.0 - corr_final,
        }
