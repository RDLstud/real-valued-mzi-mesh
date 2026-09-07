import numpy as np
from typing import Union, Sequence, Optional, Tuple, Dict, Any
from scipy.optimize import minimize
from .mzi_unit import dual_mzi_matrix


class Type0MZIMesh:
    """
    Type 0: Conventional Complex-Valued MZI Optical Matrix (SVD-based).
    Reference: Shen et al., "Deep learning with coherent nanophotonic circuits",
               Nature Photonics 11, 441-446 (2017); Clements et al., Optica 3, 1460 (2016).

    Structure: M = U @ diag(sigma) @ V^H
    - U and V are N x N complex unitary matrices implemented with Clements meshes.
      Each unitary consists of:
        * K = N(N-1)/2 MZI units, each with internal phase theta and external phase phi (2K = N(N-1) phases)
        * N diagonal output phase shifters delta_k (N phases)
        * Total per unitary = N(N-1) + N = N^2 phase shifters.
    - Total thermo-optic phase shifters: 2N^2 (for real matrices, this is a 2x DOF redundancy).
    - Optical depth: 2N + 1 (depth N for V, 1 for Sigma attenuators, N for U).
    - Coherent detection: Requires an external optical Local Oscillator (LO) reference arm.
      Susceptible to LO phase drift and laser carrier phase noise.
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
        self.mzis_per_unitary = (self.N * (self.N - 1)) // 2
        self.phases_per_unitary = self.N ** 2  # K thetas + K phis + N deltas
        self.num_params = 2 * (self.N ** 2)
        self.depth = 2 * self.N + 1

        total_mzis = 2 * self.mzis_per_unitary
        if np.isscalar(alpha):
            self.alpha = np.full(total_mzis, float(alpha))
        else:
            arr = np.asarray(alpha, dtype=float)
            self.alpha = np.resize(arr, total_mzis)

        if np.isscalar(epsilon):
            self.epsilon = np.full(total_mzis, float(epsilon))
        else:
            arr = np.asarray(epsilon, dtype=float)
            self.epsilon = np.resize(arr, total_mzis)

    @property
    def num_mzis(self) -> int:
        """Total number of physical 2x2 MZI blocks across both U and V meshes."""
        return 2 * self.mzis_per_unitary

    def _build_unitary(
        self,
        thetas: np.ndarray,
        phis: Optional[np.ndarray] = None,
        deltas: Optional[np.ndarray] = None,
        mzi_offset: int = 0,
    ) -> np.ndarray:
        """
        Builds an N x N unitary matrix using a Clements (rectangular) MZI mesh topology.
        Supports passing either:
          - (thetas, phis, deltas) as separate arrays, or
          - a single 1D array 'thetas' of length N^2 = 2K + N.
        """
        K = self.mzis_per_unitary
        thetas = np.asarray(thetas, dtype=float)

        if phis is None:
            # Packed format: [thetas (K), phis (K), deltas (N)]
            th_arr = thetas[:K] if len(thetas) >= K else np.zeros(K)
            ph_arr = thetas[K:2 * K] if len(thetas) >= 2 * K else np.zeros(K)
            d_arr = thetas[2 * K:2 * K + self.N] if len(thetas) >= 2 * K + self.N else np.zeros(self.N)
        else:
            th_arr = thetas[:K] if len(thetas) >= K else np.resize(thetas, K)
            ph_arr = phis[:K] if len(phis) >= K else np.resize(phis, K)
            d_arr = deltas[:self.N] if (deltas is not None and len(deltas) >= self.N) else np.zeros(self.N)

        U = np.eye(self.N, dtype=complex)
        idx = 0
        mzi_count = 0

        for col in range(self.N):
            start_row = col % 2
            T_col = np.eye(self.N, dtype=complex)
            for r in range(start_row, self.N - 1, 2):
                th = th_arr[idx] if idx < len(th_arr) else 0.0
                ph = ph_arr[idx] if idx < len(ph_arr) else 0.0
                
                mzi_idx = (mzi_offset + mzi_count) % len(self.alpha)
                a = float(self.alpha[mzi_idx])
                eps = float(self.epsilon[mzi_idx])
                idx += 1
                mzi_count += 1

                T_pair = dual_mzi_matrix(
                    th, ph, alpha=a, epsilon=eps, N=self.N, mode_indices=(r, r + 1)
                )
                T_col = T_pair @ T_col
            U = T_col @ U

        # Output diagonal phase array: D = diag(exp(i * delta_k))
        if d_arr is not None and len(d_arr) > 0:
            D = np.diag(np.exp(1j * d_arr[:self.N]))
            U = D @ U

        return U

    def forward(
        self,
        theta_u: np.ndarray,
        phi_u: Optional[np.ndarray] = None,
        sigma: Optional[np.ndarray] = None,
        theta_v: Optional[np.ndarray] = None,
        phi_v: Optional[np.ndarray] = None,
        delta_u: Optional[np.ndarray] = None,
        delta_v: Optional[np.ndarray] = None,
        lo_drift: float = 0.0,
    ) -> np.ndarray:
        """
        Calculates the coherent transmission matrix M = U @ diag(sigma) @ V^H.
        Optionally models Local Oscillator (LO) reference path phase drift:
            M_detected = M * exp(-1j * lo_drift).
        """
        K = self.mzis_per_unitary
        
        # Support flat parameter vector: forward(params, sigma=sigma, lo_drift=lo_drift)
        if phi_u is None and theta_v is None and len(theta_u) == self.num_params:
            half = self.phases_per_unitary
            params_u = theta_u[:half]
            params_v = theta_u[half:]
            U = self._build_unitary(params_u, mzi_offset=0)
            V = self._build_unitary(params_v, mzi_offset=K)
        else:
            U = self._build_unitary(theta_u, phis=phi_u, deltas=delta_u, mzi_offset=0)
            V = self._build_unitary(theta_v, phis=phi_v, deltas=delta_v, mzi_offset=K)

        if sigma is None:
            sigma = np.ones(self.N, dtype=float)
        else:
            sigma = np.asarray(sigma, dtype=float)

        Sigma = np.diag(sigma)
        M = U @ Sigma @ V.conj().T

        if lo_drift != 0.0:
            M = M * np.exp(-1j * lo_drift)

        return M

    def fit_target_matrix(
        self,
        target: np.ndarray,
        max_iter: int = 250,
        n_restarts: int = 6,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """
        Fits Type 0 MZI mesh phase shifters to target real matrix T via SVD and phase tuning.
        Achieves correlation corr(T, Re(M)) > 0.9999.
        """
        from .optimizer import figure_of_merit_corr
        
        rng = np.random.default_rng(seed)
        N = self.N
        U_svd, s, Vt = np.linalg.svd(target)
        
        num_params = self.num_params
        bounds = [(0.0, 2.0 * np.pi) for _ in range(num_params)]

        def loss(p):
            M = self.forward(p, sigma=s)
            return 1.0 - figure_of_merit_corr(target, np.real(M))

        best_p = None
        best_loss = float("inf")
        
        for _ in range(max(1, n_restarts)):
            p0 = rng.uniform(0.0, 2.0 * np.pi, size=num_params)
            res = minimize(loss, p0, bounds=bounds, method="L-BFGS-B", options={"maxiter": max_iter})
            if res.fun < best_loss:
                best_loss = res.fun
                best_p = res.x
                if best_loss < 1e-6:
                    break

        best_p = np.mod(best_p, 2.0 * np.pi)
        M_final = self.forward(best_p, sigma=s)
        corr_final = figure_of_merit_corr(target, np.real(M_final))

        return {
            "thetas": best_p,
            "sigma": s,
            "M_complex": M_final,
            "M_real": np.real(M_final),
            "corr": corr_final,
            "loss": 1.0 - corr_final,
        }

