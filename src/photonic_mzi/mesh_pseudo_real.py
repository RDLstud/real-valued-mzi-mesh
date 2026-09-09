"""
Pseudo-Real-Valued Optical Matrix Mesh.

Synthesizes real-valued transformations via M = Re(U) using coherent in-phase
homodyne detection. Supports Grid, P-Grid, FFT, and Stacked-FFT topologies.
Reference: Ye Tian et al. (Nanophotonics 2022); Bo Wu et al. (Intelligent Computing 2023).
"""

from typing import Tuple, Union, Sequence, Optional, Dict, Any, List
import numpy as np
from scipy.optimize import minimize

from .mzi_unit import dual_mzi_matrix


class PseudoRealMZIMesh:
    """
    Pseudo-Real MZI Optical Matrix (Tian et al. 2022 / Wu et al. 2023 Ref [19]).

    Structure: M = Re(U)
    Supports GridUnitary, P-GridUnitary, and FFTUnitary topologies.
    """

    def __init__(
        self,
        size: int,
        alpha: Union[float, Sequence[float], np.ndarray] = 1.0,
        epsilon: Union[float, Sequence[float], np.ndarray] = 0.0,
        topology: str = "grid",
        num_stacks: int = 1,
    ):
        """
        Parameters:
            size: Dimension N of the matrix (N >= 2). For "fft", N must be a power of 2.
            alpha: Insertion/transmission power factor per MZI (0 < alpha <= 1).
            epsilon: Directional coupler power splitting imbalance (-1 < epsilon < 1).
            topology: "grid" (universal Clements), "p-grid" (pruned Clements),
                      "fft" (butterfly Cooley-Tukey), or "stacked-fft".
            num_stacks: Number of stacked stages for "stacked-fft" (default: 1).
        """
        if size < 2:
            raise ValueError(f"Size N must be >= 2, got {size}")

        self.N = size
        self.topology = topology.lower().replace("_", "-")
        self.num_stacks = max(1, int(num_stacks))
        self.detection = "coherent"

        # Build MZI layout: list of tuples (stage_idx, mode_1, mode_2)
        self.mzi_layout, self.depth = self._build_layout()
        self.num_mzis = len(self.mzi_layout)
        self.num_params = 2 * self.num_mzis + self.N

        # Expand loss and imbalance parameters per MZI
        if np.isscalar(alpha):
            self.alpha = np.full(self.num_mzis, float(alpha))
        else:
            arr = np.asarray(alpha, dtype=float)
            self.alpha = np.resize(arr, self.num_mzis)

        if np.isscalar(epsilon):
            self.epsilon = np.full(self.num_mzis, float(epsilon))
        else:
            arr = np.asarray(epsilon, dtype=float)
            self.epsilon = np.resize(arr, self.num_mzis)

    def _build_layout(self) -> Tuple[List[Tuple[int, int, int]], int]:
        """
        Builds the list of MZI unit connections: [(stage_idx, mode_1, mode_2), ...]
        and returns (layout, optical_depth).
        """
        layout: List[Tuple[int, int, int]] = []

        if self.topology in ("grid", "p-grid"):
            depth = self.N if self.topology == "grid" else max(1, self.N - 1)
            for col in range(depth):
                start_row = col % 2
                for r in range(start_row, self.N - 1, 2):
                    layout.append((col, r, r + 1))
            return layout, depth

        if self.topology in ("fft", "stacked-fft"):
            if (self.N & (self.N - 1)) != 0:
                raise ValueError(
                    f"FFT topology requires N to be a power of 2 (e.g. 2, 4, 8, 16). "
                    f"Got N = {self.N}."
                )
            k = int(np.log2(self.N))
            num_stacks = 1 if self.topology == "fft" else self.num_stacks
            depth = num_stacks * k
            current_stage = 0
            for _ in range(num_stacks):
                for s in range(k):
                    stride = 2 ** s
                    group_size = 2 * stride
                    for g in range(0, self.N, group_size):
                        for j in range(stride):
                            layout.append((current_stage, g + j, g + j + stride))
                    current_stage += 1
            return layout, depth

        raise ValueError(
            f"Unsupported topology: '{self.topology_raw}'. "
            f"Supported: 'grid', 'p-grid', 'fft', 'stacked-fft'."
        )

    def unpack_phases(self, thetas: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Unpacks a 1D phase parameter array of length 2 * num_mzis + N into:
        - th_mzi: internal MZI phase shifts (length num_mzis)
        - ph_mzi: external MZI phase shifts (length num_mzis)
        - gammas: output channel phase shifts (length N)
        """
        thetas = np.asarray(thetas, dtype=float).ravel()
        M = self.num_mzis
        N = self.N

        th_mzi = np.zeros(M)
        ph_mzi = np.zeros(M)
        gammas = np.zeros(N)

        if len(thetas) >= 2 * M + N:
            th_mzi = thetas[:M]
            ph_mzi = thetas[M : 2 * M]
            gammas = thetas[2 * M : 2 * M + N]
        elif len(thetas) >= 2 * M:
            th_mzi = thetas[:M]
            ph_mzi = thetas[M : 2 * M]
            rem = len(thetas) - 2 * M
            gammas[:rem] = thetas[2 * M : 2 * M + rem]
        elif len(thetas) >= M:
            th_mzi = thetas[:M]
            rem = len(thetas) - M
            ph_mzi[:rem] = thetas[M : M + rem]
        else:
            th_mzi[: len(thetas)] = thetas

        return th_mzi, ph_mzi, gammas

    def forward_unitary(self, thetas: np.ndarray) -> np.ndarray:
        """
        Calculates the N x N complex unitary transmission matrix U.
        """
        th_mzi, ph_mzi, gammas = self.unpack_phases(thetas)
        U = np.eye(self.N, dtype=complex)
        idx = 0

        for stage in range(self.depth):
            T_stage = np.eye(self.N, dtype=complex)
            for s, r1, r2 in self.mzi_layout:
                if s == stage:
                    th = th_mzi[idx] if idx < len(th_mzi) else 0.0
                    ph = ph_mzi[idx] if idx < len(ph_mzi) else 0.0
                    a = float(self.alpha[idx]) if idx < len(self.alpha) else 1.0
                    eps = float(self.epsilon[idx]) if idx < len(self.epsilon) else 0.0
                    idx += 1

                    T_pair = dual_mzi_matrix(
                        th, ph, alpha=a, epsilon=eps, N=self.N, mode_indices=(r1, r2)
                    )
                    T_stage = T_pair @ T_stage
            U = T_stage @ U

        # Output phase shifters array diag(exp(i * gamma))
        D = np.diag(np.exp(1j * gammas))
        return D @ U

    def forward(self, thetas: np.ndarray, lo_drift: float = 0.0) -> np.ndarray:
        """
        Calculates the effective N x N real-valued matrix M = Re(U * exp(-1j * lo_drift))
        realized via coherent in-phase homodyne detection.

        Parameters:
            thetas: 1D array of phase shifter commands (length num_params).
            lo_drift: Local Oscillator (LO) reference arm optical phase drift in radians.
                      Models phase jitter/thermal drift on the coherent detection reference path.

        Returns:
            N x N real-valued matrix in R^{N x N}.
        """
        U = self.forward_unitary(thetas)
        if lo_drift != 0.0:
            U = U * np.exp(-1j * lo_drift)
        return np.real(U)

    def fit_target_matrix(
        self,
        target: np.ndarray,
        max_iter: int = 250,
        n_restarts: int = 6,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """
        Fits Pseudo-Real MZI mesh phase shifters to target real matrix T.

        Parameters:
            target: Desired N x N real matrix.
            max_iter: Max iterations for L-BFGS-B optimizer.
            n_restarts: Number of random restarts to avoid local minima.
            seed: Random seed.

        Returns:
            Dictionary containing best phase angles 'thetas', synthesized 'M_actual',
            'corr', and optimization 'loss'.
        """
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
            "M_real": M_final,
            "corr": corr_final,
            "loss": 1.0 - corr_final,
        }


class GridUnitaryMZIMesh(PseudoRealMZIMesh):
    """Universal Clements Rectangular MZI Mesh (Tian et al. 2022, Figure 1e)."""

    def __init__(
        self,
        size: int,
        alpha: Union[float, Sequence[float], np.ndarray] = 1.0,
        epsilon: Union[float, Sequence[float], np.ndarray] = 0.0,
    ):
        super().__init__(size, alpha=alpha, epsilon=epsilon, topology="grid")


class PGridUnitaryMZIMesh(PseudoRealMZIMesh):
    """Partial/Pruned Clements MZI Mesh with depth N - 1 (Tian et al. 2022, Figure 1f)."""

    def __init__(
        self,
        size: int,
        alpha: Union[float, Sequence[float], np.ndarray] = 1.0,
        epsilon: Union[float, Sequence[float], np.ndarray] = 0.0,
    ):
        super().__init__(size, alpha=alpha, epsilon=epsilon, topology="p-grid")


class FFTUnitaryMZIMesh(PseudoRealMZIMesh):
    """
    Cooley-Tukey Butterfly MZI Mesh with O(N log2 N) MZIs (Tian et al. 2022, Figure 1g).
    Requires N to be a power of 2.
    """

    def __init__(
        self,
        size: int,
        alpha: Union[float, Sequence[float], np.ndarray] = 1.0,
        epsilon: Union[float, Sequence[float], np.ndarray] = 0.0,
    ):
        super().__init__(size, alpha=alpha, epsilon=epsilon, topology="fft")


class StackedFFTUnitaryMZIMesh(PseudoRealMZIMesh):
    """Stacked Butterfly MZI Mesh with K stages (Tian et al. 2022, Figure 3)."""

    def __init__(
        self,
        size: int,
        alpha: Union[float, Sequence[float], np.ndarray] = 1.0,
        epsilon: Union[float, Sequence[float], np.ndarray] = 0.0,
        num_stacks: int = 2,
    ):
        super().__init__(size, alpha=alpha, epsilon=epsilon, topology="stacked-fft", num_stacks=num_stacks)


# Alias for naming consistency
TypePseudoRealMZIMesh = PseudoRealMZIMesh
