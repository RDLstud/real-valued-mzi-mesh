"""
Architectural Benchmark Routines
================================
Provides head-to-head performance benchmarks between:
- Conventional Coherent Type 0 SVD Mesh (Shen/Clements: 2N^2 phase shifters, coherent field detection).
- Proposed Incoherent Type 3 Mesh (Wu et al.: N^2 phase shifters, incoherent power subtraction).
"""

from typing import Dict, Any, Sequence, List
import numpy as np

from ..mesh_type0 import Type0MZIMesh
from ..mesh_type3 import Type3MZIMesh
from ..mesh_pseudo_real import PseudoRealMZIMesh
from ..optimizer import figure_of_merit_corr, fit_target_matrix
from .noise import apply_phase_noise


def compare_type0_vs_type3_phase_noise(
    target: np.ndarray,
    noise_stds: Sequence[float],
    num_trials: int = 20,
    seed: int = 42,
    include_lo_drift: bool = False,
) -> Dict[str, np.ndarray]:
    """
    Compares the phase noise resilience of Type 0 (Coherent SVD) vs Type 3 (Incoherent).

    Parameters:
        target: Target real matrix (N x N).
        noise_stds: Sequence of phase noise standard deviations (radians).
        num_trials: Monte Carlo iterations per noise level.
        seed: Random seed.
        include_lo_drift: Whether to include optical Local Oscillator (LO) reference path phase drift.

    Returns:
        Dictionary containing:
        - 'stds': Array of standard deviations.
        - 'type0_mean', 'type0_std': Mean and std correlation for Type 0.
        - 'type3_mean', 'type3_std': Mean and std correlation for Type 3.
    """
    rng = np.random.default_rng(seed)
    N = target.shape[0]

    # Setup Type 0: Fit target using SVD-based Clements parameterization
    type0_mesh = Type0MZIMesh(N)
    fit_t0 = type0_mesh.fit_target_matrix(target, max_iter=250, n_restarts=6, seed=seed)
    thetas_t0 = fit_t0["thetas"]
    sigma_svd = fit_t0["sigma"]

    # Setup Type 3: Fit target using Type 3 mesh with multi-start
    type3_mesh = Type3MZIMesh(N)
    fit_t3 = fit_target_matrix(target, mesh_type="type3", method="scipy", max_iter=250, n_restarts=6)
    thetas_t3 = fit_t3["thetas"]

    t0_means, t0_stds = [], []
    t3_means, t3_stds = [], []

    for sigma in noise_stds:
        corrs_0 = []
        corrs_3 = []
        for _ in range(num_trials):
            if sigma > 0.0:
                n_th_0 = apply_phase_noise(thetas_t0, sigma, rng=rng)
                n_th_3 = apply_phase_noise(thetas_t3, sigma, rng=rng)
                lo_noise = float(rng.normal(0.0, sigma)) if include_lo_drift else 0.0
            else:
                n_th_0 = thetas_t0
                n_th_3 = thetas_t3
                lo_noise = 0.0

            # Type 0 forward (coherent detection: real part of field)
            M0_complex = type0_mesh.forward(n_th_0, sigma=sigma_svd, lo_drift=lo_noise)
            M0_real = np.real(M0_complex)
            corrs_0.append(figure_of_merit_corr(target, M0_real))

            # Type 3 forward (incoherent differential power detection)
            M3 = type3_mesh.forward(n_th_3)
            corrs_3.append(figure_of_merit_corr(target, M3))

        t0_means.append(float(np.mean(corrs_0)))
        t0_stds.append(float(np.std(corrs_0)))
        t3_means.append(float(np.mean(corrs_3)))
        t3_stds.append(float(np.std(corrs_3)))

    return {
        "stds": np.array(noise_stds),
        "type0_mean": np.array(t0_means),
        "type0_std": np.array(t0_stds),
        "type3_mean": np.array(t3_means),
        "type3_std": np.array(t3_stds),
    }


def compare_architectures_phase_noise(
    target: np.ndarray,
    architectures: Sequence[str] = ("type0", "type3", "pseudo_real"),
    noise_stds: Sequence[float] = (0.0, 0.02, 0.05, 0.1, 0.15, 0.2),
    num_trials: int = 20,
    seed: int = 42,
    include_lo_drift: bool = False,
) -> Dict[str, Any]:
    """
    Generalized benchmark comparing multiple MZI mesh architectures under phase noise and LO drift.

    Parameters:
        target: Desired N x N real matrix.
        architectures: Sequence of architecture keys to evaluate (e.g. 'type0', 'type3',
                       'pseudo_real', 'gridunitary', 'pgridunitary', 'fftunitary').
        noise_stds: Sequence of phase noise standard deviations in radians.
        num_trials: Monte Carlo trials per noise level.
        seed: Random seed.
        include_lo_drift: Whether to add LO drift on coherent architectures.

    Returns:
        Dictionary containing:
        - 'stds': Array of noise stds.
        - '<arch>_mean', '<arch>_std': Statistical metrics per architecture.
        - '<arch>_fit': Baseline fitting results.
    """
    rng = np.random.default_rng(seed)
    N = target.shape[0]
    out: Dict[str, Any] = {"stds": np.array(noise_stds)}

    # Initialize and fit all requested architectures
    models: Dict[str, Any] = {}
    for arch in architectures:
        a_key = arch.lower().replace("-", "_")
        if a_key in ("type0", "svd"):
            mesh = Type0MZIMesh(N)
            fit = mesh.fit_target_matrix(target, max_iter=250, n_restarts=6, seed=seed)
            models[arch] = {"mesh": mesh, "thetas": fit["thetas"], "sigma": fit["sigma"], "type": "type0", "fit": fit}
        elif a_key in ("type3", "simplified"):
            mesh = Type3MZIMesh(N)
            fit = mesh.fit_target_matrix(target, max_iter=250, n_restarts=6, seed=seed)
            models[arch] = {"mesh": mesh, "thetas": fit["thetas"], "type": "type3", "fit": fit}
        elif a_key in ("pseudo_real", "pseudoreal", "grid", "gridunitary", "clements"):
            mesh = PseudoRealMZIMesh(N, topology="grid")
            fit = mesh.fit_target_matrix(target, max_iter=250, n_restarts=6, seed=seed)
            models[arch] = {"mesh": mesh, "thetas": fit["thetas"], "type": "pseudo", "fit": fit}
        elif a_key in ("pgrid", "p_grid", "pgridunitary"):
            mesh = PseudoRealMZIMesh(N, topology="p-grid")
            fit = mesh.fit_target_matrix(target, max_iter=250, n_restarts=6, seed=seed)
            models[arch] = {"mesh": mesh, "thetas": fit["thetas"], "type": "pseudo", "fit": fit}
        elif a_key in ("fft", "fftunitary", "butterfly"):
            mesh = PseudoRealMZIMesh(N, topology="fft")
            fit = mesh.fit_target_matrix(target, max_iter=250, n_restarts=6, seed=seed)
            models[arch] = {"mesh": mesh, "thetas": fit["thetas"], "type": "pseudo", "fit": fit}
        else:
            raise ValueError(f"Unknown architecture: '{arch}'.")
        out[f"{arch}_fit"] = models[arch]["fit"]

    # Monte Carlo noise sweep
    for arch, mdata in models.items():
        mesh = mdata["mesh"]
        th_nom = mdata["thetas"]
        mtype = mdata["type"]
        sigma_svd = mdata.get("sigma", None)

        means, stds = [], []
        for s in noise_stds:
            corrs = []
            for _ in range(num_trials):
                noisy_th = apply_phase_noise(th_nom, s, rng=rng) if s > 0.0 else th_nom.copy()
                lo = float(rng.normal(0.0, s)) if (include_lo_drift and s > 0.0) else 0.0

                if mtype == "type0":
                    M_c = mesh.forward(noisy_th, sigma=sigma_svd, lo_drift=lo)
                    M = np.real(M_c)
                elif mtype == "pseudo":
                    M = mesh.forward(noisy_th, lo_drift=lo)
                else:  # type3 (incoherent, immune to LO)
                    M = mesh.forward(noisy_th)

                corrs.append(figure_of_merit_corr(target, M))

            means.append(float(np.mean(corrs)))
            stds.append(float(np.std(corrs)))

        out[f"{arch}_mean"] = np.array(means)
        out[f"{arch}_std"] = np.array(stds)

    return out


def compare_lo_drift_sensitivity(
    target: np.ndarray,
    architectures: Sequence[str] = ("type0", "type3", "gridunitary", "fftunitary"),
    lo_drifts: Sequence[float] = (0.0, 0.1, 0.2, 0.3, 0.5, 0.8, 1.0, 1.5, np.pi / 2, np.pi),
    internal_phase_noise: float = 0.0,
    num_trials: int = 20,
    stochastic_lo: bool = False,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Evaluates matrix degradation specifically driven by Local Oscillator (LO) reference arm drift.

    Parameters:
        target: Desired N x N real matrix.
        architectures: Sequence of architecture keys to evaluate ('type0', 'type3',
                       'pseudo_real', 'gridunitary', 'pgridunitary', 'fftunitary').
        lo_drifts: Sequence of LO drift values (radians).
                   If stochastic_lo=False, values are treated as fixed phase offsets delta_phi.
                   If stochastic_lo=True, values represent standard deviation sigma_lo of Gaussian drift.
        internal_phase_noise: Fixed standard deviation of internal MZI phase noise (radians).
        num_trials: Monte Carlo iterations per LO level.
        stochastic_lo: Whether LO drift is Gaussian random (True) or deterministic offset (False).
        seed: Random seed.

    Returns:
        Dictionary containing:
        - 'lo_drifts': Array of LO drift values in radians.
        - '<arch>_mean', '<arch>_std': Correlation statistics.
        - '<arch>_fit': Baseline fit dictionary.
    """
    rng = np.random.default_rng(seed)
    N = target.shape[0]
    out: Dict[str, Any] = {"lo_drifts": np.array(lo_drifts)}

    # Initialize and fit all requested architectures
    models: Dict[str, Any] = {}
    for arch in architectures:
        a_key = arch.lower().replace("-", "_")
        if a_key in ("type0", "svd"):
            mesh = Type0MZIMesh(N)
            fit = mesh.fit_target_matrix(target, max_iter=250, n_restarts=6, seed=seed)
            models[arch] = {"mesh": mesh, "thetas": fit["thetas"], "sigma": fit["sigma"], "type": "type0", "fit": fit}
        elif a_key in ("type3", "simplified", "incoherent"):
            mesh = Type3MZIMesh(N)
            fit = mesh.fit_target_matrix(target, max_iter=250, n_restarts=6, seed=seed)
            models[arch] = {"mesh": mesh, "thetas": fit["thetas"], "type": "type3", "fit": fit}
        elif a_key in ("pseudo_real", "pseudoreal", "grid", "gridunitary", "clements"):
            mesh = PseudoRealMZIMesh(N, topology="grid")
            fit = mesh.fit_target_matrix(target, max_iter=250, n_restarts=6, seed=seed)
            models[arch] = {"mesh": mesh, "thetas": fit["thetas"], "type": "pseudo", "fit": fit}
        elif a_key in ("pgrid", "p_grid", "pgridunitary"):
            mesh = PseudoRealMZIMesh(N, topology="p-grid")
            fit = mesh.fit_target_matrix(target, max_iter=250, n_restarts=6, seed=seed)
            models[arch] = {"mesh": mesh, "thetas": fit["thetas"], "type": "pseudo", "fit": fit}
        elif a_key in ("fft", "fftunitary", "butterfly"):
            mesh = PseudoRealMZIMesh(N, topology="fft")
            fit = mesh.fit_target_matrix(target, max_iter=250, n_restarts=6, seed=seed)
            models[arch] = {"mesh": mesh, "thetas": fit["thetas"], "type": "pseudo", "fit": fit}
        else:
            raise ValueError(f"Unknown architecture: '{arch}'.")
        out[f"{arch}_fit"] = models[arch]["fit"]

    # LO Drift sweep
    for arch, mdata in models.items():
        mesh = mdata["mesh"]
        th_nom = mdata["thetas"]
        mtype = mdata["type"]
        sigma_svd = mdata.get("sigma", None)

        means, stds = [], []
        eff_trials = num_trials if (stochastic_lo or internal_phase_noise > 0.0) else 1

        for lo in lo_drifts:
            corrs = []
            for _ in range(eff_trials):
                noisy_th = (
                    apply_phase_noise(th_nom, internal_phase_noise, rng=rng)
                    if internal_phase_noise > 0.0
                    else th_nom.copy()
                )

                if stochastic_lo:
                    lo_val = float(rng.normal(0.0, lo)) if lo > 0.0 else 0.0
                else:
                    lo_val = float(lo)

                if mtype == "type0":
                    M_c = mesh.forward(noisy_th, sigma=sigma_svd, lo_drift=lo_val)
                    M = np.real(M_c)
                elif mtype == "pseudo":
                    M = mesh.forward(noisy_th, lo_drift=lo_val)
                else:  # type3 (incoherent, completely immune to LO)
                    M = mesh.forward(noisy_th)

                corrs.append(figure_of_merit_corr(target, M))

            means.append(float(np.mean(corrs)))
            stds.append(float(np.std(corrs)))

        out[f"{arch}_mean"] = np.array(means)
        out[f"{arch}_std"] = np.array(stds)

    return out



