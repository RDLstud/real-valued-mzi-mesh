import numpy as np
import pytest

from photonic_mzi import (
    PseudoRealMZIMesh,
    TypePseudoRealMZIMesh,
    fit_target_matrix,
    figure_of_merit_corr,
    evaluate_phase_noise,
    evaluate_dac_resolution,
)


def test_pseudo_real_initialization():
    N = 4
    mesh = PseudoRealMZIMesh(N)
    assert mesh.N == N
    assert mesh.num_params == N ** 2  # 16
    assert mesh.num_mzis == N * (N - 1) // 2  # 6
    assert mesh.depth == N  # 4
    assert mesh.detection == "coherent"

    # P-grid topology (reduced depth)
    p_mesh = PseudoRealMZIMesh(N, topology="p-grid")
    assert p_mesh.depth == N - 1  # 3

    # Alias check
    alias_mesh = TypePseudoRealMZIMesh(N)
    assert isinstance(alias_mesh, PseudoRealMZIMesh)


def test_pseudo_real_unitarity_ideal():
    """Ideal mesh (alpha=1, eps=0) must produce a strictly unitary matrix U."""
    for N in [2, 3, 4, 5]:
        mesh = PseudoRealMZIMesh(N)
        thetas = np.random.uniform(0, 2 * np.pi, size=mesh.num_params)
        U = mesh.forward_unitary(thetas)

        assert U.shape == (N, N)
        assert np.iscomplexobj(U)

        # U^H @ U = I
        identity_diff = np.linalg.norm(U.conj().T @ U - np.eye(N))
        assert identity_diff < 1e-12


def test_pseudo_real_forward_shape_and_bounds():
    """Effective real matrix M = Re(U) must be real, (N, N), with elements in [-1, 1]."""
    N = 4
    mesh = PseudoRealMZIMesh(N)
    thetas = np.random.uniform(0, 2 * np.pi, size=mesh.num_params)
    M = mesh.forward(thetas)

    assert M.shape == (N, N)
    assert np.isrealobj(M)
    assert M.dtype == float
    assert np.all(M >= -1.0 - 1e-10)
    assert np.all(M <= 1.0 + 1e-10)


def test_pseudo_real_fitting():
    """Target matrix fitting should achieve high correlation (corr > 0.98) on random matrix."""
    np.random.seed(42)
    N = 4
    T = np.random.uniform(-0.5, 0.5, size=(N, N))

    fit = fit_target_matrix(
        T,
        mesh_type="pseudo_real",
        method="scipy",
        max_iter=200,
        n_restarts=4,
    )

    assert fit["corr"] > 0.98
    assert fit["M_actual"].shape == (N, N)
    assert np.isrealobj(fit["M_actual"])


def test_pseudo_real_imperfect_components():
    """Mesh with loss (alpha=0.92) and coupler imbalance (epsilon=0.10)."""
    N = 4
    mesh = PseudoRealMZIMesh(N, alpha=0.92, epsilon=0.10)
    thetas = np.random.uniform(0, 2 * np.pi, size=mesh.num_params)
    M = mesh.forward(thetas)

    assert M.shape == (N, N)
    assert np.isrealobj(M)


def test_pseudo_real_tolerance_sweeps():
    """Verify integration with tolerance sweep functions (phase noise & DAC)."""
    N = 2
    mesh = PseudoRealMZIMesh(N)
    thetas = np.ones(mesh.num_params) * (np.pi / 3)
    T = mesh.forward(thetas)

    # Phase noise sweep
    res_noise = evaluate_phase_noise(mesh, thetas, T, noise_stds=[0.0, 0.05], num_trials=5)
    assert len(res_noise["mean_corr"]) == 2
    assert res_noise["mean_corr"][0] > 0.99

    # DAC sweep
    res_dac = evaluate_dac_resolution(mesh, thetas, T, bit_depths=[6, 8, 12])
    assert len(res_dac["corrs"]) == 3
    assert res_dac["corrs"][-1] > 0.99


def test_pseudo_real_internal_fitting_and_lo_drift():
    """Verify internal fit_target_matrix and LO drift sensitivity on PseudoRealMZIMesh."""
    N = 3
    mesh = PseudoRealMZIMesh(N)
    rng = np.random.default_rng(42)
    T = rng.uniform(-0.5, 0.5, size=(N, N))

    fit = mesh.fit_target_matrix(T, max_iter=250, n_restarts=6, seed=42)
    assert fit["corr"] > 0.98
    assert "thetas" in fit
    assert fit["M_actual"].shape == (N, N)

    # Test LO drift degrades homodyne detection correlation
    M_lo = mesh.forward(fit["thetas"], lo_drift=np.deg2rad(25.0))
    corr_lo = figure_of_merit_corr(T, M_lo)
    assert corr_lo < fit["corr"]


def test_tian_topologies_classes_and_specs():
    """Verify GridUnitary, PGridUnitary, FFTUnitary, and StackedFFTUnitary specs from Tian et al. 2022."""
    from photonic_mzi import (
        GridUnitaryMZIMesh,
        PGridUnitaryMZIMesh,
        FFTUnitaryMZIMesh,
        StackedFFTUnitaryMZIMesh,
    )

    # 1. 4x4 GridUnitary (Clements universal, Figure 1e)
    grid4 = GridUnitaryMZIMesh(4)
    assert grid4.depth == 4
    assert grid4.num_mzis == 6
    assert grid4.num_params == 16  # 2 * 6 + 4

    # 2. 4x4 P-GridUnitary (Pruned Clements, Figure 1f)
    pgrid4 = PGridUnitaryMZIMesh(4)
    assert pgrid4.depth == 3
    assert pgrid4.num_mzis == 5
    assert pgrid4.num_params == 14  # 2 * 5 + 4

    # 3. 4x4 FFTUnitary (Cooley-Tukey butterfly, Figure 1g)
    fft4 = FFTUnitaryMZIMesh(4)
    assert fft4.depth == 2  # log2(4)
    assert fft4.num_mzis == 4  # 0.5 * 4 * log2(4)
    assert fft4.num_params == 12  # 2 * 4 + 4

    # 4. 8x8 FFTUnitary
    fft8 = FFTUnitaryMZIMesh(8)
    assert fft8.depth == 3  # log2(8)
    assert fft8.num_mzis == 12  # 0.5 * 8 * 3
    assert fft8.num_params == 32  # 2 * 12 + 8

    # 5. 8x8 StackedFFTUnitary (2 stages, Figure 3)
    sfft8 = StackedFFTUnitaryMZIMesh(8, num_stacks=2)
    assert sfft8.depth == 6  # 2 * 3
    assert sfft8.num_mzis == 24
    assert sfft8.num_params == 56

    # FFT non-power of 2 must raise ValueError
    with pytest.raises(ValueError, match="power of 2"):
        FFTUnitaryMZIMesh(5)


def test_fft_unitary_ideal_unitarity():
    """Verify ideal unitarity for FFTUnitary on N=4 and N=8."""
    from photonic_mzi import FFTUnitaryMZIMesh

    for N in [4, 8]:
        mesh = FFTUnitaryMZIMesh(N)
        thetas = np.random.uniform(0, 2 * np.pi, size=mesh.num_params)
        U = mesh.forward_unitary(thetas)
        assert U.shape == (N, N)
        assert np.iscomplexobj(U)
        diff = np.linalg.norm(U.conj().T @ U - np.eye(N))
        assert diff < 1e-12


def test_optimizer_topologies_support():
    """Verify fit_target_matrix works with all new topology strings."""
    N = 4
    rng = np.random.default_rng(123)
    T = rng.uniform(-0.5, 0.5, size=(N, N))

    for top in ["gridunitary", "pgridunitary", "fftunitary"]:
        res = fit_target_matrix(T, mesh_type=top, method="scipy", max_iter=80, n_restarts=2)
        assert "corr" in res
        assert res["corr"] > 0.70  # Convergence initiated
        assert res["M_actual"].shape == (N, N)
