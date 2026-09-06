import numpy as np
import pytest
from photonic_mzi import Type0MZIMesh, Type1MZIMesh, Type2MZIMesh, Type3MZIMesh


def test_type0_complex_mesh():
    N = 4
    mesh = Type0MZIMesh(N)
    assert mesh.num_params == 2 * (N ** 2)
    assert mesh.depth == 2 * N + 1
    
    theta_u = np.random.uniform(0, 2*np.pi, size=N**2)
    phi_u = np.random.uniform(0, 2*np.pi, size=N**2)
    sigma = np.ones(N)
    theta_v = np.random.uniform(0, 2*np.pi, size=N**2)
    phi_v = np.random.uniform(0, 2*np.pi, size=N**2)
    
    M = mesh.forward(theta_u, phi_u, sigma, theta_v, phi_v)
    assert M.shape == (N, N)
    assert np.iscomplexobj(M)


def test_type0_fitting_and_lo_drift():
    N = 4
    mesh = Type0MZIMesh(N)
    np.random.seed(123)
    T = np.random.uniform(-0.5, 0.5, size=(N, N))
    fit_res = mesh.fit_target_matrix(T, max_iter=200, n_restarts=4)
    assert fit_res["corr"] > 0.999
    
    # Test LO drift degrades correlation
    M_lo = np.real(mesh.forward(fit_res["thetas"], sigma=fit_res["sigma"], lo_drift=np.deg2rad(20.0)))
    from photonic_mzi import figure_of_merit_corr
    corr_lo = figure_of_merit_corr(T, M_lo)
    assert corr_lo < fit_res["corr"]


def test_type1_positive_mesh():
    N = 4
    mesh = Type1MZIMesh(N)
    thetas = np.random.uniform(0, 2*np.pi, size=mesh.num_params)
    
    M = mesh.forward(thetas)
    assert M.shape == (N, N)
    assert np.all(M >= -1e-12)  # Non-negative intensities


def test_type2_subtraction_mesh():
    N = 4
    mesh = Type2MZIMesh(N)
    thetas = np.random.uniform(0, 2*np.pi, size=mesh.num_params)
    
    M = mesh.forward(thetas)
    assert M.shape == (N, N)
    # Can contain negative values
    assert M.dtype == float


def test_type3_simplified_mesh():
    N = 4
    mesh = Type3MZIMesh(N)
    assert mesh.num_params == N**2
    assert mesh.depth == N + 1
    assert mesh.total_mzis == (N * (N + 1)) // 2
    
    thetas = np.random.uniform(0, 2*np.pi, size=mesh.num_params)
    M = mesh.forward(thetas)
    
    assert M.shape == (N, N)
    assert M.dtype == float


def test_type3_parameter_activity():
    """Verify that every single parameter in N^2 actively affects the output matrix."""
    N = 4
    mesh = Type3MZIMesh(N)
    base_p = np.random.uniform(0.5, 2.0, size=mesh.num_params)
    base_M = mesh.forward(base_p)
    
    for i in range(mesh.num_params):
        p_pert = base_p.copy()
        p_pert[i] += 1e-4
        M_pert = mesh.forward(p_pert)
        max_diff = np.max(np.abs(M_pert - base_M))
        assert max_diff > 1e-9, f"Parameter {i} is dead/inactive!"


def test_type3_subtraction_modes():
    """Verify both reference (Eq. 2) and adjacent (Eq. 6) subtraction modes."""
    N = 4
    mesh = Type3MZIMesh(N)
    thetas = np.random.uniform(0, 2*np.pi, size=mesh.num_params)
    M_ref = mesh.forward(thetas, mode="reference")
    M_adj = mesh.forward(thetas, mode="adjacent")
    assert M_ref.shape == (N, N)
    assert M_adj.shape == (N, N)
    assert not np.allclose(M_ref, M_adj)  # Modes represent different subtraction schemes


def test_type3_direct_fitting():
    """Verify Type3MZIMesh.fit_target_matrix works directly on the class."""
    N = 3
    mesh = Type3MZIMesh(N)
    rng = np.random.default_rng(42)
    T = rng.uniform(-0.5, 0.5, size=(N, N))

    res = mesh.fit_target_matrix(T, max_iter=150, n_restarts=4, seed=42)
    assert res["corr"] > 0.95
    assert res["M_actual"].shape == (N, N)
    assert "thetas" in res
    assert len(res["thetas"]) == mesh.num_params


