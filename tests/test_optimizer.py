import numpy as np
import pytest
from photonic_mzi import figure_of_merit_corr, fit_target_matrix, Type3MZIMesh


def test_figure_of_merit_identity():
    N = 3
    A = np.eye(N)
    corr = figure_of_merit_corr(A, A)
    assert np.isclose(corr, 1.0)


def test_fit_target_matrix_type3():
    np.random.seed(42)
    N = 3
    # Target real matrix
    T = np.array([
        [0.5, -0.3, 0.2],
        [-0.1, 0.4, -0.6],
        [0.3, 0.2, 0.1]
    ])
    
    result = fit_target_matrix(T, mesh_type="type3", method="scipy", max_iter=100)
    assert result["M_actual"].shape == (N, N)
    assert result["corr"] > 0.5  # Optimization improves correlation significantly


def test_fit_target_matrix_type0():
    N = 3
    rng = np.random.default_rng(42)
    T = rng.uniform(-0.5, 0.5, size=(N, N))

    result = fit_target_matrix(T, mesh_type="type0", max_iter=150, n_restarts=3)
    assert result["corr"] > 0.99
    assert result["M_actual"].shape == (N, N)
    assert "sigma" in result


def test_figure_of_merit_properties():
    N = 4
    A = np.eye(N)
    # Self-correlation is 1.0
    assert np.isclose(figure_of_merit_corr(A, A), 1.0)
    # Negative self-correlation is -1.0
    assert np.isclose(figure_of_merit_corr(A, -A), -1.0)
    # Zero matrix does not raise ZeroDivisionError
    Z = np.zeros((N, N))
    assert np.isclose(figure_of_merit_corr(A, Z), 0.0)

