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
