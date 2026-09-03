import numpy as np
import pytest
from photonic_mzi import Type0MZIMesh, Type1MZIMesh, Type2MZIMesh, Type3MZIMesh


def test_type0_complex_mesh():
    N = 4
    mesh = Type0MZIMesh(N)
    theta_u = np.random.uniform(0, 2*np.pi, size=N**2)
    phi_u = np.random.uniform(0, 2*np.pi, size=N**2)
    sigma = np.ones(N)
    theta_v = np.random.uniform(0, 2*np.pi, size=N**2)
    phi_v = np.random.uniform(0, 2*np.pi, size=N**2)
    
    M = mesh.forward(theta_u, phi_u, sigma, theta_v, phi_v)
    assert M.shape == (N, N)
    assert np.iscomplexobj(M)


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
    
    thetas = np.random.uniform(0, 2*np.pi, size=mesh.num_params)
    M = mesh.forward(thetas)
    
    assert M.shape == (N, N)
    assert M.dtype == float
