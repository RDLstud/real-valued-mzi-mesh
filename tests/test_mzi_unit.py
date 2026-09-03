import numpy as np
import pytest
from photonic_mzi import single_mzi_matrix, dual_mzi_matrix, beam_splitter, embed_2x2_in_nxn


def test_beam_splitter_unitarity():
    bs = beam_splitter(epsilon=0.0)
    # Check U @ U^H = I
    assert np.allclose(bs @ bs.conj().T, np.eye(2))


def test_single_mzi_unitarity():
    # Ideal lossless MZI should be unitary
    theta = np.pi / 3
    mzi = single_mzi_matrix(theta, alpha=1.0, epsilon=0.0)
    assert np.allclose(mzi @ mzi.conj().T, np.eye(2))


def test_dual_mzi_unitarity():
    theta = np.pi / 4
    phi = np.pi / 6
    mzi = dual_mzi_matrix(theta, phi, alpha=1.0, epsilon=0.0)
    assert np.allclose(mzi @ mzi.conj().T, np.eye(2))


def test_mzi_with_loss():
    theta = np.pi / 2
    alpha = 0.9  # 10% loss
    mzi = single_mzi_matrix(theta, alpha=alpha, epsilon=0.0)
    # Max singular value should be <= sqrt(alpha)
    s = np.linalg.svd(mzi, compute_uv=False)
    assert np.all(s <= np.sqrt(alpha) + 1e-6)


def test_nxn_generalized_mzi_embedding():
    N = 5
    theta = np.pi / 3
    # Test acting on non-adjacent channels (1, 4) in a 5x5 system
    mzi_nxn = single_mzi_matrix(theta, N=N, mode_indices=(1, 4))
    
    assert mzi_nxn.shape == (N, N)
    # Check unitarity
    assert np.allclose(mzi_nxn @ mzi_nxn.conj().T, np.eye(N))
    # Unaffected modes (0, 2, 3) should be identity
    assert np.isclose(mzi_nxn[0, 0], 1.0)
    assert np.isclose(mzi_nxn[2, 2], 1.0)
    assert np.isclose(mzi_nxn[3, 3], 1.0)


def test_embed_2x2_in_nxn():
    block = np.array([[0, 1], [1, 0]], dtype=complex)  # SWAP
    U = embed_2x2_in_nxn(block, N=3, mode_indices=(0, 2))
    expected = np.array([
        [0, 0, 1],
        [0, 1, 0],
        [1, 0, 0]
    ], dtype=complex)
    assert np.allclose(U, expected)
