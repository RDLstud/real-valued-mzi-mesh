import numpy as np
import pytest

from photonic_mzi import (
    apply_phase_noise,
    apply_dac_quantization,
    generate_random_coupler_imperfections,
    generate_thermal_crosstalk_matrix,
    apply_thermal_crosstalk,
    precompensate_thermal_crosstalk,
)


def test_apply_phase_noise():
    thetas = np.array([0.5, 1.0, 2.0, 3.0])
    # Zero noise should leave thetas identical
    no_noise = apply_phase_noise(thetas, sigma=0.0)
    assert np.allclose(thetas, no_noise)
    
    # Non-zero noise
    noisy = apply_phase_noise(thetas, sigma=0.1, rng=np.random.default_rng(42))
    assert not np.allclose(thetas, noisy)
    assert np.all(noisy >= 0.0) and np.all(noisy < 2.0 * np.pi)


def test_apply_dac_quantization():
    thetas = np.array([0.1, 1.5, 3.14, 5.0])
    
    # 4-bit quantization -> 16 levels in [0, 2*pi)
    q4 = apply_dac_quantization(thetas, bits=4)
    step4 = (2.0 * np.pi) / 16.0
    # Every quantized value must be an integer multiple of step
    multiples = q4 / step4
    assert np.allclose(multiples, np.round(multiples))
    
    # Higher bit resolution should be closer to continuous values
    q8 = apply_dac_quantization(thetas, bits=8)
    q16 = apply_dac_quantization(thetas, bits=16)
    err8 = np.max(np.abs(q8 - thetas))
    err16 = np.max(np.abs(q16 - thetas))
    assert err16 < err8

    with pytest.raises(ValueError):
        apply_dac_quantization(thetas, bits=0)


def test_generate_random_coupler_imperfections():
    num_mzis = 16
    eps, alpha = generate_random_coupler_imperfections(
        num_mzis=num_mzis, eps_mean=0.05, eps_std=0.02, alpha_mean=0.92, alpha_std=0.01
    )
    assert len(eps) == num_mzis
    assert len(alpha) == num_mzis
    assert np.all(eps >= -0.5) and np.all(eps <= 0.5)
    assert np.all(alpha > 0.0) and np.all(alpha <= 1.0)


def test_thermal_crosstalk():
    N_params = 16
    C = generate_thermal_crosstalk_matrix(N_params, coupling_strength=0.1)
    assert C.shape == (N_params, N_params)
    assert np.allclose(np.diag(C), 0.0)  # Diagonal must be 0

    thetas_nom = np.random.uniform(0.5, 2.5, size=N_params)
    th_drive = precompensate_thermal_crosstalk(thetas_nom, C)
    th_actual = apply_thermal_crosstalk(th_drive, C)
    
    # Precompensated output must reconstruct desired phase shifts modulo 2pi
    diff = np.mod(th_actual - thetas_nom + np.pi, 2 * np.pi) - np.pi
    assert np.allclose(diff, 0.0, atol=1e-10)

