import numpy as np
import pytest

from photonic_mzi import (
    Type3MZIMesh,
    apply_phase_noise,
    apply_dac_quantization,
    apply_thermal_crosstalk,
    generate_random_coupler_imperfections,
    evaluate_phase_noise,
    evaluate_dac_resolution,
    evaluate_thermal_crosstalk,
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


def test_apply_thermal_crosstalk():
    thetas = np.array([1.0, 1.0, 1.0, 1.0])
    zero_ct = apply_thermal_crosstalk(thetas, coupling_coeff=0.0)
    assert np.allclose(thetas, zero_ct)
    
    c = 0.1
    ct = apply_thermal_crosstalk(thetas, coupling_coeff=c)
    # Interior elements receive heat from 2 neighbors -> 1.0 + 2*0.1 = 1.2
    assert np.isclose(ct[1], 1.2)
    assert np.isclose(ct[2], 1.2)
    # Boundary elements receive heat from 1 neighbor -> 1.0 + 1*0.1 = 1.1
    assert np.isclose(ct[0], 1.1)
    assert np.isclose(ct[3], 1.1)


def test_generate_random_coupler_imperfections():
    num_mzis = 16
    eps, alpha = generate_random_coupler_imperfections(
        num_mzis=num_mzis, eps_mean=0.05, eps_std=0.02, alpha_mean=0.92, alpha_std=0.01
    )
    assert len(eps) == num_mzis
    assert len(alpha) == num_mzis
    assert np.all(eps >= -0.5) and np.all(eps <= 0.5)
    assert np.all(alpha > 0.0) and np.all(alpha <= 1.0)


def test_evaluate_phase_noise_and_dac():
    N = 2
    mesh = Type3MZIMesh(N)
    thetas = np.ones(mesh.num_params) * 0.5
    target = np.array([[0.3, -0.2], [-0.1, 0.4]])
    
    # Phase noise evaluation
    res_noise = evaluate_phase_noise(mesh, thetas, target, noise_stds=[0.0, 0.05], num_trials=5, seed=123)
    assert len(res_noise["mean_corr"]) == 2
    assert res_noise["mean_corr"][0] >= res_noise["mean_corr"][1] - 0.05
    
    # DAC resolution evaluation
    res_dac = evaluate_dac_resolution(mesh, thetas, target, bit_depths=[4, 8, 12])
    assert len(res_dac["bits"]) == 3
    assert len(res_dac["corrs"]) == 3
    
    # Crosstalk evaluation
    res_ct = evaluate_thermal_crosstalk(mesh, thetas, target, crosstalk_coeffs=[0.0, 0.05])
    assert len(res_ct["coeffs"]) == 2
    assert len(res_ct["corrs"]) == 2


def test_thermal_crosstalk_compensation():
    from photonic_mzi import build_thermal_crosstalk_matrix, compensate_thermal_crosstalk
    
    n = 8
    c = 0.08
    C = build_thermal_crosstalk_matrix(n, coupling_coeff=c, decay=0.3)
    assert C.shape == (n, n)
    assert np.all(np.diag(C) == 0.0)
    assert np.isclose(C[0, 1], c)
    assert np.isclose(C[1, 0], c)
    
    # Pre-compensation test: (I + C) @ theta_comp should reconstruct target
    target = np.array([0.5, 1.2, 2.0, 0.8, 1.5, 0.3, 2.2, 1.1])
    cmd = compensate_thermal_crosstalk(target, coupling_coeff=c, decay=0.3)
    reconstructed = (np.eye(n) + C) @ cmd
    assert np.allclose(target, reconstructed)


def test_compute_optical_loss_and_snr():
    from photonic_mzi import compute_optical_loss_and_snr
    
    res = compute_optical_loss_and_snr(matrix_sizes=[4, 8, 16])
    assert len(res["sizes"]) == 3
    # Type 3 depth should be N + 1, Type 0 should be 2N + 1
    assert np.all(res["depth_type3"] == np.array([5, 9, 17]))
    assert np.all(res["depth_type0"] == np.array([9, 17, 33]))
    # Type 3 should have lower loss and higher SNR than Type 0
    assert np.all(res["loss_type3_db"] < res["loss_type0_db"])
    assert np.all(res["snr_type3_db"] > res["snr_type0_db"])
    assert np.all(res["loss_advantage_db"] > 0.0)
