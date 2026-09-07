import numpy as np
import pytest

from photonic_mzi import (
    Type3MZIMesh,
    apply_phase_noise,
    apply_dac_quantization,
    generate_random_coupler_imperfections,
    generate_thermal_crosstalk_matrix,
    apply_thermal_crosstalk,
    precompensate_thermal_crosstalk,
    calibrate_in_situ,
    evaluate_coupler_imbalance_robustness,
    evaluate_phase_noise,
    evaluate_dac_resolution,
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


def test_calibrate_in_situ():
    N = 2
    imperfect_chip = Type3MZIMesh(N, alpha=0.92, epsilon=0.1)
    target = np.array([[0.5, -0.3], [0.2, 0.4]])
    
    # Run calibration
    res = calibrate_in_situ(imperfect_chip, target, max_iter=80)
    assert "thetas" in res
    assert "corr" in res
    assert "scaling_alpha" in res
    assert res["corr"] > 0.85
    assert len(res["thetas"]) == imperfect_chip.num_params


def test_evaluate_coupler_imbalance():
    N = 2
    target = np.array([[0.4, -0.2], [0.1, 0.5]])
    res = evaluate_coupler_imbalance_robustness(
        target, epsilons=[0.0, 0.1], alpha=0.94, max_iter=50, seed=42
    )
    assert len(res["epsilons"]) == 2
    assert len(res["open_loop_corrs"]) == 2
    assert len(res["in_situ_corrs"]) == 2
    assert res["in_situ_corrs"][1] >= res["open_loop_corrs"][1] - 0.05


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


def test_compare_type0_vs_type3():
    from photonic_mzi import compare_type0_vs_type3_phase_noise
    target = np.array([[0.4, -0.2], [0.1, 0.5]])
    res = compare_type0_vs_type3_phase_noise(target, noise_stds=[0.0, 0.05], num_trials=3, seed=42)
    assert "type0_mean" in res
    assert "type3_mean" in res
    assert res["type0_mean"][0] > 0.99
    assert res["type3_mean"][0] > 0.99


def test_compare_all_architectures():
    from photonic_mzi import compare_architectures_phase_noise
    target = np.array([[0.3, -0.1], [0.2, 0.4]])
    archs = ["type0", "type3", "pseudo_real"]
    res = compare_architectures_phase_noise(target, architectures=archs, noise_stds=[0.0, 0.04], num_trials=2, seed=42)
    for arch in archs:
        assert f"{arch}_mean" in res
        assert f"{arch}_std" in res
        assert res[f"{arch}_mean"][0] > 0.95

def test_compare_lo_drift_sensitivity():
    from photonic_mzi import compare_lo_drift_sensitivity
    target = np.array([[0.3, -0.1], [0.2, 0.4]])
    archs = ["type0", "type3", "gridunitary", "fftunitary"]
    res = compare_lo_drift_sensitivity(
        target,
        architectures=archs,
        lo_drifts=[0.0, np.pi / 2, np.pi],
        internal_phase_noise=0.0,
        stochastic_lo=False,
        seed=42,
    )
    for arch in archs:
        assert f"{arch}_mean" in res
        assert f"{arch}_std" in res
        assert res[f"{arch}_mean"][0] > 0.90

    # Type 3 must be completely immune: value at lo_drift=pi must equal value at lo_drift=0
    assert np.isclose(res["type3_mean"][0], res["type3_mean"][2])

    # Coherent architectures must experience degradation under pi/2 or pi drift
    assert res["type0_mean"][1] < res["type0_mean"][0]
    assert res["gridunitary_mean"][1] < res["gridunitary_mean"][0]

