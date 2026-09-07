"""
Photonic Hardware Tolerance, Imperfection Modeling & Calibration Package
========================================================================

Modules:
- noise: Physical perturbation models (thermal phase noise, DAC quantization, coupler defects).
- calibration: In-situ chip-in-the-loop tuning and coupler imbalance robustness (Wu et al. Fig. 5A).
- sweeps: Parametric sensitivity evaluations (phase noise Monte Carlo, DAC bit-depth sweeps).
- benchmark: Architectural comparisons (Type 0 Coherent SVD vs Type 3 Incoherent Simplified).
"""

from .noise import (
    apply_phase_noise,
    apply_dac_quantization,
    generate_random_coupler_imperfections,
    generate_thermal_crosstalk_matrix,
    apply_thermal_crosstalk,
    precompensate_thermal_crosstalk,
)
from .calibration import (
    calibrate_in_situ,
    evaluate_coupler_imbalance_robustness,
)
from .sweeps import (
    evaluate_phase_noise,
    evaluate_dac_resolution,
)
from .benchmark import (
    compare_type0_vs_type3_phase_noise,
    compare_architectures_phase_noise,
    compare_lo_drift_sensitivity,
)

__all__ = [
    # noise
    "apply_phase_noise",
    "apply_dac_quantization",
    "generate_random_coupler_imperfections",
    "generate_thermal_crosstalk_matrix",
    "apply_thermal_crosstalk",
    "precompensate_thermal_crosstalk",
    # calibration
    "calibrate_in_situ",
    "evaluate_coupler_imbalance_robustness",
    # sweeps
    "evaluate_phase_noise",
    "evaluate_dac_resolution",
    # benchmark
    "compare_type0_vs_type3_phase_noise",
    "compare_architectures_phase_noise",
    "compare_lo_drift_sensitivity",
]

