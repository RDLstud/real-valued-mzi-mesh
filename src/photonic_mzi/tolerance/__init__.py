"""
Photonic Hardware Tolerance, Imperfection Modeling & Calibration Package
========================================================================
Modular subpackage for:
- noise: Thermal phase noise, DAC quantization, coupler random defects.
- thermal: Thermal diffusion matrix, crosstalk modeling, pre-compensation.
- link_budget: Optical insertion loss, electro-optical receiver noise, and SNR scalability.
- calibration: In-situ calibration, experimental parameter sweeps, and Type 0 vs Type 3 benchmarks.
"""

from .noise import (
    apply_phase_noise,
    apply_dac_quantization,
    generate_random_coupler_imperfections,
)
from .calibration import (
    evaluate_phase_noise,
    evaluate_dac_resolution,
    evaluate_coupler_imbalance_robustness,
    compare_type0_vs_type3_phase_noise,
)

__all__ = [
    # noise
    "apply_phase_noise",
    "apply_dac_quantization",
    "generate_random_coupler_imperfections",
    # calibration
    "evaluate_phase_noise",
    "evaluate_dac_resolution",
    "evaluate_coupler_imbalance_robustness",
    "compare_type0_vs_type3_phase_noise",
]

