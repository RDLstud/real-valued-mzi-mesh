# Real-Valued Optical Matrix Computing with Simplified MZI Mesh

[![Python Version](https://img.shields.io/badge/python-3.9%20%7C%203.10%20%7C%203.11%20%7C%203.12-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-38%20passed-brightgreen.svg)](tests/)
[![Paper DOI](https://img.shields.io/badge/DOI-10.34133%2Ficomputing.0047-orange.svg)](https://doi.org/10.34133/icomputing.0047)

An open-source Python simulation framework and physical modeling toolkit for **Real-Valued Optical Matrix Computing** using simplified Mach-Zehnder Interferometer (MZI) meshes.

This repository implements, benchmarks, and analyzes the photonic architectures proposed by:
* **Bo Wu et al.**, *"Real-Valued Optical Matrix Computing with Simplified MZI Mesh"*, **Intelligent Computing** (2023); 2: Article 0047. DOI: [10.34133/icomputing.0047](https://doi.org/10.34133/icomputing.0047)
* **Ye Tian et al.**, *"Scalable and compact photonic neural chip with low learning-capability-loss"*, **Nanophotonics** (2022); 11(2): 329–344. DOI: [10.1515/nanoph-2021-0521](https://doi.org/10.1515/nanoph-2021-0521)

---

## Executive Summary & Architectural Paradigms

Conventional integrated optical matrix multipliers (e.g., Clements or Reck unitary meshes) are inherently designed for **complex-valued** linear operations $\mathbb{C}^{N \times N}$. As a result, when applied to standard Artificial Neural Networks (ANNs) and real-valued linear algebra problems ($\mathbb{R}^{N \times N}$ with $N^2$ degrees of freedom), they suffer from significant hardware redundancies:
* $2N^2$ active phase shifters (double the required degrees of freedom).
* Deep optical layouts (depth $2N + 1$).
* Vulnerability to carrier phase jitter and thermal drift on the coherent Local Oscillator (LO) reference arm.

This framework models and benchmarks the five primary MZI mesh architectures:

1. **Type 0 (Conventional Complex SVD)**: SVD-based design ($M = U \Sigma V^\dagger$) requiring two Clements unitary meshes ($2N^2$ phases, depth $2N+1$) and coherent homodyne detection with an optical Local Oscillator.
2. **Type 1 (Incoherent Positive Real)**: Removes outer phase shifters $\phi$, achieving $N^2$ parameters and depth $2N+1$. Operates on direct optical intensity ($|E|^2 \ge 0$), making it unable to synthesize negative matrix elements.
3. **Type 2 (Incoherent Subtractive Real SVD)**: Uses $N^2$ phases and depth $2N+1$. Adds an excess optical reference waveguide (port 0) to synthesize signed real elements via balanced differential photocurrent subtraction.
4. **Type 3 (Proposed Simplified Signed Real)**: Replaces SVD decomposition with a single $(N+1) \times (N+1)$ unistochastic mesh. **Halves the optical depth from $2N+1$ down to $N+1$** (reducing insertion loss, chip footprint, and propagation latency) with $N^2$ phase shifters and balanced photodetection—eliminating the need for a coherent optical Local Oscillator.
5. **Pseudo-Real (Coherent Homodyne In-Phase)**: Synthesizes real matrices as $M = \mathrm{Re}(U)$ via in-phase coherent homodyne detection with an optical reference arm. Supports **Clements Grid** ($N^2$ phases, depth $N$), **Pruned Grid / P-Grid** (depth $N-1$), and **Cooley-Tukey FFT Butterfly** ($O(N \log_2 N)$ phases, depth $\log_2 N$).

---

## Comparative Architecture Overview

| Architecture | Domain | Phase Shifters | Optical Depth | Detectors | Detection Scheme | LO Reference Arm |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Type 0 (SVD Coherent)** | $\mathbb{C}^{N \times N}$ | $2N^2$ | $2N + 1$ | $2N$ (I/Q) | Coherent Homodyne | **Required** |
| **Type 1 (Positive Real)** | $\mathbb{R}_{\ge 0}^{N \times N}$ | $N^2$ | $2N + 1$ | $N$ | Incoherent Direct Intensity | **None** |
| **Type 2 (Subtractive SVD)** | $\mathbb{R}^{N \times N}$ | $N^2$ | $2N + 1$ | $N + 1$ | Balanced Photodetection | **None** |
| **Type 3 (Simplified Real)** | $\mathbb{R}^{N \times N}$ | **$N^2$** | **$N + 1$** | **$N + 1$** | Balanced Photodetection | **None** |
| **Pseudo-Real (Grid)** | $\mathbb{R}^{N \times N}$ | $N^2$ | $N$ | $N$ | In-Phase Homodyne | **Required** |
| **Pseudo-Real (FFT Butterfly)** | $\mathbb{R}^{N \times N}$ | $N \log_2 N + N$ | $\log_2 N$ | $N$ | In-Phase Homodyne | **Required** |

---

## Mathematical Physics

### 1. 2x2 MZI Transfer Matrix
For an MZI unit with internal phase shift $\theta$, external phase shift $\phi$, optical power transmission $\alpha \in (0, 1]$, and directional coupler splitting imbalance $\epsilon \in (-1, 1)$:
$$T_{\text{MZI}}(\theta, \phi) = \begin{pmatrix} e^{i\phi} & 0 \\ 0 & 1 \end{pmatrix} B(\epsilon) \begin{pmatrix} \sqrt{\alpha} e^{i\theta} & 0 \\ 0 & \sqrt{\alpha} \end{pmatrix} B(\epsilon)$$
where the non-ideal directional coupler matrix is:
$$B(\epsilon) = \begin{pmatrix} \sqrt{\frac{1-\epsilon}{2}} & i\sqrt{\frac{1+\epsilon}{2}} \\ i\sqrt{\frac{1+\epsilon}{2}} & \sqrt{\frac{1-\epsilon}{2}} \end{pmatrix}$$

### 2. Type 3 Balanced Optical Power Subtraction
Let $M_{\text{coherent}} \in \mathbb{C}^{(N+1) \times (N+1)}$ be the optical field transmission matrix across $N+1$ stages. Using port 0 as the optical reference path:
$$(M_{\text{type3}})_{ij} = |a_{i+1, j}|^2 - |a_{0, j}|^2, \quad i, j \in \{0, \dots, N-1\}$$

### 3. Pseudo-Real Matrix Extraction & LO Phase Drift
For an $N \times N$ unitary matrix $U$ under homodyne detection with an optical Local Oscillator with phase drift $\Delta\phi_{\text{LO}}$:
$$M = \mathrm{Re}\left( U \cdot e^{-i \Delta\phi_{\text{LO}}} \right)$$

### 4. Target Matrix Optimization Metric (Figure of Merit)
Phase shifters are tuned to target matrix $T$ by maximizing row-wise and column-wise cosine similarity (Eq. 3 of Wu et al.):
$$\mathrm{corr}(T, M) = \frac{1}{2N} \left( \sum_{i=1}^N \cos(\mathbf{T}_{x,i}, \mathbf{M}_{x,i}) + \sum_{i=1}^N \cos(\mathbf{T}_{y,i}, \mathbf{M}_{y,i}) \right)$$
$$\mathcal{L}(\boldsymbol{\theta}) = 1.0 - \mathrm{corr}(T, M(\boldsymbol{\theta}))$$

---

## Repository Structure

```
photonic/
├── src/photonic_mzi/               # Core Python library
│   ├── __init__.py                 # Library exports
│   ├── mzi_unit.py                 # 2x2 & NxN directional coupler and MZI transfer matrices
│   ├── mesh_type0.py               # Type 0: Coherent SVD mesh
│   ├── mesh_type1.py               # Type 1: Incoherent positive real mesh
│   ├── mesh_type2.py               # Type 2: Incoherent subtractive real mesh
│   ├── mesh_type3.py               # Type 3: Proposed simplified real mesh (Depth N+1)
│   ├── mesh_pseudo_real.py         # Pseudo-Real mesh: Grid, P-Grid, FFT, & Stacked-FFT
│   ├── optimizer.py                # Figure of merit corr(T, M), L-BFGS-B, and PSO
│   └── tolerance/                  # Physical tolerance & imperfection modeling
│       ├── noise.py                # Phase jitter, DAC quantization, LO drift
│       ├── benchmark.py            # Systematic noise sweeps across architectures
│       ├── calibration.py          # In-situ phase tuning & error compensation
│       └── sweeps.py               # Tolerance grid-sweep utilities
├── experiments/                    # Dedicated benchmark & study scripts
│   ├── 1_tolerance_all_meshes.py          # Phase noise & coupler imbalance tolerance benchmark
│   ├── 2_dac_and_power_study.py           # DAC resolution (4-12 bit) and CMOS driver power
│   ├── 3_scalability_analysis.py          # Optical loss & noise degradation vs dimension N
│   ├── 4_lo_drift_study.py                # Local Oscillator (LO) drift & jitter sensitivity
│   ├── 5_iris_task_accuracy.py            # ONN Iris classification accuracy under noise
│   └── 6_hardware_imperfections_study.py  # Coupler imbalance & loss tolerance + in-situ ONN
├── tests/                          # Automated PyTest suite (38 unit & integration tests)
│   ├── test_mzi_unit.py
│   ├── test_mesh_types.py
│   ├── test_mesh_pseudo_real.py
│   ├── test_optimizer.py
│   └── test_tolerance.py
├── report/                         # LaTeX scientific report & high-res images
├── presentation/                   # LaTeX Beamer presentation & slides
├── requirements.txt                # Python dependencies
└── LICENSE                         # MIT License
```

---

## Installation & Setup

### Prerequisites
* Python 3.9, 3.10, 3.11, or 3.12

### Setup
```bash
# Clone the repository
git clone https://github.com/RDLstud/real-valued-mzi-mesh.git
cd real-valued-mzi-mesh

# Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

---

## Running Unit Tests

Run the complete test suite (38 unit tests covering all mesh classes, unitary properties, tolerances, and optimizers):

```bash
PYTHONPATH=src pytest tests/ -v
```

---

## Experiments & Benchmarks

Each script in the [`experiments/`](experiments/) directory is self-contained and generates publication-quality figures saved into `report/Images/` and `presentation/images/`:

### 1. Hardware Tolerance Benchmark (Phase Noise & Coupler Imbalance)
Evaluates matrix fidelity degradation under thermal phase jitter ($\sigma_\theta \in [0^\circ, 10^\circ]$) and directional coupler power splitting errors ($\epsilon \in [0.00, 0.20]$) across all signed architectures:
```bash
PYTHONPATH=src python experiments/1_tolerance_all_meshes.py
```

### 2. DAC Quantization Resolution & Electronic Driver Power
Quantizes phase shifter control voltages from 4 to 12 bits and models CMOS current-steering DAC driver power dissipation:
```bash
PYTHONPATH=src python experiments/2_dac_and_power_study.py
```

### 3. Scalability Analysis vs. Dimension $N$
Analyzes total optical insertion loss (dB) and phase noise sensitivity across matrix dimensions $N \in \{2, 4, 8, 16, 32\}$:
```bash
PYTHONPATH=src python experiments/3_scalability_analysis.py
```

### 4. Local Oscillator (LO) Phase Drift & Jitter Study
Quantifies vulnerability of coherent meshes (Type 0, Pseudo-Real) against deterministic phase rotation ($\Delta\phi_{\text{LO}} \in [0, \pi]$) and stochastic jitter, highlighting the complete LO immunity of incoherent balanced architectures (Type 3):
```bash
PYTHONPATH=src python experiments/4_lo_drift_study.py
```

### 5. Optical Neural Network (ONN) Iris Accuracy
Simulates a multi-layer optical classifier on the Fisher Iris dataset, quantifying classification accuracy degradation and the "accuracy cliff" as a function of thermal phase jitter:
```bash
PYTHONPATH=src python experiments/5_iris_task_accuracy.py
```

### 6. Type 3 Hardware Imperfections & ONN Robustness
Evaluates Type 3 mesh resilience against directional coupler power splitting imbalance ($\varepsilon \in \{0.1, 0.2\}$) and MZI insertion loss ($\alpha \in \{0.94, 0.89\}$), benchmarking 1,000 arbitrary target matrices and in-situ ONN training:
```bash
PYTHONPATH=src python experiments/6_hardware_imperfections_study.py
```

---

## Academic References

If you use this repository or its benchmarks in your work, please cite:

```bibtex
@article{wu2023real,
  title={Real-Valued Optical Matrix Computing with Simplified MZI Mesh},
  author={Wu, Bo and Liu, Shaojie and Cheng, Junwei and Dong, Wenchan and Zhou, Hailong and Dong, Jianji and Li, Ming and Zhang, Xinliang},
  journal={Intelligent Computing},
  volume={2},
  pages={0047},
  year={2023},
  publisher={AAAS},
  doi={10.34133/icomputing.0047}
}

@article{tian2022scalable,
  title={Scalable and compact photonic neural chip with low learning-capability-loss},
  author={Tian, Ye and Zhao, Qian and Liu, Yang and others},
  journal={Nanophotonics},
  volume={11},
  number={2},
  pages={329--344},
  year={2022},
  publisher={De Gruyter},
  doi={10.1515/nanoph-2021-0521}
}
```

---

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
