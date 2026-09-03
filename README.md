# Real-Valued Optical Matrix Computing with Simplified MZI Mesh

[![Python Version](https://img.shields.io/badge/python-3.9%20%7C%203.10%20%7C%203.11%20%7C%203.12-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-19%20passed-brightgreen.svg)](tests/)
[![Paper DOI](https://img.shields.io/badge/DOI-10.34133%2Ficomputing.0047-orange.svg)](https://doi.org/10.34133/icomputing.0047)

An open-source Python simulation framework and physical modeling toolkit for **Real-Valued Optical Matrix Computing** using simplified Mach-Zehnder Interferometer (MZI) meshes.

This repository implements, benchmarks, and reproduces the architecture and numerical methods proposed by **Bo Wu et al.** in *Intelligent Computing* (2023):  
> **"Real-Valued Optical Matrix Computing with Simplified MZI Mesh"**  
> *Intell. Comput.* 2023; 2: Article 0047. DOI: [10.34133/icomputing.0047](https://doi.org/10.34133/icomputing.0047)

---

## Executive Summary & Key Innovations

Conventional integrated optical matrix multipliers (e.g., Clements or Reck designs) are designed for **complex-valued** operations $\mathbb{C}^{N \times N}$. They require $2N^2$ thermo-optic phase shifters, complex heterodyne coherent detection, and an optical depth of $2N+1$ layers.

However, modern Artificial Neural Networks (ANNs) and linear algebra solvers operate primarily on **real-valued** matrices $\mathbb{R}^{N \times N}$ with only $N^2$ degrees of freedom (DOFs).

This library implements the four evolutionary MZI mesh paradigms described in the paper:

1. **Type 0 (Conventional Complex SVD)**: Uses $2N^2$ phase shifters and coherent phase/amplitude detection.
2. **Type 1 (Incoherent Positive Real)**: Removes redundant outer phase shifters $\phi$, reducing parameters to $N^2$ for non-negative real matrices ($M_{ij} \ge 0$).
3. **Type 2 (Incoherent Signed Real SVD)**: Adds an excess optical reference channel to enable signed real matrices ($\pm$) via differential photocurrent subtraction.
4. **Type 3 (Proposed Simplified Signed Real)**: Eliminates SVD decomposition, replacing it with a single $(N+1) \times (N+1)$ unitary mesh. Reduces optical depth from $2N+1$ down to **$N+1$** (halving chip footprint, insertion loss, and latency) while maintaining the $N^2$ energy floor.

---

## Comparative Architecture Overview

| Matrix Architecture | Domain | Phase Shifters | Optical Depth | Photodetectors | Coherent Reference Path Needed? |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Type 0 (SVD Coherent)** | $\mathbb{C}^{N \times N}$ | $2N^2$ | $2N + 1$ | $2N$ + Mixers | **Yes** |
| **Type 1 (Positive Real)** | $\mathbb{R}_{\ge 0}^{N \times N}$ | $N^2$ | $2N + 1$ | $N$ | No |
| **Type 2 (Subtractive Real)** | $\mathbb{R}^{N \times N}$ | $N^2$ | $2N + 1$ | $N + 1$ | No |
| **Type 3 (Proposed Simplified)** | $\mathbb{R}^{N \times N}$ | **$N^2$ (Floor)** | **$N + 1$ (Halved)** | **$N + 1$** | **No** |

---

## Mathematical Physics & Equations

### Single MZI Unit Transfer Matrix
For a 2x2 MZI unit with internal phase shift $\theta$, optical loss $\alpha \in (0, 1]$, and coupler power imbalance $\epsilon \in (-0.5, 0.5)$:
$$R_{\text{MZI}}(\theta) = B(\epsilon) \begin{pmatrix} \sqrt{\alpha} e^{i\theta} & 0 \\ 0 & \sqrt{\alpha} \end{pmatrix} B(\epsilon)$$
where the directional coupler matrix is:
$$B(\epsilon) = \begin{pmatrix} \sqrt{\frac{1-\epsilon}{2}} & i\sqrt{\frac{1+\epsilon}{2}} \\ i\sqrt{\frac{1+\epsilon}{2}} & \sqrt{\frac{1-\epsilon}{2}} \end{pmatrix}$$

### Type 3 Differential Power Subtraction
Let $M_{\text{coherent}} \in \mathbb{C}^{(N+1) \times (N+1)}$ be the complex field transmission matrix of the $(N+1) \times (N+1)$ MZI mesh across $N+1$ columns. Output port 0 serves as the reference channel. The resulting $N \times N$ real matrix $M_{\text{type3}}$ is:
$$(M_{\text{type3}})_{ij} = |a_{i+1, j}|^2 - |a_{1, j}|^2, \quad \text{for } i, j \in \{1, \dots, N\}$$

### Optimization Metric (Figure of Merit)
Target matrix fitting evaluates cosine similarity across rows and columns (Eq. 3 of paper):
$$\text{corr}(T, M) = \frac{\sum_{i=1}^N \cos(\mathbf{T}_{x,i}, \mathbf{M}_{x,i}) + \sum_{i=1}^N \cos(\mathbf{T}_{y,i}, \mathbf{M}_{y,i})}{2N}$$

---

## Repository Structure

```
photonic/
├── src/photonic_mzi/               # Core Python package
│   ├── __init__.py                 # Package exports
│   ├── mzi_unit.py                 # 2x2 & NxN generalized MZI transfer matrices
│   ├── mesh_type0.py               # Type 0 complex SVD mesh
│   ├── mesh_type1.py               # Type 1 positive incoherent mesh
│   ├── mesh_type2.py               # Type 2 subtractive real mesh
│   ├── mesh_type3.py               # Type 3 proposed simplified real mesh (Depth N+1)
│   └── optimizer.py                # Figure of Merit corr(T,M), PSO, & SciPy fitting
├── tests/                          # PyTest suite (12 unit tests)
│   ├── test_mzi_unit.py
│   ├── test_mesh_types.py
│   └── test_optimizer.py
├── examples/                       # Runnable scripts & demonstrations
│   ├── demo_matrices.py            # Overview demo of Types 0-3
│   ├── interactive_test.py         # CLI test bench
│   └── run_matrix_simulations.py   # Batch simulation runner & histogram generator
├── paper/                          # Research paper reference
├── analysis_coherent_vs_incoherent.md # Comprehensive comparative report
├── requirements.txt                # Dependencies
└── LICENSE                         # MIT License
```

---

## Installation & Environment Setup

### Prerequisites
* Python 3.9+

### Setup
```bash
# Clone the repository
git clone https://github.com/RDLstud/real-valued-mzi-mesh.git
cd real-valued-mzi-mesh

# Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

---

## Testing & Reproducing Simulations

### 1. Run Unit Test Suite
```bash
pytest tests/ -v
```

### 2. Run Matrix Types Demonstration
```bash
python examples/demo_matrices.py
```

### 3. Run Batch Fitting Simulations (Reproduces Paper Fig. 2B & 5A)
```bash
python examples/run_matrix_simulations.py
```

### 4. Run Hardware Tolerance & Noise Benchmark Suite
Run the individual dedicated physical experiments:

```bash
python examples/tolerance/1_phase_noise.py         # Test A: Jitter termico & Monte Carlo
python examples/tolerance/2_coupler_imbalance.py   # Test B: Imperfezione dei coupler & In-situ tuning (Fig. 5A)
python examples/tolerance/3_dac_quantization.py    # Test C: Risoluzione in bit dei DAC (4-16 bit)
python examples/tolerance/4_type0_vs_type3.py      # Test D: Confronto architetturale Type 0 vs Type 3
python examples/tolerance/5_thermal_crosstalk.py   # Test E: Diffusione termica & Pre-compensazione (I + C)^(-1)
python examples/tolerance/6_optical_loss_snr.py    # Test F: Scalabilità, Insertion Loss (dB) & SNR fotorivelatori
```

---

## Citation

If you find this repository useful in your research, please cite the original paper:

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
```

---

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
